import type { Model } from './model';
import { convShader, prepareShader, presentShader, scalarOf, type Variant } from './shaders';
import { fromHalf, groupsOf4, packBias, packWeights, toHalfArray } from './weights';

export interface Gpu {
  device: GPUDevice;
  /** Architecture reported by the browser, for example "amd rdna-1". */
  name: string;
  hasF16: boolean;
  hasTimestamps: boolean;
}

export async function openGpu(): Promise<Gpu> {
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('Trình duyệt hoặc GPU này chưa hỗ trợ WebGPU. Hãy thử Chrome hoặc Edge bản mới.');
  const wanted: GPUFeatureName[] = ['shader-f16', 'timestamp-query'];
  const device = await adapter.requestDevice({
    requiredFeatures: wanted.filter((feature) => adapter.features.has(feature)),
    requiredLimits: {
      maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
      maxBufferSize: adapter.limits.maxBufferSize,
    },
  });
  const { vendor, architecture, description } = adapter.info;
  return {
    device,
    name: description || [vendor, architecture].filter(Boolean).join(' ') || 'không rõ',
    hasF16: device.features.has('shader-f16'),
    hasTimestamps: device.features.has('timestamp-query'),
  };
}

/** Variants that are safe to run at video size on this GPU. */
export const fastVariants = (gpu: Gpu): Variant[] => (gpu.hasF16 ? ['packed', 'packed-f16'] : ['packed']);

interface Frame {
  width: number;
  height: number;
  small: GPUTexture;
  luma: GPUBuffer;
  features: GPUBuffer[];
  view: GPUBuffer;
  convGroups: GPUBindGroup[];
  presentGroup: GPUBindGroup;
}

/** Runs the model on video frames without the pixels ever leaving the GPU. */
export class Upscaler {
  readonly passNames: string[];
  private readonly sampler: GPUSampler;
  private readonly prepare: GPUComputePipeline;
  private readonly convs: { pipeline: GPUComputePipeline; weights: GPUBuffer; bias: GPUBuffer }[];
  private readonly present: GPURenderPipeline;
  private readonly queries?: { set: GPUQuerySet; resolve: GPUBuffer; read: GPUBuffer };
  private frame?: Frame;

  /** Compile the shaders, all at once and off the main thread, since the driver may need seconds. */
  static async create(gpu: Gpu, model: Model, variant: Variant): Promise<Upscaler> {
    const { device } = gpu;
    const compute = (code: string) =>
      device.createComputePipelineAsync({
        layout: 'auto',
        compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
      });
    const module = device.createShaderModule({ code: presentShader(variant, model.scale) });
    const [present, prepare, ...convs] = await Promise.all([
      device.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module },
        fragment: { module, targets: [{ format: navigator.gpu.getPreferredCanvasFormat() }] },
      }),
      compute(prepareShader(variant)),
      ...model.layers.map((layer) => compute(convShader(layer, variant))),
    ]);
    return new Upscaler(gpu, model, variant, present, prepare, convs);
  }

  private constructor(
    private readonly gpu: Gpu,
    private readonly model: Model,
    readonly variant: Variant,
    present: GPURenderPipeline,
    prepare: GPUComputePipeline,
    convs: GPUComputePipeline[],
  ) {
    const { device } = gpu;
    this.present = present;
    this.prepare = prepare;
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.convs = model.layers.map((layer, i) => {
      const { weightOffset, kernel, inChannels, outChannels } = layer;
      const raw = model.data.slice(weightOffset, weightOffset + kernel ** 2 * inChannels * outChannels);
      return {
        pipeline: convs[i],
        weights: this.upload(variant === 'naive' ? raw : packWeights(layer, model.data)),
        bias: this.upload(packBias(layer, model.data)),
      };
    });
    this.passNames = ['Chuẩn bị', ...model.layers.map((l, i) => `Conv ${i + 1} (${l.inChannels}→${l.outChannels})`)];
    if (gpu.hasTimestamps) {
      const count = this.passNames.length * 2;
      this.queries = {
        set: device.createQuerySet({ type: 'timestamp', count }),
        resolve: device.createBuffer({ size: count * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
        read: device.createBuffer({ size: count * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      };
    }
  }

  /** Allocate everything that depends on the working size. Does nothing when the size is unchanged. */
  resize(width: number, height: number): void {
    if (this.frame?.width === width && this.frame.height === height) return;
    this.releaseFrame();
    const { device } = this.gpu;
    const bytes = scalarOf(this.variant) === 'f16' ? 2 : 4;
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const pixels = width * height;
    const luma = device.createBuffer({ size: Math.ceil((pixels * bytes) / 4) * 4, usage: storage });
    const features = this.model.layers.map((layer) =>
      device.createBuffer({ size: pixels * groupsOf4(layer.outChannels) * 4 * bytes, usage: storage }),
    );
    const view = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(view, 0, new Int32Array([width, height]));
    const small = device.createTexture({
      size: [width, height],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    const convGroups = this.convs.map(({ pipeline, weights, bias }, i) =>
      this.bind(pipeline, [
        { buffer: i ? features[i - 1] : luma },
        { buffer: weights },
        { buffer: bias },
        { buffer: features[i] },
        { buffer: view, size: 8 },
      ]),
    );
    const last = features[features.length - 1];
    const presentGroup = this.bind(this.present, [small.createView(), this.sampler, { buffer: last }, { buffer: view }]);
    this.frame = { width, height, small, luma, features, view, convGroups, presentGroup };
  }

  /** Process one video frame. Draw it afterwards with `draw`. */
  process(source: HTMLVideoElement | VideoFrame): void {
    const frame = this.requireFrame();
    const { device } = this.gpu;
    const encoder = device.createCommandEncoder();
    // The browser hands over the decoded frame directly; it is only valid until this task ends.
    const external = device.importExternalTexture({ source });
    const group = this.bind(this.prepare, [
      external,
      this.sampler,
      frame.small.createView(),
      { buffer: frame.luma },
      { buffer: frame.view, size: 8 },
    ]);
    this.dispatch(encoder, 0, this.prepare, group);
    this.encodeModel(encoder);
    const timed = this.queries && this.queries.read.mapState === 'unmapped';
    if (timed) this.resolveQueries(encoder);
    device.queue.submit([encoder.finish()]);
  }

  /** Draw the latest result. `split` is the fraction of the width that shows the untouched frame. */
  draw(target: GPUTexture, split: number): void {
    const frame = this.requireFrame();
    const { device } = this.gpu;
    device.queue.writeBuffer(frame.view, 8, new Float32Array([split]));
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store' }],
    });
    pass.setPipeline(this.present);
    pass.setBindGroup(0, frame.presentGroup);
    pass.draw(3);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }

  /** GPU milliseconds of each pass in the latest measured frame, or null when not available. */
  async readTimings(): Promise<number[] | null> {
    const read = this.queries?.read;
    if (!read || read.mapState !== 'unmapped') return null;
    try {
      await read.mapAsync(GPUMapMode.READ);
    } catch {
      return null; // The upscaler was destroyed while waiting.
    }
    const ticks = new BigUint64Array(read.getMappedRange().slice(0));
    read.unmap();
    return this.passNames.map((_, i) => Number(ticks[i * 2 + 1] - ticks[i * 2]) / 1e6);
  }

  /** Upload brightness values and run only the model. Used by the benchmark and the correctness check. */
  runModel(luma: Float32Array<ArrayBuffer>): void {
    const { device } = this.gpu;
    const f16 = scalarOf(this.variant) === 'f16';
    device.queue.writeBuffer(this.requireFrame().luma, 0, f16 ? evenLength(toHalfArray(luma)) : luma);
    this.repeatModel();
  }

  /** Run the model again on the brightness values already on the GPU. */
  repeatModel(): void {
    const encoder = this.gpu.device.createCommandEncoder();
    this.encodeModel(encoder);
    this.gpu.device.queue.submit([encoder.finish()]);
  }

  /** Typical milliseconds per frame at the given size, after letting the GPU raise its clock speed. */
  async measure(width: number, height: number, warmupMs = 150, runs = 7): Promise<number> {
    this.resize(width, height);
    const once = async () => {
      const begin = performance.now();
      this.repeatModel();
      await this.gpu.device.queue.onSubmittedWorkDone();
      return performance.now() - begin;
    };
    for (const end = performance.now() + warmupMs; performance.now() < end; ) await once();
    const samples: number[] = [];
    for (let i = 0; i < runs; i++) samples.push(await once());
    return samples.sort((a, b) => a - b)[runs >> 1];
  }

  /** Copy the raw model output back to the CPU as [y][x][channel], channels padded to a multiple of 4. */
  async readFeatures(): Promise<Float32Array> {
    const { features } = this.requireFrame();
    const source = features[features.length - 1];
    const { device } = this.gpu;
    const read = device.createBuffer({ size: source.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, read, 0, source.size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const bytes = read.getMappedRange().slice(0);
    read.destroy();
    return scalarOf(this.variant) === 'f16'
      ? Float32Array.from(new Uint16Array(bytes), fromHalf)
      : new Float32Array(bytes);
  }

  destroy(): void {
    this.releaseFrame();
    for (const { weights, bias } of this.convs) {
      weights.destroy();
      bias.destroy();
    }
    this.queries?.set.destroy();
    this.queries?.resolve.destroy();
    this.queries?.read.destroy();
  }

  private encodeModel(encoder: GPUCommandEncoder): void {
    const { convGroups } = this.requireFrame();
    this.convs.forEach(({ pipeline }, i) => this.dispatch(encoder, i + 1, pipeline, convGroups[i]));
  }

  private dispatch(encoder: GPUCommandEncoder, index: number, pipeline: GPUComputePipeline, group: GPUBindGroup) {
    const { width, height } = this.requireFrame();
    const timestampWrites = this.queries && {
      querySet: this.queries.set,
      beginningOfPassWriteIndex: index * 2,
      endOfPassWriteIndex: index * 2 + 1,
    };
    const pass = encoder.beginComputePass({ timestampWrites });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
    pass.end();
  }

  private resolveQueries(encoder: GPUCommandEncoder): void {
    const { set, resolve, read } = this.queries!;
    encoder.resolveQuerySet(set, 0, set.count, resolve, 0);
    encoder.copyBufferToBuffer(resolve, 0, read, 0, read.size);
  }

  private bind(pipeline: GPUComputePipeline | GPURenderPipeline, resources: GPUBindingResource[]): GPUBindGroup {
    return this.gpu.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: resources.map((resource, binding) => ({ binding, resource })),
    });
  }

  private upload(values: Float32Array<ArrayBuffer>): GPUBuffer {
    const data = scalarOf(this.variant) === 'f16' ? evenLength(toHalfArray(values)) : values;
    const buffer = this.gpu.device.createBuffer({
      size: data.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.gpu.device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  }

  private requireFrame(): Frame {
    if (!this.frame) throw new Error('Call resize() first');
    return this.frame;
  }

  private releaseFrame(): void {
    if (!this.frame) return;
    const { small, luma, features, view } = this.frame;
    for (const resource of [small, luma, view, ...features]) resource.destroy();
    this.frame = undefined;
  }
}

/** Buffer writes must be a multiple of 4 bytes, so 16-bit data needs an even number of values. */
function evenLength(values: Uint16Array<ArrayBuffer>): Uint16Array<ArrayBuffer> {
  if (values.length % 2 === 0) return values;
  const padded = new Uint16Array(values.length + 1);
  padded.set(values);
  return padded;
}
