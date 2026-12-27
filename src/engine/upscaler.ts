import { inputChannels, type Model, reach } from './model';
import {
  CELL,
  cellsShader,
  convShader,
  groupBytes,
  headShader,
  type Kernel,
  PAD,
  prepareShader,
  presentShader,
  workgroups,
} from './shaders';
import { fromHalf, groupsOf4, packBias, packHead, packWeights, toHalfArray } from './weights';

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
      maxComputeWorkgroupStorageSize: adapter.limits.maxComputeWorkgroupStorageSize,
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

/**
 * GPUs that slow the model down to less than half its speed for seconds at a time while playing video.
 * The driver drops the memory clock from 988 to 198 MHz, because the model, paced at 30 fps, does not
 * look busy enough. Copying this many MB after every frame prevents it and costs about 3 ms.
 * Measured on an RX 5500M, see docs/EXPERIMENTS.md. Other GPUs are left alone until measured.
 */
const KEEP_MEMORY_BUSY_MB: Record<string, number> = { 'amd rdna-1': 128 };
const COPY_MB = 16;

interface Frame {
  width: number;
  height: number;
  small: GPUTexture;
  pixels: GPUBuffer;
  features: GPUBuffer[];
  view: GPUBuffer;
  groups: GPUBindGroup[];
  presentGroup: GPUBindGroup;
  cells?: Cells;
}

/** Which parts of the picture to recompute. See `cellsShader`. */
interface Cells {
  columns: number;
  rows: number;
  /** Changes since the last run of the model. */
  changed: GPUBuffer;
  marks: GPUBuffer;
  /** How many cells are marked. */
  marked: GPUBuffer;
  group: GPUBindGroup;
}

/** One compute pass of the model. */
interface Step {
  name: string;
  code: string;
  outChannels: number;
  weights: GPUBuffer[];
  /** Bind group entries after the size, the previous output and this output. */
  extra: (frame: Pick<Frame, 'pixels' | 'features'>) => GPUBuffer[];
}

/** Runs the model on video frames without the pixels ever leaving the GPU. */
export class Upscaler {
  readonly passNames: string[];
  private readonly sampler: GPUSampler;
  private readonly queries?: { set: GPUQuerySet; resolve: GPUBuffer; read: GPUBuffer };
  private readonly busywork?: { copies: number; source: GPUBuffer; target: GPUBuffer };
  private frame?: Frame;
  private prepareTexture?: GPUComputePipeline;
  /** Share of the picture that went through the layers in the latest measured frame. */
  recomputed = 1;

  /** Compile the shaders, all at once and off the main thread, since the driver may need seconds. */
  static async create(gpu: Gpu, model: Model, tuning: Kernel): Promise<Upscaler> {
    // Without a head, the last features are the image itself and are kept as they are.
    const kernel: Kernel = model.head ? tuning : { ...tuning, halfStorage: false, planar: false, sparse: false };
    const { device } = gpu;
    const color = inputChannels(model) === 3;
    // Many layers have the same shape and so the same shader. Compiling is slow, so do it once each.
    const compiled = new Map<string, Promise<GPUComputePipeline>>();
    const compute = (code: string) => {
      const pipeline =
        compiled.get(code) ??
        device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
        });
      compiled.set(code, pipeline);
      return pipeline;
    };
    const module = device.createShaderModule({ code: presentShader(kernel, model.scale, color) });
    const steps = createSteps(gpu, model, kernel);
    const [markCells, present, prepare, ...pipelines] = await Promise.all([
      kernel.sparse ? compute(cellsShader(reach(model))) : undefined,
      device.createRenderPipelineAsync({
        layout: 'auto',
        vertex: { module },
        fragment: { module, targets: [{ format: navigator.gpu.getPreferredCanvasFormat() }] },
      }),
      compute(prepareShader(kernel, color)),
      ...steps.map((step) => compute(step.code)),
    ]);
    return new Upscaler(gpu, model, kernel, present, prepare, steps, pipelines, markCells);
  }

  private constructor(
    private readonly gpu: Gpu,
    private readonly model: Model,
    readonly kernel: Kernel,
    private readonly present: GPURenderPipeline,
    private readonly prepare: GPUComputePipeline,
    private readonly steps: Step[],
    private readonly pipelines: GPUComputePipeline[],
    private readonly markCells?: GPUComputePipeline,
  ) {
    const { device } = gpu;
    this.sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    this.passNames = ['Chuẩn bị', ...steps.map((step) => step.name)];
    const copies = (KEEP_MEMORY_BUSY_MB[gpu.name] ?? 0) / COPY_MB;
    if (copies) {
      const buffer = (usage: number) => device.createBuffer({ size: COPY_MB << 20, usage });
      this.busywork = { copies, source: buffer(GPUBufferUsage.COPY_SRC), target: buffer(GPUBufferUsage.COPY_DST) };
    }
    if (gpu.hasTimestamps) {
      const count = this.passNames.length * 2;
      this.queries = {
        set: device.createQuerySet({ type: 'timestamp', count }),
        resolve: device.createBuffer({ size: count * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
        read: device.createBuffer({ size: count * 8 + 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      };
    }
  }

  /** Allocate everything that depends on the working size. Does nothing when the size is unchanged. */
  resize(width: number, height: number): void {
    if (this.frame?.width === width && this.frame.height === height) return;
    this.release();
    const { device } = this.gpu;
    const bytes = this.kernel.scalar === 'f16' ? 2 : 4;
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const image = (bytesPerPixel: number) => {
      const size = (width + 2 * PAD) * (height + 2 * PAD) * bytesPerPixel;
      return device.createBuffer({ size: Math.ceil(size / 4) * 4, usage });
    };
    const pixels = image(inputChannels(this.model) === 1 ? bytes : 4 * bytes);
    const sizes = this.steps.map((step) => groupsOf4(step.outChannels) * groupBytes(this.kernel));
    const slots = shareBuffers(this.model, sizes);
    const buffers = Array.from({ length: Math.max(...slots) + 1 }, (_, slot) =>
      image(Math.max(...sizes.filter((_, i) => slots[i] === slot))),
    );
    const features = slots.map((slot) => buffers[slot]);
    const view = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(view, 0, new Int32Array([width, height]));
    const small = device.createTexture({
      size: [width, height],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
    });
    const cells = this.markCells && this.createCells(this.markCells, width, height, view);
    const groups = this.steps.map((step, i) => {
      const used = [features[i - 1] ?? pixels, features[i], ...step.extra({ pixels, features })];
      if (cells) used.push(cells.marks);
      return this.bind(this.pipelines[i], [{ buffer: view, size: 8 }, ...used.map((buffer) => ({ buffer }))]);
    });
    const last = features[features.length - 1];
    const presentGroup = this.bind(this.present, [{ buffer: view }, small.createView(), this.sampler, { buffer: last }]);
    this.frame = { width, height, small, pixels, features, view, groups, presentGroup, cells };
    this.markAllChanged();
  }

  private createCells(pipeline: GPUComputePipeline, width: number, height: number, view: GPUBuffer): Cells {
    const [columns, rows] = [Math.ceil(width / CELL[0]), Math.ceil(height / CELL[1])];
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const [changed, marks, marked] = [columns * rows, columns * rows, 1].map((count) =>
      this.gpu.device.createBuffer({ size: count * 4, usage }),
    );
    const used = [changed, marks, marked].map((buffer) => ({ buffer }));
    const group = this.bind(pipeline, [{ buffer: view, size: 8 }, ...used]);
    return { columns, rows, changed, marks, marked, group };
  }

  /** Make the next run recompute the whole picture. */
  private markAllChanged(): void {
    const cells = this.frame?.cells;
    if (cells) this.gpu.device.queue.writeBuffer(cells.changed, 0, new Uint32Array(cells.columns * cells.rows).fill(1));
  }

  /**
   * Process one video frame. Draw it afterwards with `draw`. Without `runModel` only the plain side
   * is updated, and what changed is remembered for the next run. `measure` makes `readTimings` work.
   */
  process(source: HTMLVideoElement | VideoFrame | GPUTexture, { runModel = true, measure = false } = {}): void {
    const frame = this.requireFrame();
    const { device } = this.gpu;
    const encoder = device.createCommandEncoder();
    // The browser hands over the decoded frame directly; it is only valid until this task ends.
    const isTexture = source instanceof GPUTexture;
    const input = isTexture ? source.createView() : device.importExternalTexture({ source });
    const pipeline = isTexture ? this.pipelineForTextures() : this.prepare;
    const group = this.bind(pipeline, [
      { buffer: frame.view, size: 8 },
      input,
      this.sampler,
      frame.small.createView(),
      { buffer: frame.pixels },
      ...(frame.cells ? [{ buffer: frame.cells.changed }] : []),
    ]);
    const timed = measure && runModel && this.queries?.read.mapState === 'unmapped';
    const pass = this.beginPass(encoder, 0, timed);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(frame.width / 8), Math.ceil(frame.height / 8));
    pass.end();
    if (runModel) this.encodeModel(encoder, timed);
    if (timed) this.resolveQueries(encoder);
    if (runModel && this.busywork) {
      const { copies, source: from, target: to } = this.busywork;
      for (let i = 0; i < copies; i++) encoder.copyBufferToBuffer(from, 0, to, 0, from.size);
    }
    device.queue.submit([encoder.finish()]);
  }

  /** Only the shader check uses textures: Chrome on Linux cannot import video frames without a GPU. */
  private pipelineForTextures(): GPUComputePipeline {
    const code = prepareShader(this.kernel, inputChannels(this.model) === 3, 'texture_2d<f32>');
    this.prepareTexture ??= this.gpu.device.createComputePipeline({
      layout: 'auto',
      compute: { module: this.gpu.device.createShaderModule({ code }), entryPoint: 'main' },
    });
    return this.prepareTexture;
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
    const bytes = read.getMappedRange().slice(0);
    read.unmap();
    const ticks = new BigUint64Array(bytes);
    const cells = this.frame?.cells;
    if (cells) this.recomputed = new Uint32Array(bytes)[this.passNames.length * 4] / (cells.columns * cells.rows);
    return this.passNames.map((_, i) => Number(ticks[i * 2 + 1] - ticks[i * 2]) / 1e6);
  }

  /** Upload an image as [y][x][channel] and run only the model. For the benchmark and the correctness check. */
  runModel(input: Float32Array): void {
    const { width, height, pixels } = this.requireFrame();
    const channels = inputChannels(this.model);
    const stored = channels === 1 ? 1 : 4;
    const stride = width + 2 * PAD;
    const padded = new Float32Array(stride * (height + 2 * PAD) * stored);
    input.forEach((value, at) => {
      const pixel = Math.floor(at / channels);
      const [x, y] = [pixel % width, Math.floor(pixel / width)];
      padded[((y + PAD) * stride + x + PAD) * stored + (at % channels)] = value;
    });
    this.gpu.device.queue.writeBuffer(pixels, 0, encode(padded, this.kernel));
    this.repeatModel();
  }

  /** Run the model again on the image already on the GPU, all of it. */
  repeatModel(): void {
    this.markAllChanged();
    const encoder = this.gpu.device.createCommandEncoder();
    this.encodeModel(encoder, false);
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

  /** Run the model once and return the GPU milliseconds of each of its passes, or [] when not available. */
  async timeModel(): Promise<number[]> {
    if (!this.queries) return [];
    this.markAllChanged();
    const encoder = this.gpu.device.createCommandEncoder();
    this.encodeModel(encoder, true);
    this.resolveQueries(encoder);
    this.gpu.device.queue.submit([encoder.finish()]);
    return (await this.readTimings())?.slice(1) ?? [];
  }

  /** Copy the model output back to the CPU as [y][x][channel], channels padded to a multiple of 4. */
  async readFeatures(): Promise<Float32Array> {
    const { features, width, height } = this.requireFrame();
    const source = features[features.length - 1];
    const { device } = this.gpu;
    const read = device.createBuffer({ size: source.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(source, 0, read, 0, source.size);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const bytes = read.getMappedRange().slice(0);
    read.destroy();
    const { scalar, halfStorage, planar } = this.kernel;
    const values =
      scalar === 'f16' || halfStorage ? Float32Array.from(new Uint16Array(bytes), fromHalf) : new Float32Array(bytes);
    const groups = groupsOf4(this.steps[this.steps.length - 1].outChannels);
    const stride = width + 2 * PAD;
    const plane = stride * (height + 2 * PAD);
    return Float32Array.from({ length: width * height * groups * 4 }, (_, at) => {
      const [channel, pixel] = [at % (groups * 4), Math.floor(at / (groups * 4))];
      const stored = (Math.floor(pixel / width) + PAD) * stride + (pixel % width) + PAD;
      const group = channel >> 2;
      return values[(planar ? group * plane + stored : stored * groups + group) * 4 + (channel & 3)];
    });
  }

  destroy(): void {
    this.release();
    for (const buffer of this.steps.flatMap((step) => step.weights)) buffer.destroy();
    this.busywork?.source.destroy();
    this.busywork?.target.destroy();
    this.queries?.set.destroy();
    this.queries?.resolve.destroy();
    this.queries?.read.destroy();
  }

  /** Timing each step needs a separate pass per step, which costs a little time itself. */
  private encodeModel(encoder: GPUCommandEncoder, timed: boolean): void {
    const { groups, width, height, cells } = this.requireFrame();
    if (cells) this.encodeCells(encoder, cells);
    const shared = timed ? undefined : encoder.beginComputePass();
    this.steps.forEach((step, i) => {
      // The head always handles one pixel per invocation.
      const kernel: Kernel = i < this.model.layers.length ? this.kernel : { ...this.kernel, block: [1, 1] };
      const size = workgroups(splitOutputs(kernel, this.model, i), width, height, groupsOf4(step.outChannels));
      const pass = shared ?? this.beginPass(encoder, i + 1, true);
      pass.setPipeline(this.pipelines[i]);
      pass.setBindGroup(0, groups[i]);
      pass.dispatchWorkgroups(...size);
      if (!shared) pass.end();
    });
    shared?.end();
  }

  /** Turn the changes since the last run into marks on the cells to compute, and forget them. */
  private encodeCells(encoder: GPUCommandEncoder, { columns, rows, changed, marked, group }: Cells): void {
    encoder.clearBuffer(marked);
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.markCells!);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(columns / 8), Math.ceil(rows / 8));
    pass.end();
    encoder.clearBuffer(changed);
  }

  private beginPass(encoder: GPUCommandEncoder, index: number, timed: boolean): GPUComputePassEncoder {
    if (!timed || !this.queries) return encoder.beginComputePass();
    const querySet = this.queries.set;
    return encoder.beginComputePass({
      timestampWrites: { querySet, beginningOfPassWriteIndex: index * 2, endOfPassWriteIndex: index * 2 + 1 },
    });
  }

  private resolveQueries(encoder: GPUCommandEncoder): void {
    const { set, resolve, read } = this.queries!;
    encoder.resolveQuerySet(set, 0, set.count, resolve, 0);
    encoder.copyBufferToBuffer(resolve, 0, read, 0, resolve.size);
    const marked = this.frame?.cells?.marked;
    if (marked) encoder.copyBufferToBuffer(marked, 0, read, resolve.size, 4);
  }

  private bind(pipeline: GPUComputePipeline | GPURenderPipeline, resources: GPUBindingResource[]): GPUBindGroup {
    return this.gpu.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: resources.map((resource, binding) => ({ binding, resource })),
    });
  }

  private requireFrame(): Frame {
    if (!this.frame) throw new Error('Call resize() first');
    return this.frame;
  }

  /** Free the image buffers. `resize` creates them again. */
  release(): void {
    if (!this.frame) return;
    const { small, pixels, features, view, cells } = this.frame;
    const marks = cells ? [cells.changed, cells.marks, cells.marked] : [];
    for (const resource of new Set([small, pixels, view, ...features, ...marks])) resource.destroy();
    this.frame = undefined;
  }
}

/**
 * Give every step an output buffer, reusing those whose content is no longer needed. SPANV2 gets by
 * with 4 buffers instead of 16. Steps only share a buffer when the size matches, because leftovers
 * in the padding would otherwise be read as part of the image.
 */
export function shareBuffers({ layers }: Pick<Model, 'layers'>, sizes: number[]): number[] {
  const lastUse = sizes.map((_, i) => i + 1);
  layers.forEach((layer, i) => {
    if (layer.attention) lastUse[layer.attention.skip] = Math.max(lastUse[layer.attention.skip], i);
  });
  const slots: number[] = [];
  const busyUntil: number[] = [];
  const slotSize: number[] = [];
  sizes.forEach((size, i) => {
    let slot = busyUntil.findIndex((until, k) => until < i && slotSize[k] === size);
    if (slot < 0) slot = busyUntil.length;
    slots.push(slot);
    busyUntil[slot] = lastUse[i];
    slotSize[slot] = size;
  });
  return slots;
}

/** Attention and the head need every output channel at once. */
function splitOutputs(kernel: Kernel, { layers }: Model, step: number): Kernel {
  return step < layers.length && !layers[step].attention ? kernel : { ...kernel, outGroups: undefined };
}

function createSteps(gpu: Gpu, model: Model, kernel: Kernel): Step[] {
  const { data, layers, head } = model;
  const upload = (values: Float32Array<ArrayBuffer>) => {
    const bytes = encode(values, kernel);
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
    const buffer = gpu.device.createBuffer({ size: bytes.byteLength, usage });
    gpu.device.queue.writeBuffer(buffer, 0, bytes);
    return buffer;
  };
  const steps = layers.map((layer, i): Step => {
    const { kernel: k, inChannels, outChannels, weightOffset, biasOffset, attention } = layer;
    const raw = data.slice(weightOffset, weightOffset + k ** 2 * inChannels * outChannels);
    const weights = [
      upload(kernel.naive ? raw : packWeights(layer, data)),
      upload(packBias(biasOffset, outChannels, data)),
    ];
    const guide = attention && [
      upload(packWeights({ kernel: 1, inChannels: outChannels, outChannels, weightOffset: attention.weightOffset }, data)),
      upload(packBias(attention.biasOffset, outChannels, data)),
    ];
    return {
      name: `Conv ${i + 1} (${inChannels}→${outChannels})${attention ? ' + attention' : ''}`,
      code: convShader(layer, splitOutputs(kernel, model, i)),
      outChannels,
      weights: [...weights, ...(guide ?? [])],
      extra: ({ features }) => (attention ? [...weights, features[attention.skip], ...guide!] : weights),
    };
  });
  if (head) {
    const weights = packHead(head, data).map(upload);
    const extra: Step['extra'] = ({ pixels }) => [pixels, ...weights];
    steps.push({ name: 'Ghép ảnh', code: headShader(head, kernel), outChannels: head.outChannels, weights, extra });
  }
  return steps;
}

/** Values in the precision of the shader. Buffer writes must be a multiple of 4 bytes. */
function encode(values: Float32Array<ArrayBuffer>, kernel: Kernel): Float32Array<ArrayBuffer> | Uint16Array<ArrayBuffer> {
  if (kernel.scalar === 'f32') return values;
  const half = new Uint16Array(Math.ceil(values.length / 2) * 2);
  half.set(toHalfArray(values));
  return half;
}
