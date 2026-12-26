import type { Gpu } from './engine/upscaler';

/**
 * Two ceilings of this GPU, measured with shaders that do nothing else: how fast it can move data
 * and how fast it can multiply and add. A convolution cannot beat either, so comparing with them
 * shows how much room is left.
 */
export async function probe({ device, hasTimestamps }: Gpu): Promise<{ copyGBs: number; gflops: number } | null> {
  if (!hasTimestamps) return null;
  const bytes = 64 << 20;
  const [source, target] = [0, 1].map(() => device.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE }));
  const copy = `
@group(0) @binding(0) var<storage, read_write> dst: array<vec4f>;
@group(0) @binding(1) var<storage, read> src: array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let at = (id.y * 65535 * 64 + id.x) * 4;
  dst[at] = src[at]; dst[at + 1] = src[at + 1]; dst[at + 2] = src[at + 2]; dst[at + 3] = src[at + 3];
}`;
  const [accumulators, steps, groups] = [8, 256, 16384];
  const each = (line: (i: number) => string) => Array.from({ length: accumulators }, (_, i) => line(i)).join(' ');
  const multiply = `
@group(0) @binding(0) var<storage, read_write> dst: array<vec4f>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let k = vec4f(0.999, 0.998, 0.997, 0.996) + f32(id.x) * 1e-9;
  ${each((i) => `var a${i} = k * ${i + 1}.0;`)}
  for (var i = 0; i < ${steps}; i++) { ${each((i) => `a${i} = fma(a${i}, k, k);`)} }
  dst[id.x] = ${each((i) => `a${i}${i < accumulators - 1 ? ' +' : ''}`)};
}`;
  const copyMs = await time(device, copy, [target, source], bytes / 64 / 64);
  const multiplyMs = await time(device, multiply, [target], groups);
  source.destroy();
  target.destroy();
  return {
    copyGBs: Math.round((2 * bytes) / copyMs / 1e6),
    gflops: Math.round((groups * 64 * steps * accumulators * 4 * 2) / multiplyMs / 1e6),
  };
}

async function time(device: GPUDevice, code: string, buffers: GPUBuffer[], groups: number): Promise<number> {
  const module = device.createShaderModule({ code });
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module } });
  const entries = buffers.map((buffer, binding) => ({ binding, resource: { buffer } }));
  const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
  const set = device.createQuerySet({ type: 'timestamp', count: 2 });
  const resolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const read = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const samples: number[] = [];
  for (let run = 0; run < 40; run++) {
    const encoder = device.createCommandEncoder();
    const timestampWrites = { querySet: set, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 };
    const pass = encoder.beginComputePass({ timestampWrites });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(groups % 65535 || 65535, Math.ceil(groups / 65535));
    pass.end();
    encoder.resolveQuerySet(set, 0, 2, resolve, 0);
    encoder.copyBufferToBuffer(resolve, 0, read, 0, 16);
    device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const [start, end] = new BigUint64Array(read.getMappedRange().slice(0));
    read.unmap();
    samples.push(Number(end - start) / 1e6);
  }
  for (const resource of [set, resolve, read]) resource.destroy();
  // The first runs raise the clock speed and are left out.
  return samples.slice(10).sort((a, b) => a - b)[15];
}
