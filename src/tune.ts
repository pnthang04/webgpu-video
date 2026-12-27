import { checkError, checkSparse } from './check';
import { inputChannels, loadModel } from './engine/model';
import type { Kernel } from './engine/shaders';
import { openGpu, Upscaler } from './engine/upscaler';
import { KERNELS as SHIPPED, NAIVE } from './labels';
import { probe } from './probe';

/**
 * Try many ways of writing the shaders on this GPU. Open tune.html or run
 *
 *   node scripts/bench.mjs --url 'http://127.0.0.1:5199/tune.html#kernels=f32_8x8_2x2,f32_8x8_1x1_4'
 *
 * A kernel is written as precision, workgroup size and pixels per invocation, optionally followed by
 * output groups per invocation, "half", "planar" and "sparse".
 */
const KERNELS = ['f32', 'f16'].flatMap((s) => ['1x1', '2x1', '2x2'].map((block) => `${s}_8x8_${block}`));

function parseKernel(text: string): Kernel {
  const [scalar, workgroup, block, ...options] = text.split('_');
  const pair = (value: string) => value.split('x').map(Number) as [number, number];
  return {
    scalar: scalar as Kernel['scalar'],
    workgroup: pair(workgroup),
    block: pair(block),
    outGroups: options.map(Number).find(Boolean),
    halfStorage: options.includes('half'),
    planar: options.includes('planar'),
    sparse: options.includes('sparse'),
  };
}

const median = (values: number[]) => values.sort((a, b) => a - b)[values.length >> 1];

/**
 * Compare every shader on the site with ONNX Runtime and fail when one is off. Speed does not matter
 * here, so this also runs on a software GPU: see the CI workflow. `#check` alone checks every model.
 */
async function checkShaders(models: string[]): Promise<string> {
  const gpu = await openGpu();
  let gpuError = '';
  gpu.device.addEventListener('uncapturederror', (event) => (gpuError ||= event.error.message));
  const rows = [];
  for (const name of models) {
    const model = await loadModel(`./models/${name}`);
    for (const [label, kernel] of Object.entries({ 'Bản đơn giản': NAIVE, ...SHIPPED })) {
      if (kernel.naive && model.head) continue; // Only written for plain convolutions.
      const upscaler = await Upscaler.create(gpu, model, kernel);
      const error = await checkError(upscaler, model);
      // Random noise is the worst case for 16-bit storage. On real video it makes no visible difference.
      const limit = upscaler.kernel.halfStorage ? 0.02 : 1e-4;
      rows.push({ model: name, kernel: label, error, limit, ok: error <= limit });
      if (upscaler.kernel.sparse) {
        const { error, recomputed } = await checkSparse(gpu, upscaler);
        const isPartial = !gpu.hasTimestamps || recomputed < 1;
        rows.push({ model: name, kernel: 'Chỉ vùng thay đổi', error, limit: 0, recomputed, ok: error === 0 && isPartial });
      }
      upscaler.destroy();
    }
  }
  if (gpuError) throw new Error(gpuError);
  const report = `{"gpu":"${gpu.name}","rows":[\n${rows.map((row) => JSON.stringify(row)).join(',\n')}\n]}`;
  if (!rows.every((row) => row.ok)) throw new Error(report);
  return report;
}

async function runBenchmark(): Promise<string> {
  const options = new URLSearchParams(location.hash.slice(1));
  if (options.has('check')) {
    return checkShaders(options.get('check') ? options.get('check')!.split(',') : ['espcn-x3', 'spanv2-x4', 'spanv2h-x4']);
  }
  const name = options.get('model') ?? 'spanv2-x4';
  const size = (options.get('size') ?? '480x270').split('x').map(Number) as [number, number];
  const rounds = Number(options.get('rounds') ?? 5);
  const kernels = options.get('kernels')?.split(',') ?? KERNELS;
  const gpu = await openGpu();
  let gpuError = '';
  gpu.device.addEventListener('uncapturederror', (event) => (gpuError ||= event.error.message));
  const model = await loadModel(`./models/${name}`);
  const candidates = [];
  for (const kernel of kernels) {
    const upscaler = await Upscaler.create(gpu, model, parseKernel(kernel));
    const error = await checkError(upscaler, model);
    candidates.push({ kernel, upscaler, error, samples: [] as number[], passes: [] as number[][] });
  }
  // Real content matters: with an all-zero image some GPUs are much faster.
  const noise = Float32Array.from({ length: size[0] * size[1] * inputChannels(model) }, Math.random);
  // Take turns, so that a GPU that heats up or changes clock speed affects every candidate alike.
  for (let round = 0; round < rounds; round++) {
    for (const { upscaler, samples, passes } of candidates) {
      upscaler.resize(...size);
      if (options.get('input') !== 'zero') upscaler.runModel(noise);
      samples.push(await upscaler.measure(...size, round ? 60 : 300, 7));
      passes.push(await upscaler.timeModel());
      upscaler.release();
    }
  }
  const rows = candidates
    .map(({ kernel, error, samples, passes }) => ({
      kernel,
      ms: Number(median(samples).toFixed(2)),
      min: Number(Math.min(...samples).toFixed(2)),
      gpuMs: Number(median(passes.map((p) => p.reduce((a, b) => a + b, 0))).toFixed(2)),
      passes: passes[0].map((_, i) => Number(median(passes.map((p) => p[i])).toFixed(2))),
      maxError: error,
    }))
    .sort((a, b) => a.ms - b.ms);
  const limits = await probe(gpu);
  gpu.device.destroy();
  if (gpuError) throw new Error(gpuError);
  return `{"gpu":"${gpu.name}","model":"${name}","size":[${size}],"limits":${JSON.stringify(limits)},"rows":[\n${rows.map((r) => JSON.stringify(r)).join(',\n')}\n]}`;
}

Object.assign(window, { runBenchmark });
document.getElementById('run')!.addEventListener('click', async () => {
  const output = document.getElementById('output')!;
  output.textContent = 'Đang đo…';
  output.textContent = await runBenchmark().catch((error: Error) => error.message);
});
