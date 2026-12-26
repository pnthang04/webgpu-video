import * as ort from 'onnxruntime-web/webgpu';
import fixture from '../tests/fixtures/espcn-x3.json';
import { pixelShuffle } from './engine/cpu';
import { loadModel, type Model } from './engine/model';
import type { Variant } from './engine/shaders';
import { fastVariants, type Gpu, openGpu, Upscaler } from './engine/upscaler';
import { groupsOf4 } from './engine/weights';
import { VARIANT_LABELS } from './labels';

const WIDTH = 640;
const HEIGHT = 360;
/** Small enough for the naive version, which can hang the GPU at video size. */
const TINY = [96, 54] as const;
/** Laptop GPUs start at a low clock speed. Without this, whatever runs first looks slow. */
const WARMUP_MS = 1000;
const RUNS = 40;
/** Slow variants stop here, but never before MIN_RUNS. */
const BUDGET_MS = 8000;
const MIN_RUNS = 15;

interface Result {
  id: string;
  label: string;
  medianMs: number;
  p95Ms: number;
  runs: number;
  /** Largest difference from ONNX Runtime on the CPU, for brightness from 0 to 1. */
  maxError: number;
}

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const say = (text: string) => ($('message').textContent = text);

const maxError = (actual: Float32Array) =>
  fixture.output.reduce((worst, value, i) => Math.max(worst, Math.abs(value - actual[i])), 0);

function noise(count: number): Float32Array<ArrayBuffer> {
  let state = 1;
  return Float32Array.from({ length: count }, () => (state = (state * 48271) % 2147483647) / 2147483647);
}

/** Time from sending the work until the GPU has finished it. Input and output both stay on the GPU. */
async function time(run: () => Promise<void>): Promise<Pick<Result, 'medianMs' | 'p95Ms' | 'runs'>> {
  const samples: number[] = [];
  const start = performance.now();
  while (performance.now() - start < WARMUP_MS) await run();
  while (samples.length < RUNS) {
    if (samples.length >= MIN_RUNS && performance.now() - start > BUDGET_MS) break;
    const begin = performance.now();
    await run();
    samples.push(performance.now() - begin);
  }
  samples.sort((a, b) => a - b);
  const at = (fraction: number) => samples[Math.floor(samples.length * fraction)];
  return { medianMs: at(0.5), p95Ms: at(0.95), runs: samples.length };
}

async function benchOnnxRuntime(): Promise<Result> {
  const session = await ort.InferenceSession.create('./models/espcn-x3.onnx', {
    executionProviders: ['webgpu'],
    preferredOutputLocation: 'gpu-buffer',
  });
  const device = (await ort.env.webgpu.device) as GPUDevice;
  const run = async (luma: Float32Array<ArrayBuffer>, width: number, height: number) => {
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const gpuBuffer = device.createBuffer({ size: luma.byteLength, usage });
    device.queue.writeBuffer(gpuBuffer, 0, luma);
    const input = ort.Tensor.fromGpuBuffer(gpuBuffer, { dataType: 'float32', dims: [1, 1, height, width] });
    return {
      once: async () => (await session.run({ [session.inputNames[0]]: input }))[session.outputNames[0]],
      free: () => gpuBuffer.destroy(),
    };
  };
  const check = await run(Float32Array.from(fixture.input), fixture.width, fixture.height);
  const output = await check.once();
  const error = maxError((await output.getData(true)) as Float32Array);
  check.free();

  const bench = await run(noise(WIDTH * HEIGHT), WIDTH, HEIGHT);
  const timing = await time(async () => {
    const result = await bench.once();
    await device.queue.onSubmittedWorkDone();
    result.dispose();
  });
  bench.free();
  await session.release();
  return { id: 'onnxruntime-web', label: 'ONNX Runtime Web (WebGPU)', ...timing, maxError: error };
}

async function benchVariant(gpu: Gpu, model: Model, variant: Variant): Promise<Result> {
  say(`Đang đo: ${VARIANT_LABELS[variant]}…`);
  const upscaler = await Upscaler.create(gpu, model, variant);
  upscaler.resize(fixture.width, fixture.height);
  upscaler.runModel(Float32Array.from(fixture.input));
  const { scale } = model;
  const stride = groupsOf4(scale * scale) * 4;
  const error = maxError(pixelShuffle(await upscaler.readFeatures(), fixture.width, fixture.height, scale, stride));

  upscaler.resize(WIDTH, HEIGHT);
  upscaler.runModel(noise(WIDTH * HEIGHT));
  const timing = await time(async () => {
    upscaler.repeatModel();
    await gpu.device.queue.onSubmittedWorkDone();
  });
  upscaler.destroy();
  return { id: variant, label: VARIANT_LABELS[variant], ...timing, maxError: error };
}

/** How much the packed layout helps, on a tiny image. */
async function benchNaive(gpu: Gpu, model: Model) {
  say(`Đang đo: ${VARIANT_LABELS.naive}…`);
  const ms: number[] = [];
  for (const variant of ['naive', 'packed'] as const) {
    const upscaler = await Upscaler.create(gpu, model, variant);
    ms.push(await upscaler.measure(...TINY, 300, 9));
    upscaler.destroy();
  }
  return { input: TINY, naiveMs: ms[0], packedMs: ms[1] };
}

function show(results: Result[]): void {
  const baseline = results[0].medianMs;
  $('rows').replaceChildren(
    ...results.map((r) => {
      const row = document.createElement('tr');
      const cells = [
        r.label,
        `${r.medianMs.toFixed(1)} ms`,
        (1000 / r.medianMs).toFixed(0),
        `${(baseline / r.medianMs).toFixed(2)}×`,
        r.maxError.toExponential(1),
      ];
      row.append(...cells.map((text) => Object.assign(document.createElement('td'), { textContent: text })));
      return row;
    }),
  );
}

const runButton = $<HTMLButtonElement>('run');
const copyButton = $<HTMLButtonElement>('copy');
let report = '';

async function runBenchmark(): Promise<string> {
  say('Đang đo: ONNX Runtime Web…');
  const reference = await benchOnnxRuntime();
  const gpu = await openGpu();
  let gpuError = '';
  gpu.device.addEventListener('uncapturederror', (event) => (gpuError ||= event.error.message));
  const model = await loadModel('./models/espcn-x3');
  const results = [reference];
  for (const variant of fastVariants(gpu)) results.push(await benchVariant(gpu, model, variant));
  const tiny = await benchNaive(gpu, model);
  gpu.device.destroy();
  if (gpuError) throw new Error(gpuError);

  show(results);
  const gain = (tiny.naiveMs / tiny.packedMs).toFixed(0);
  say(
    `Xong. GPU: ${gpu.name}. Ảnh vào ${WIDTH}×${HEIGHT}, trung vị của tối đa ${RUNS} lần. ` +
      `Riêng ở ảnh ${TINY.join('×')}, gộp 4 kênh nhanh gấp ${gain} lần cách cơ bản.`,
  );
  const details = { date: new Date().toISOString(), gpu: gpu.name, browser: navigator.userAgent };
  return JSON.stringify({ ...details, input: [WIDTH, HEIGHT], results, tiny }, null, 2);
}

// scripts/bench.mjs calls this directly.
Object.assign(window, { runBenchmark });

runButton.addEventListener('click', async () => {
  runButton.disabled = true;
  try {
    report = await runBenchmark();
    copyButton.disabled = false;
  } catch (error) {
    say(`Không đo được: ${(error as Error).message}`);
  } finally {
    runButton.disabled = false;
  }
});
copyButton.addEventListener('click', () => void navigator.clipboard.writeText(report));
