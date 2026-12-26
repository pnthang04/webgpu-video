import * as ort from 'onnxruntime-web/webgpu';
import { checkError, errorOf, fixtureFor } from './check';
import { inputChannels, loadModel, type Model } from './engine/model';
import type { Kernel } from './engine/shaders';
import { type Gpu, openGpu, Upscaler } from './engine/upscaler';
import { KERNELS, NAIVE } from './labels';

const TESTS = [
  { file: 'spanv2-x4', width: 480, height: 270 },
  { file: 'espcn-x3', width: 640, height: 360 },
];
/** Small enough for the naive version, which can hang the GPU at video size. */
const TINY = [96, 54] as const;
/** Laptop GPUs start at a low clock speed. Without this, whatever runs first looks slow. */
const WARMUP_MS = 1000;
const RUNS = 40;
/** Slow variants stop here, but never before MIN_RUNS. */
const BUDGET_MS = 8000;
const MIN_RUNS = 15;

interface Result {
  label: string;
  medianMs: number;
  p95Ms: number;
  runs: number;
  /** Largest difference from ONNX Runtime on the CPU, for brightness from 0 to 1. */
  maxError: number;
}

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const say = (text: string) => ($('message').textContent = text);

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

/** [y][x][color] to [color][y][x], the order ONNX Runtime uses, or back. */
function transpose(values: ArrayLike<number>, colors: number, toPlanes: boolean): Float32Array<ArrayBuffer> {
  const pixels = values.length / colors;
  const result = new Float32Array(values.length);
  for (let p = 0; p < pixels; p++) {
    for (let c = 0; c < colors; c++) {
      if (toPlanes) result[c * pixels + p] = values[p * colors + c];
      else result[p * colors + c] = values[c * pixels + p];
    }
  }
  return result;
}

async function benchOnnxRuntime(file: string, model: Model, width: number, height: number): Promise<Result> {
  const session = await ort.InferenceSession.create(`./models/${file}.onnx`, {
    executionProviders: ['webgpu'],
    preferredOutputLocation: 'gpu-buffer',
  });
  const device = (await ort.env.webgpu.device) as GPUDevice;
  const colors = inputChannels(model);
  const run = async (image: ArrayLike<number>, w: number, h: number) => {
    const planes = transpose(image, colors, true);
    const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const gpuBuffer = device.createBuffer({ size: planes.byteLength, usage });
    device.queue.writeBuffer(gpuBuffer, 0, planes);
    const input = ort.Tensor.fromGpuBuffer(gpuBuffer, { dataType: 'float32', dims: [1, colors, h, w] });
    return {
      once: async () => (await session.run({ [session.inputNames[0]]: input }))[session.outputNames[0]],
      free: () => gpuBuffer.destroy(),
    };
  };
  const fixture = fixtureFor(model);
  const check = await run(fixture.input, fixture.width, fixture.height);
  const output = (await (await check.once()).getData(true)) as Float32Array;
  check.free();

  const bench = await run(noise(width * height * colors), width, height);
  const timing = await time(async () => {
    const result = await bench.once();
    await device.queue.onSubmittedWorkDone();
    result.dispose();
  });
  bench.free();
  await session.release();
  return { label: 'ONNX Runtime Web', ...timing, maxError: errorOf(transpose(output, colors, false), model) };
}

async function benchKernel(gpu: Gpu, model: Model, label: string, width: number, height: number): Promise<Result> {
  const upscaler = await Upscaler.create(gpu, model, KERNELS[label]);
  const error = await checkError(upscaler, model);
  upscaler.resize(width, height);
  upscaler.runModel(noise(width * height * inputChannels(model)));
  const timing = await time(async () => {
    upscaler.repeatModel();
    await gpu.device.queue.onSubmittedWorkDone();
  });
  upscaler.destroy();
  return { label, ...timing, maxError: error };
}

/** How much handling four channels at a time helps, on a tiny image. */
async function benchNaive(gpu: Gpu, model: Model) {
  say('Đang đo: cách cơ bản…');
  const ms: number[] = [];
  for (const kernel of [NAIVE, { ...NAIVE, naive: false }] satisfies Kernel[]) {
    const upscaler = await Upscaler.create(gpu, model, kernel);
    ms.push(await upscaler.measure(...TINY, 300, 9));
    upscaler.destroy();
  }
  return { input: TINY, naiveMs: ms[0], packedMs: ms[1] };
}

interface ModelReport {
  model: string;
  input: [number, number];
  results: Result[];
}

function show(reports: ModelReport[]): void {
  const row = (tag: 'td' | 'th', cells: string[]) => {
    const element = document.createElement('tr');
    element.append(...cells.map((textContent) => Object.assign(document.createElement(tag), { textContent })));
    return element;
  };
  $('rows').replaceChildren(
    ...reports.flatMap(({ model, input, results }) => [
      row('th', [`${model}, ảnh vào ${input.join('×')}`]),
      ...results.map((r) =>
        row('td', [
          r.label,
          `${r.medianMs.toFixed(1)} ms`,
          (1000 / r.medianMs).toFixed(0),
          `${(results[0].medianMs / r.medianMs).toFixed(2)}×`,
          r.maxError.toExponential(1),
        ]),
      ),
    ]),
  );
}

const runButton = $<HTMLButtonElement>('run');
const copyButton = $<HTMLButtonElement>('copy');
let report = '';

async function runBenchmark(): Promise<string> {
  const gpu = await openGpu();
  let gpuError = '';
  gpu.device.addEventListener('uncapturederror', (event) => (gpuError ||= event.error.message));
  const reports: ModelReport[] = [];
  let tiny;
  for (const { file, width, height } of TESTS) {
    const model = await loadModel(`./models/${file}`);
    say(`Đang đo ${model.name}: ONNX Runtime Web…`);
    const results = [await benchOnnxRuntime(file, model, width, height)];
    for (const label of Object.keys(KERNELS)) {
      say(`Đang đo ${model.name}: ${label}…`);
      results.push(await benchKernel(gpu, model, label, width, height));
    }
    reports.push({ model: model.name, input: [width, height], results });
    if (!model.head) tiny = await benchNaive(gpu, model);
  }
  gpu.device.destroy();
  if (gpuError) throw new Error(gpuError);

  show(reports);
  say(`Xong. GPU: ${gpu.name}. Trung vị của tối đa ${RUNS} lần chạy.`);
  const details = { date: new Date().toISOString(), gpu: gpu.name, browser: navigator.userAgent };
  return JSON.stringify({ ...details, reports, tiny }, null, 2);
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
