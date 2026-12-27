import { loadModel } from './engine/model';
import { openGpu, Upscaler } from './engine/upscaler';
import { DEFAULT } from './labels';
import { openPlayer } from './player';

/**
 * How fast is the model during real playback, and what does it depend on? Every combination of
 *
 *   decoder: "cpu" or "gpu"
 *   copyMb:  megabytes copied inside video memory after every frame, to keep the memory busy
 *   sparse:  1 to recompute only what changed in the picture, 0 to recompute everything
 *
 * plays for some seconds, in random order so that a GPU warming up cannot favour one of them:
 *
 *   node scripts/bench.mjs --url 'http://127.0.0.1:5199/playback-test.html#seed=1&copyMb=0,64,128'
 *
 * Other options: decoder=cpu, sparse=0,1 and clip=/data/screencast-480.mp4, which is created by
 * scripts/make_screencast.py.
 *
 * Do not edit the source while it runs: the dev server would reload the page.
 */
const SECONDS = 8;
/** Left out at the start of each combination. */
const SETTLE_MS = 2000;
const SLOW_MS = 45;
const COPY_MB = 16;

const video = document.getElementById('video') as HTMLVideoElement;
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

async function runBenchmark(): Promise<string> {
  const options = new URLSearchParams(location.hash.slice(1));
  const copyMbs = (options.get('copyMb') ?? '0,64,128').split(',').map(Number);
  const decoders = (options.get('decoder') ?? 'cpu,gpu').split(',');
  const sparses = (options.get('sparse') ?? '1').split(',').map(Number);
  const cells = decoders.flatMap((decoder) =>
    copyMbs.flatMap((copyMb) => sparses.map((sparse) => ({ decoder, copyMb, sparse }))),
  );
  let state = Number(options.get('seed') ?? 1);
  const random = () => (state = (state * 48271) % 2147483647) / 2147483647;
  for (let i = cells.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [cells[i], cells[j]] = [cells[j], cells[i]];
  }

  // Without its usual name, the GPU does not get the workaround that is being tested here.
  const gpu = { ...(await openGpu()), name: 'workaround off' };
  const { device } = gpu;
  const model = await loadModel('./models/spanv2-x4');
  const upscalers = await Promise.all([false, true].map((sparse) => Upscaler.create(gpu, model, { ...DEFAULT, sparse })));
  const clip = await (await fetch(options.get('clip') ?? './samples/big-buck-bunny-360p.mp4')).blob();
  const [from, to] = [GPUBufferUsage.COPY_SRC, GPUBufferUsage.COPY_DST].map((usage) =>
    device.createBuffer({ size: COPY_MB << 20, usage }),
  );
  const cpuDecoder = globalThis.VideoDecoder;

  const rows = [];
  for (const { decoder, copyMb, sparse } of cells) {
    const upscaler = upscalers[sparse];
    // openPlayer falls back to the <video> element, and so to the GPU's decoder, without this class.
    if (decoder === 'cpu') globalThis.VideoDecoder = cpuDecoder;
    else delete (globalThis as { VideoDecoder?: unknown }).VideoDecoder; // player.ts checks whether it exists.

    const start = performance.now();
    const measuredFrom = Date.now() + SETTLE_MS;
    const samples: number[] = [];
    let recomputed = 0;
    let [frames, lost, inFlight] = [0, 0, 0];
    const player = await openPlayer(clip, video, ({ source, width, height, skipped }) => {
      frames += 1 + skipped;
      lost += skipped;
      if (inFlight >= 2) {
        lost++;
        return;
      }
      upscaler.resize(width, height);
      upscaler.process(source, { measure: true });
      const encoder = device.createCommandEncoder();
      for (let i = 0; i < copyMb; i += COPY_MB) encoder.copyBufferToBuffer(from, 0, to, 0, from.size);
      device.queue.submit([encoder.finish()]);
      inFlight++;
      void device.queue.onSubmittedWorkDone().then(() => inFlight--);
      void upscaler.readTimings().then((passes) => {
        if (!passes || performance.now() - start < SETTLE_MS) return;
        samples.push(passes.reduce((a, b) => a + b, 0));
        recomputed += upscaler.recomputed;
      });
    });
    if (player.decodesOnCpu !== (decoder === 'cpu')) throw new Error(`Cannot decode on the ${decoder}`);
    await player.play();
    await sleep(SECONDS * 1000);
    player.close();
    await device.queue.onSubmittedWorkDone();
    await sleep(200);
    upscaler.release();
    samples.sort((a, b) => a - b);
    rows.push({
      decoder,
      copyMb,
      sparse,
      /** Clock time, to match with scripts/gpu_clocks.py. */
      measuredFrom: new Date(measuredFrom).toISOString(),
      medianMs: Number(samples[samples.length >> 1].toFixed(1)),
      p95Ms: Number(samples[Math.floor(samples.length * 0.95)].toFixed(1)),
      recomputed: Number((recomputed / samples.length).toFixed(3)),
      slowShare: Number((samples.filter((ms) => ms > SLOW_MS).length / samples.length).toFixed(3)),
      lostShare: Number((lost / frames).toFixed(3)),
      measured: samples.length,
    });
  }
  device.destroy();
  return rows.map((row) => JSON.stringify(row)).join('\n');
}

Object.assign(window, { runBenchmark });
document.getElementById('run')!.addEventListener('click', async () => {
  const output = document.getElementById('output')!;
  output.textContent = 'Đang đo, khoảng một phút…';
  output.textContent = await runBenchmark().catch((error: Error) => error.message);
});
