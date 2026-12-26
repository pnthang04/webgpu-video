import { Controller } from './controller';
import { loadModel, loadRegistry } from './engine/model';
import { openGpu, Upscaler } from './engine/upscaler';
import { DEFAULT } from './labels';
import { type FrameEvent, openPlayer, type Player } from './player';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const video = $<HTMLVideoElement>('video');
const canvas = $<HTMLCanvasElement>('view');
const split = $<HTMLInputElement>('split');
const modeSelect = $<HTMLSelectElement>('mode');
const playButton = $<HTMLButtonElement>('play');

/** Frames the GPU may have queued. More would add delay instead of speed. */
const MAX_IN_FLIGHT = 2;
/** Taller videos are shrunk to this first. */
const MAX_HEIGHT = 480;

function say(text: string, isError = false): void {
  $('message').textContent = text;
  $('message').classList.toggle('error', isError);
}

async function start(): Promise<void> {
  const gpu = await openGpu();
  const { live } = await loadRegistry('./models');
  const model = await loadModel(`./models/${live}`);
  const format = navigator.gpu.getPreferredCanvasFormat();
  const context = canvas.getContext('webgpu')!;
  context.configure({ device: gpu.device, format, alphaMode: 'opaque' });
  gpu.device.addEventListener('uncapturederror', (event) => say(`Lỗi GPU: ${event.error.message}`, true));
  void gpu.device.lost.then(({ message }) => say(`GPU đã ngắt kết nối. Hãy tải lại trang. ${message}`, true));
  $('gpu-name').textContent = gpu.name;

  say('Đang chuẩn bị shader cho GPU của bạn. Lần đầu có thể mất vài giây…');
  const upscaler = await Upscaler.create(gpu, model, DEFAULT);
  const controller = new Controller();
  let hasResult = false;
  let modelIsLive = false;
  let inFlight = 0;
  let trialRunning = false;
  let dropped = 0;
  let warned = false;
  let finished: number[] = [];
  let timings: number[] = [];
  let player: Player | undefined;
  let last: FrameEvent | undefined;

  const draw = () => {
    if (hasResult) upscaler.draw(context.getCurrentTexture(), modelIsLive ? split.valueAsNumber : 1);
  };

  /** Time the model on this frame without showing the result. */
  const runTrial = async (frameMs: number) => {
    trialRunning = true;
    // Let earlier frames finish first, so that only the model is measured.
    await gpu.device.queue.onSubmittedWorkDone();
    const begin = performance.now();
    upscaler.repeatModel();
    const ok = await gpu.device.queue.onSubmittedWorkDone().then(
      () => true,
      () => false,
    );
    const now = performance.now();
    trialRunning = false;
    if (modeSelect.value === 'auto') controller.trialDone(ok ? now - begin : null, frameMs, now);
  };

  const processFrame = (event: FrameEvent) => {
    const now = performance.now();
    last = event;
    for (let i = 0; i < event.skipped; i++) controller.frame(true, now);
    const isLate = inFlight >= MAX_IN_FLIGHT;
    controller.frame(isLate, now);
    dropped += event.skipped + (isLate ? 1 : 0);
    if (isLate) return;
    const height = Math.min(MAX_HEIGHT, event.height);
    const width = Math.round((height * event.width) / event.height);
    upscaler.resize(width, height);
    if (canvas.width !== width * model.scale || canvas.height !== height * model.scale) {
      canvas.width = width * model.scale;
      canvas.height = height * model.scale;
      $('stage').style.aspectRatio = `${width} / ${height}`;
      $('size').textContent = `${width}×${height} → ${canvas.width}×${canvas.height}`;
    }
    if (event.height > MAX_HEIGHT && !warned) {
      warned = true;
      say(`Video cao ${event.height}p được thu về ${MAX_HEIGHT}p để thử. Với video đã nét sẵn, xem bản gốc vẫn tốt hơn.`);
    }
    modelIsLive = modeSelect.value === 'on' || controller.phase === 'live';
    const runModel = modelIsLive || controller.phase === 'shadow';
    upscaler.process(event.source, { runModel, measure: true });
    hasResult = true;
    draw();
    inFlight++;
    void gpu.device.queue.onSubmittedWorkDone().then(() => {
      inFlight--;
      finished.push(performance.now());
    });
    if (runModel) {
      void upscaler.readTimings().then((latest) => {
        // Average over recent frames so the numbers stay readable.
        if (latest) timings = latest.map((ms, i) => (timings[i] === undefined ? ms : timings[i] * 0.9 + ms * 0.1));
      });
    } else if (!trialRunning && controller.wantsTrial(now)) {
      void runTrial(event.frameMs);
    }
  };

  const restart = () => {
    controller.reset(performance.now());
    timings = [];
    dropped = 0;
    finished = [];
  };
  split.addEventListener('input', () => {
    $('divider').style.left = `${split.valueAsNumber * 100}%`;
    draw();
  });
  modeSelect.addEventListener('change', restart);
  playButton.addEventListener('click', () => {
    if (!player) return;
    if (!player.paused) {
      player.pause();
      playButton.textContent = 'Phát';
      // A still picture has no deadline, so it always gets the model.
      if (hasResult && !modelIsLive) {
        upscaler.repeatModel();
        modelIsLive = true;
        draw();
      }
      return;
    }
    playButton.textContent = 'Tạm dừng';
    controller.reset(performance.now());
    void player.play();
  });

  let request = 0;
  const open = async (file: Blob, name: string) => {
    const current = ++request;
    player?.close();
    player = undefined;
    hasResult = modelIsLive = false;
    last = undefined;
    warned = false;
    restart();
    try {
      const opened = await openPlayer(file, video, processFrame);
      // Another file was chosen in the meantime.
      if (current !== request) return opened.close();
      player = opened;
      say(`Đang phát: ${name}. Kéo ngang trên hình để so sánh.`);
      await player.play();
      playButton.textContent = 'Tạm dừng';
    } catch {
      if (current !== request) return;
      say(`Không phát được ${name}. Trình duyệt có thể không hỗ trợ định dạng này.`, true);
    }
  };
  $<HTMLInputElement>('file').addEventListener('change', (event) => {
    const file = (event.target as HTMLInputElement).files?.[0];
    if (file) void open(file, file.name);
  });

  setInterval(() => {
    const now = performance.now();
    finished = finished.filter((time) => now - time < 1000);
    $('fps').textContent = !player || player.paused ? '–' : String(finished.length);
    $('dropped').textContent = String(dropped);
    $('decoder').textContent = !last ? '–' : player?.decodesOnCpu ? 'CPU' : 'Trình duyệt tự chọn';
    $('state').textContent = !hasResult ? '–' : modelIsLive
      ? 'Đang làm nét'
      : controller.phase === 'shadow'
        ? 'Đang thử ngầm trên GPU'
        : 'Bản gốc, GPU chưa kịp';
    const total = timings.reduce((sum, ms) => sum + ms, 0);
    $('gpu-time').textContent = timings.length ? `${total.toFixed(1)} ms` : gpu.hasTimestamps ? '–' : 'không đo được';
    $('passes').replaceChildren(
      ...timings.map((ms, i) => {
        const row = document.createElement('li');
        const bar = document.createElement('b');
        bar.style.width = `${(ms / Math.max(...timings, 0.01)) * 100}%`;
        const [name, value] = [upscaler.passNames[i], `${ms.toFixed(2)} ms`].map((text) =>
          Object.assign(document.createElement('span'), { textContent: text }),
        );
        row.append(name, bar, value);
        return row;
      }),
    );
  }, 500);

  const sample = await fetch('./samples/big-buck-bunny-360p.mp4');
  await open(await sample.blob(), 'clip mẫu Big Buck Bunny');
}

start().catch((error: Error) => say(error.message, true));
