import { Controller } from './controller';
import { loadModel } from './engine/model';
import { openGpu, Upscaler } from './engine/upscaler';
import { DEFAULT } from './labels';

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
  const model = await loadModel('./models/spanv2-x4');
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
  let finished: number[] = [];
  let timings: number[] = [];
  let frameMs = NaN;
  let lastMediaTime = NaN;

  const draw = () => {
    if (hasResult) upscaler.draw(context.getCurrentTexture(), modelIsLive ? split.valueAsNumber : 1);
  };

  /** Time the model on this frame without showing the result. */
  const runTrial = async () => {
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

  const processFrame = () => {
    if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
    const now = performance.now();
    const isLate = inFlight >= MAX_IN_FLIGHT;
    if (!video.paused) controller.frame(isLate, now);
    if (isLate) {
      dropped++;
      return;
    }
    const height = Math.min(MAX_HEIGHT, video.videoHeight);
    const width = Math.round((height * video.videoWidth) / video.videoHeight);
    upscaler.resize(width, height);
    if (canvas.width !== width * model.scale || canvas.height !== height * model.scale) {
      canvas.width = width * model.scale;
      canvas.height = height * model.scale;
      $('stage').style.aspectRatio = `${width} / ${height}`;
      $('size').textContent = `${width}×${height} → ${canvas.width}×${canvas.height}`;
    }
    // A paused video has no deadline, so it always gets the model.
    modelIsLive = modeSelect.value === 'on' || video.paused || controller.phase === 'live';
    const runModel = modelIsLive || controller.phase === 'shadow';
    upscaler.process(video, { runModel, measure: true });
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
      void runTrial();
    }
  };

  const onVideoFrame = (_: number, { mediaTime }: VideoFrameCallbackMetadata) => {
    const step = (mediaTime - lastMediaTime) * 1000;
    // The shortest recent step is the real frame time; skipped frames only make steps longer.
    if (step > 1 && step < 200) frameMs = Number.isNaN(frameMs) ? step : Math.min(frameMs * 1.01, step);
    lastMediaTime = mediaTime;
    processFrame();
    video.requestVideoFrameCallback(onVideoFrame);
  };
  video.requestVideoFrameCallback(onVideoFrame);

  const restart = () => {
    controller.reset(performance.now());
    timings = [];
    dropped = 0;
    finished = [];
    if (video.paused) processFrame();
  };
  split.addEventListener('input', () => {
    $('divider').style.left = `${split.valueAsNumber * 100}%`;
    draw();
  });
  modeSelect.addEventListener('change', restart);
  playButton.addEventListener('click', () => (video.paused ? void video.play() : video.pause()));
  video.addEventListener('play', () => (playButton.textContent = 'Tạm dừng'));
  video.addEventListener('pause', () => {
    playButton.textContent = 'Phát';
    processFrame();
  });

  let objectUrl = '';
  const open = async (url: string, name: string) => {
    video.src = url;
    frameMs = lastMediaTime = NaN;
    restart();
    try {
      await video.play();
      say(`Đang phát: ${name}. Kéo ngang trên hình để so sánh.`);
    } catch {
      say(`Không phát được ${name}. Trình duyệt có thể không hỗ trợ định dạng này.`, true);
    }
  };
  $<HTMLInputElement>('file').addEventListener('change', (event) => {
    const file = (event.target as HTMLInputElement).files?.[0];
    if (!file) return;
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = URL.createObjectURL(file);
    void open(objectUrl, file.name);
  });

  setInterval(() => {
    const now = performance.now();
    finished = finished.filter((time) => now - time < 1000);
    $('fps').textContent = video.paused ? '–' : String(finished.length);
    $('dropped').textContent = String(dropped);
    $('state').textContent = modelIsLive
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

  await open('./samples/big-buck-bunny-360p.mp4', 'clip mẫu Big Buck Bunny');
}

start().catch((error: Error) => say(error.message, true));
