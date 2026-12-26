import { loadModel } from './engine/model';
import type { Variant } from './engine/shaders';
import { fastVariants, openGpu, Upscaler } from './engine/upscaler';
import { VARIANT_LABELS } from './labels';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const video = $<HTMLVideoElement>('video');
const canvas = $<HTMLCanvasElement>('view');
const split = $<HTMLInputElement>('split');
const heightSelect = $<HTMLSelectElement>('height');
const variantSelect = $<HTMLSelectElement>('variant');
const playButton = $<HTMLButtonElement>('play');

/** Frames the GPU may have queued. More would add delay instead of speed. */
const MAX_IN_FLIGHT = 2;

function say(text: string, isError = false): void {
  $('message').textContent = text;
  $('message').classList.toggle('error', isError);
}

async function start(): Promise<void> {
  const gpu = await openGpu();
  const model = await loadModel('./models/espcn-x3');
  const format = navigator.gpu.getPreferredCanvasFormat();
  const context = canvas.getContext('webgpu')!;
  context.configure({ device: gpu.device, format, alphaMode: 'opaque' });
  gpu.device.addEventListener('uncapturederror', (event) => say(`Lỗi GPU: ${event.error.message}`, true));
  void gpu.device.lost.then(({ message }) => say(`GPU đã ngắt kết nối. Hãy tải lại trang. ${message}`, true));
  $('gpu-name').textContent = gpu.name;

  // Which version wins depends on the GPU, so try them here and start with the fastest.
  say('Đang chuẩn bị shader và chọn cách tính nhanh nhất cho máy này…');
  const upscalers = new Map<Variant, Upscaler>();
  let best = Infinity;
  for (const variant of fastVariants(gpu)) {
    const candidate = await Upscaler.create(gpu, model, variant);
    const ms = await candidate.measure(320, 180);
    upscalers.set(variant, candidate);
    variantSelect.add(new Option(VARIANT_LABELS[variant], variant));
    if (ms < best) {
      best = ms;
      variantSelect.value = variant;
    }
  }
  let upscaler = upscalers.get(variantSelect.value as Variant)!;
  let hasResult = false;
  let inFlight = 0;
  let dropped = 0;
  let finished: number[] = [];
  let timings: number[] = [];

  const draw = () => {
    if (hasResult) upscaler.draw(context.getCurrentTexture(), split.valueAsNumber);
  };

  const processFrame = () => {
    if (video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
    if (inFlight >= MAX_IN_FLIGHT) {
      dropped++;
      return;
    }
    const height = Math.min(Number(heightSelect.value), video.videoHeight);
    const width = Math.round((height * video.videoWidth) / video.videoHeight);
    upscaler.resize(width, height);
    if (canvas.width !== width * model.scale || canvas.height !== height * model.scale) {
      canvas.width = width * model.scale;
      canvas.height = height * model.scale;
      $('stage').style.aspectRatio = `${width} / ${height}`;
      $('size').textContent = `${width}×${height} → ${canvas.width}×${canvas.height}`;
    }
    upscaler.process(video);
    hasResult = true;
    draw();
    inFlight++;
    void gpu.device.queue.onSubmittedWorkDone().then(() => {
      inFlight--;
      finished.push(performance.now());
    });
    void upscaler.readTimings().then((latest) => {
      // Average over recent frames so the numbers stay readable.
      if (latest) timings = latest.map((ms, i) => (timings[i] === undefined ? ms : timings[i] * 0.9 + ms * 0.1));
    });
  };

  const onVideoFrame = () => {
    processFrame();
    video.requestVideoFrameCallback(onVideoFrame);
  };
  video.requestVideoFrameCallback(onVideoFrame);

  const restart = () => {
    timings = [];
    dropped = 0;
    finished = [];
    if (video.paused) processFrame();
  };
  split.addEventListener('input', () => {
    $('divider').style.left = `${split.valueAsNumber * 100}%`;
    draw();
  });
  heightSelect.addEventListener('change', restart);
  variantSelect.addEventListener('change', () => {
    upscaler = upscalers.get(variantSelect.value as Variant)!;
    hasResult = false;
    restart();
  });
  playButton.addEventListener('click', () => (video.paused ? void video.play() : video.pause()));
  video.addEventListener('play', () => (playButton.textContent = 'Tạm dừng'));
  video.addEventListener('pause', () => (playButton.textContent = 'Phát'));

  let objectUrl = '';
  const open = async (url: string, name: string) => {
    video.src = url;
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
