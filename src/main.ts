import { loadModel, loadRegistry } from './engine/model';
import { openGpu, Upscaler } from './engine/upscaler';
import { DEFAULT } from './labels';
import type { FrameEvent } from './frames';
import { openPlayer, type Player } from './player';
import { Runner } from './runner';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const video = $<HTMLVideoElement>('video');
const canvas = $<HTMLCanvasElement>('view');
const split = $<HTMLInputElement>('split');
const modeSelect = $<HTMLSelectElement>('mode');
const playButton = $<HTMLButtonElement>('play');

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
  let hasResult = false;
  let modelIsLive = false;
  let warned = false;
  let player: Player | undefined;
  let last: FrameEvent | undefined;

  const draw = () => {
    if (hasResult) upscaler.draw(context.getCurrentTexture(), modelIsLive ? split.valueAsNumber : 1);
  };
  const fit = (width: number, height: number): [number, number] => {
    const fitted = Math.min(MAX_HEIGHT, height);
    return [Math.round((fitted * width) / height), fitted];
  };
  const runner = new Runner(gpu, upscaler, {
    fit,
    show: (isLive) => {
      modelIsLive = isLive;
      hasResult = true;
      draw();
    },
  });

  const processFrame = (event: FrameEvent) => {
    last = event;
    const [width, height] = fit(event.width, event.height);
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
    runner.process(event);
  };

  const restart = () => {
    runner.force = modeSelect.value === 'on';
    runner.restart();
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
    runner.controller.reset(performance.now());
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
    const { timings } = runner;
    $('fps').textContent = !player || player.paused ? '–' : String(runner.fps);
    $('dropped').textContent = String(runner.dropped);
    $('decoder').textContent = !last ? '–' : player?.decodesOnCpu ? 'CPU' : 'Trình duyệt tự chọn';
    $('state').textContent = !hasResult ? '–' : modelIsLive
      ? 'Đang làm nét'
      : runner.controller.phase === 'shadow'
        ? 'Đang thử ngầm trên GPU'
        : runner.controller.hasFailed
          ? 'Bản gốc, GPU chưa kịp'
          : 'Đang đo tốc độ GPU';
    const total = timings.reduce((sum, ms) => sum + ms, 0);
    $('gpu-time').textContent = timings.length ? `${total.toFixed(1)} ms` : gpu.hasTimestamps ? '–' : 'không đo được';
    $('recomputed').textContent = timings.length ? `${Math.round(runner.recomputed * 100)}%` : '–';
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
