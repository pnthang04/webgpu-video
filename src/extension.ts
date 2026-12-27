/**
 * Content script for YouTube: a button in the player that sharpens low-resolution videos. The result
 * is drawn on a canvas that covers the video. Whenever the model is not running, the canvas is hidden
 * and YouTube's own picture shows, so the worst case is the original video.
 */
import { loadModel, loadRegistry } from './engine/model';
import { openGpu, Upscaler } from './engine/upscaler';
import { DEFAULT } from './labels';
import { type FrameEvent, watchFrames } from './frames';
import { Runner } from './runner';

declare const chrome: { runtime: { getURL(path: string): string } };

/** Taller videos are sharp enough already, and too much work for the GPUs this is meant for. */
const MAX_HEIGHT = 480;

interface Session {
  status(): string;
  readonly isLive: boolean;
  stop(): void;
}

async function start(video: HTMLVideoElement, onLost: (reason: string) => void): Promise<Session> {
  const models = chrome.runtime.getURL('models');
  const [gpu, model] = await Promise.all([
    openGpu(),
    loadRegistry(models).then(({ live }) => loadModel(`${models}/${live}`)),
  ]);
  const upscaler = await Upscaler.create(gpu, model, DEFAULT);

  const canvas = document.createElement('canvas');
  canvas.className = 'webgpu-video-upscaler';
  // Clicks go through to the video, so pausing and full screen keep working.
  canvas.style.cssText = 'position:absolute;pointer-events:none;visibility:hidden';
  const context = canvas.getContext('webgpu')!;
  context.configure({ device: gpu.device, format: navigator.gpu.getPreferredCanvasFormat(), alphaMode: 'opaque' });
  video.after(canvas);

  const cover = () => {
    const { offsetLeft, offsetTop, offsetWidth, offsetHeight } = video;
    Object.assign(canvas.style, {
      left: `${offsetLeft}px`,
      top: `${offsetTop}px`,
      width: `${offsetWidth}px`,
      height: `${offsetHeight}px`,
    });
  };
  const resized = new ResizeObserver(cover);
  resized.observe(video);
  // YouTube also moves the video without resizing it.
  const moved = new MutationObserver(cover);
  moved.observe(video, { attributeFilter: ['style'] });
  cover();

  let size = '';
  let tooTall = false;
  const runner = new Runner(gpu, upscaler, {
    fit: (width, height) => [width, height],
    skipPlain: true,
    show: (isLive) => {
      if (isLive) upscaler.draw(context.getCurrentTexture(), 0);
      canvas.style.visibility = isLive ? 'visible' : 'hidden';
    },
  });
  const hide = () => {
    canvas.style.visibility = 'hidden';
    runner.isLive = false;
  };
  const onFrame = (event: FrameEvent) => {
    const { width, height } = event;
    if (size !== `${width}x${height}`) {
      // Another video, an ad, or YouTube switched to another quality.
      size = `${width}x${height}`;
      tooTall = height > MAX_HEIGHT;
      hide();
      runner.restart();
      if (!tooTall) {
        canvas.width = width * model.scale;
        canvas.height = height * model.scale;
      }
      event = { ...event, skipped: 0 };
    }
    if (!tooTall) runner.process(event);
  };
  const stopWatching = watchFrames(video, onFrame);
  video.addEventListener('emptied', hide);

  let stopped = false;
  void gpu.device.lost.then(({ message }) => {
    if (!stopped) onLost(message);
  });
  return {
    get isLive() {
      return runner.isLive;
    },
    status() {
      if (!size) return 'Chờ video phát';
      if (tooTall) return `Video ${size.split('x')[1]}p đã đủ nét. Chọn chất lượng 360p để dùng`;
      if (video.paused) return runner.isLive ? `Đã làm nét khung hình ${size}` : 'Đang tạm dừng';
      if (runner.isLive) {
        const ms = runner.timings.reduce((sum, value) => sum + value, 0);
        return `Đang làm nét ${size}, ${runner.fps} fps${ms ? `, GPU ${ms.toFixed(0)} ms, tính lại ${Math.round(runner.recomputed * 100)}% hình` : ''}`;
      }
      return runner.controller.hasFailed ? 'Đang phát bản gốc vì GPU chưa kịp. Sẽ tự thử lại' : 'Đang đo tốc độ GPU…';
    },
    stop() {
      stopped = true;
      stopWatching();
      resized.disconnect();
      moved.disconnect();
      video.removeEventListener('emptied', hide);
      canvas.remove();
      upscaler.destroy();
      gpu.device.destroy();
    },
  };
}

function createButton(): HTMLButtonElement {
  const button = document.createElement('button');
  button.className = 'ytp-button webgpu-video-button';
  button.textContent = 'NÉT';
  button.style.cssText = 'font:700 13px/1 Roboto,Arial,sans-serif;text-align:center;vertical-align:top';
  let session: Session | undefined;
  let busy = false;
  let error = '';
  const refresh = () => {
    const text = error || (busy ? 'Đang chuẩn bị GPU…' : (session?.status() ?? 'Làm nét video bằng GPU'));
    button.title = text;
    button.setAttribute('aria-label', text);
    button.setAttribute('aria-pressed', String(Boolean(session)));
    // Green while sharpening, yellow while on but not running, white when off.
    button.style.color = error ? '#ff8a80' : session?.isLive ? '#69f0ae' : session || busy ? '#ffd740' : '#fff';
  };
  const stop = (reason = '') => {
    session?.stop();
    session = undefined;
    error = reason;
    refresh();
  };
  button.addEventListener('click', async () => {
    if (busy) return;
    if (session) return stop();
    const video = button.closest('.html5-video-player')?.querySelector('video');
    if (!video) return;
    busy = true;
    error = '';
    refresh();
    try {
      session = await start(video, (reason) => stop(`GPU đã ngắt kết nối. ${reason}`));
    } catch (failure) {
      error = (failure as Error).message;
    }
    busy = false;
    refresh();
  });
  setInterval(refresh, 500);
  refresh();
  return button;
}

/** YouTube builds the player late and keeps it when moving between videos, so one button is enough. */
const button = createButton();
setInterval(() => {
  const controls = document.querySelector('#movie_player .ytp-right-controls');
  if (controls && !controls.contains(button)) controls.prepend(button);
}, 1000);
