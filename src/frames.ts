export interface FrameEvent {
  source: HTMLVideoElement | VideoFrame;
  width: number;
  height: number;
  /** Time between two frames of the video, NaN while unknown. */
  frameMs: number;
  /** Frames that could not be shown because the page was too busy. */
  skipped: number;
}

export type OnFrame = (event: FrameEvent) => void;

/** Report every frame a <video> element shows. Returns a function that stops it. */
export function watchFrames(video: HTMLVideoElement, onFrame: OnFrame): () => void {
  let frameMs = NaN;
  let lastTime = NaN;
  let lastCount = NaN;
  const next = (_: number, { mediaTime, presentedFrames, width, height }: VideoFrameCallbackMetadata) => {
    const step = (mediaTime - lastTime) * 1000;
    // The shortest recent step is the real frame time; skipped frames only make steps longer.
    if (step > 1 && step < 200) frameMs = Number.isNaN(frameMs) ? step : Math.min(frameMs * 1.01, step);
    const skipped = Math.max(0, presentedFrames - lastCount - 1) || 0;
    lastTime = mediaTime;
    lastCount = presentedFrames;
    callback = video.requestVideoFrameCallback(next);
    onFrame({ source: video, width, height, frameMs, skipped });
  };
  let callback = video.requestVideoFrameCallback(next);
  return () => video.cancelVideoFrameCallback(callback);
}
