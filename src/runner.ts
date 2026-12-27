import { Controller } from './controller';
import type { Gpu, Upscaler } from './engine/upscaler';
import type { FrameEvent } from './frames';

/** Frames the GPU may have queued. More would add delay instead of speed. */
const MAX_IN_FLIGHT = 2;

interface Options {
  /** Size to work at for a frame of the given size. */
  fit: (width: number, height: number) => [number, number];
  /** A frame is ready to be drawn. `isLive` tells whether it went through the model. */
  show: (isLive: boolean) => void;
  /** Do nothing for frames that are shown without the model, when the page shows the video itself. */
  skipPlain?: boolean;
}

/** Feeds video frames to the model as far as the GPU keeps up. Shared by the demo and the extension. */
export class Runner {
  readonly controller = new Controller();
  /** Always run the model, whatever the controller thinks. */
  force = false;
  isLive = false;
  dropped = 0;
  /** Milliseconds of each GPU pass, averaged over recent frames so the numbers stay readable. */
  timings: number[] = [];
  /** Share of the picture that had changed and was recomputed, averaged like the timings. */
  recomputed = 1;
  private finished: number[] = [];
  private inFlight = 0;
  private trialRunning = false;

  constructor(
    private readonly gpu: Gpu,
    private readonly upscaler: Upscaler,
    private readonly options: Options,
  ) {}

  /** Forget all measurements, for example after opening another video. */
  restart(): void {
    this.controller.reset(performance.now());
    this.timings = [];
    this.finished = [];
    this.dropped = 0;
  }

  /** Frames finished in the last second. */
  get fps(): number {
    const now = performance.now();
    this.finished = this.finished.filter((time) => now - time < 1000);
    return this.finished.length;
  }

  readonly process = (event: FrameEvent): void => {
    const { controller, upscaler, gpu, options } = this;
    const now = performance.now();
    for (let i = 0; i < event.skipped; i++) controller.frame(true, now);
    const isLate = this.inFlight >= MAX_IN_FLIGHT;
    controller.frame(isLate, now);
    this.dropped += event.skipped + (isLate ? 1 : 0);
    if (isLate) return;
    this.isLive = this.force || controller.phase === 'live';
    const runModel = this.isLive || controller.phase === 'shadow';
    // Without knowing how long a frame lasts, a measurement could not be judged.
    const startTrial = !runModel && !this.trialRunning && event.frameMs > 0 && controller.wantsTrial(now);
    if (options.skipPlain && !runModel && !startTrial) return options.show(false);

    upscaler.resize(...options.fit(event.width, event.height));
    upscaler.process(event.source, { runModel, measure: true });
    options.show(this.isLive);
    this.inFlight++;
    void gpu.device.queue.onSubmittedWorkDone().then(() => {
      this.inFlight--;
      this.finished.push(performance.now());
    });
    if (runModel) {
      void upscaler.readTimings().then((latest) => {
        if (!latest) return;
        this.timings = latest.map((ms, i) => (this.timings[i] ?? ms) * 0.9 + ms * 0.1);
        this.recomputed = this.recomputed * 0.9 + upscaler.recomputed * 0.1;
      });
    } else if (startTrial) {
      void this.runTrial(event.frameMs);
    }
  };

  /** Time the model on this frame without showing the result. */
  private async runTrial(frameMs: number): Promise<void> {
    const { queue } = this.gpu.device;
    this.trialRunning = true;
    // Let earlier frames finish first, so that only the model is measured.
    await queue.onSubmittedWorkDone();
    const begin = performance.now();
    this.upscaler.repeatModel();
    const ok = await queue.onSubmittedWorkDone().then(
      () => true,
      () => false,
    );
    const now = performance.now();
    this.trialRunning = false;
    if (!this.force) this.controller.trialDone(ok ? now - begin : null, frameMs, now);
  }
}
