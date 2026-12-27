/**
 * Decides whether the model runs, from measurements on the viewer's own GPU. It works like a careful
 * server rollout:
 *
 *   plain  -> one frame is timed in the background. Hopelessly slow GPUs stop here.
 *   shadow -> the model runs on every frame but the result is not shown. A GPU that is only showing
 *             video runs at a low clock speed, so a single frame says little; this warms it up.
 *   live   -> the result is shown. When frames get lost, it goes back to plain and waits.
 *
 * There is no in-between setting on purpose. Shrinking a 360p video to 270p first makes the model
 * fast enough for more machines, but the result was no better than the browser's own scaling.
 */
export class Controller {
  phase: 'plain' | 'shadow' | 'live' = 'plain';
  private nextTrial = 0;
  private wait = FIRST_WAIT_MS;
  private wentLive = 0;
  private seen = 0;
  private recent: boolean[] = [];

  /** Whether the GPU was too slow at the last attempt, as opposed to not having been tried yet. */
  get hasFailed(): boolean {
    return this.phase === 'plain' && this.wait > FIRST_WAIT_MS;
  }

  /** Whether to time the model on the next frame. */
  wantsTrial(now: number): boolean {
    return this.phase === 'plain' && now >= this.nextTrial;
  }

  /** `ms` is null when the measurement failed. That never counts in favour of the model. */
  trialDone(ms: number | null, frameMs: number, now: number): void {
    if (this.phase !== 'plain') return;
    const plausible = ms !== null && ms > 0 && frameMs > 0;
    if (plausible && ms < frameMs * HOPELESS) this.enter('shadow');
    else this.backOff(now);
  }

  /** Report every video frame that arrives: was it dropped because the GPU was still busy? */
  frame(dropped: boolean, now: number): void {
    if (this.phase === 'plain') return;
    this.seen++;
    this.recent.push(dropped);
    if (this.recent.length > WINDOW) this.recent.shift();
    const lost = this.recent.filter(Boolean).length;
    if (this.phase === 'shadow') {
      if (lost > MAX_LOST_WARMING_UP) this.backOff(now);
      else if (this.seen >= WARMUP_FRAMES + WINDOW) {
        if (lost > MAX_LOST) return this.backOff(now);
        this.enter('live');
        this.wentLive = now;
      }
    } else if (lost > MAX_LOST) {
      this.backOff(now);
    } else if (now - this.wentLive > STABLE_MS) {
      this.wait = FIRST_WAIT_MS;
    }
  }

  /** Start over, for example after opening another video. */
  reset(now: number): void {
    this.enter('plain');
    this.nextTrial = now;
    this.wait = FIRST_WAIT_MS;
  }

  private enter(phase: Controller['phase']): void {
    this.phase = phase;
    this.seen = 0;
    this.recent = [];
  }

  private backOff(now: number): void {
    this.enter('plain');
    this.nextTrial = now + this.wait;
    this.wait = Math.min(this.wait * 2, LONGEST_WAIT_MS);
  }
}

/** A single cold frame may take this many frame times and still be worth a closer look. */
export const HOPELESS = 4;
/** Frames in shadow whose losses are mostly forgiven, while the GPU raises its clock speed. */
export const WARMUP_FRAMES = 15;
/** Give up early when even this is exceeded, so that a slow GPU stutters only briefly. */
export const MAX_LOST_WARMING_UP = 8;
/** Frames looked at, and how many of them may be lost. */
export const WINDOW = 30;
export const MAX_LOST = 3;
export const FIRST_WAIT_MS = 2000;
export const LONGEST_WAIT_MS = 300_000;
/** After this long without a rollback, the waiting time starts from the beginning again. */
export const STABLE_MS = 30_000;
