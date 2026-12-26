import { createFile, DataStream, Endianness, MP4BoxBuffer, type Sample } from 'mp4box';

/** A looping, silent video that hands out every frame when it is due. */
export interface Player {
  /** Whether the CPU decodes the video. See `openPlayer`. */
  readonly decodesOnCpu: boolean;
  readonly paused: boolean;
  play(): Promise<void>;
  pause(): void;
  close(): void;
}

export interface FrameEvent {
  source: HTMLVideoElement | VideoFrame;
  width: number;
  height: number;
  /** Time between two frames of the video, NaN while unknown. */
  frameMs: number;
  /** Frames that could not be shown because the page was too busy. */
  skipped: number;
}

type OnFrame = (event: FrameEvent) => void;

/** Above this, decoding on the CPU takes too much of it. */
const MAX_CPU_HEIGHT = 720;
const CHUNK_BYTES = 1 << 20;
/** Decoded frames are large, so only a few are kept ahead of time. */
const FRAMES_AHEAD = 6;
const SAMPLES_AHEAD = 60;
/** After a longer interruption, such as a hidden tab, playback continues where it stopped. */
const LONGEST_LAG_MS = 500;

/**
 * Prefer decoding on the CPU. On an RX 5500M, the GPU's video decoder makes the model more likely to
 * drop to less than half its speed. The workaround in upscaler.ts helps with both decoders, and this
 * is the better starting point: see docs/EXPERIMENTS.md. Only MP4 files with H.264 can be read this way; everything else uses a <video> element.
 */
export async function openPlayer(file: Blob, element: HTMLVideoElement, onFrame: OnFrame): Promise<Player> {
  return (await CpuPlayer.open(file, onFrame).catch(() => null)) ?? new ElementPlayer(file, element, onFrame);
}

interface Track {
  id: number;
  timescale: number;
  frameMs: number;
  durationUs: number;
  config: VideoDecoderConfig;
}

class CpuPlayer implements Player {
  readonly decodesOnCpu = true;
  paused = true;
  private closed = false;
  private readonly decoder: VideoDecoder;
  private samples: EncodedVideoChunk[] = [];
  private frames: VideoFrame[] = [];
  /** `performance.now()` at which the frame with timestamp 0 is due. */
  private origin = NaN;
  private pausedAt = 0;
  private wake = () => {};

  static async open(file: Blob, onFrame: OnFrame): Promise<CpuPlayer | null> {
    if (!('VideoDecoder' in globalThis)) return null;
    const track = await readTrack(file);
    if (!track || (track.config.codedHeight ?? Infinity) > MAX_CPU_HEIGHT) return null;
    if (!(await VideoDecoder.isConfigSupported(track.config)).supported) return null;
    return new CpuPlayer(file, track, onFrame);
  }

  private constructor(
    private readonly file: Blob,
    private readonly track: Track,
    private readonly onFrame: OnFrame,
  ) {
    this.decoder = new VideoDecoder({
      output: (frame) => (this.closed ? frame.close() : this.frames.push(frame)),
      error: (error) => {
        console.error(error);
        this.close();
      },
    });
    this.decoder.configure(track.config);
    void this.read();
  }

  async play(): Promise<void> {
    if (!this.paused || this.closed) return;
    this.paused = false;
    if (!Number.isNaN(this.origin)) this.origin += performance.now() - this.pausedAt;
    requestAnimationFrame(this.tick);
  }

  pause(): void {
    this.paused = true;
    this.pausedAt = performance.now();
  }

  close(): void {
    this.closed = this.paused = true;
    for (const frame of this.frames) frame.close();
    this.frames = [];
    if (this.decoder.state !== 'closed') this.decoder.close();
    this.wake();
  }

  /** Read the file over and over, a piece at a time, waiting while enough samples are queued. */
  private async read(): Promise<void> {
    for (let loop = 0; !this.closed; loop++) {
      const found = await demux(this.file, this.track, async (sample) => {
        const { timescale, durationUs } = this.track;
        this.samples.push(
          new EncodedVideoChunk({
            type: sample.is_sync ? 'key' : 'delta',
            timestamp: (sample.cts / timescale) * 1e6 + loop * durationUs,
            duration: (sample.duration / timescale) * 1e6,
            data: sample.data!,
          }),
        );
        while (this.samples.length >= SAMPLES_AHEAD && !this.closed) await new Promise<void>((r) => (this.wake = r));
        return !this.closed;
      });
      if (!found) return;
    }
  }

  private readonly tick = () => {
    if (this.paused) return;
    requestAnimationFrame(this.tick);
    while (this.samples.length && this.frames.length + this.decoder.decodeQueueSize < FRAMES_AHEAD) {
      this.decoder.decode(this.samples.shift()!);
    }
    if (this.samples.length < SAMPLES_AHEAD) this.wake();
    if (!this.frames.length) return;

    const now = performance.now();
    const first = this.frames[0].timestamp / 1000;
    if (Number.isNaN(this.origin) || now - this.origin - first > LONGEST_LAG_MS) this.origin = now - first;
    const due = this.frames.filter((frame) => frame.timestamp / 1000 <= now - this.origin).length;
    if (!due) return;
    const passed = this.frames.splice(0, due);
    const source = passed.pop()!;
    for (const frame of passed) frame.close();
    const { displayWidth: width, displayHeight: height } = source;
    this.onFrame({ source, width, height, frameMs: this.track.frameMs, skipped: passed.length });
    source.close();
  };
}

/** Find the video track without reading more of the file than necessary. */
async function readTrack(file: Blob): Promise<Track | null> {
  const mp4 = createFile();
  let track: Track | null = null;
  mp4.onReady = (info) => {
    const video = info.videoTracks[0];
    if (!video?.codec.startsWith('avc1')) return;
    // Phones store upright videos sideways plus a rotation, which a VideoDecoder does not apply.
    const [a, b, , c, d] = video.matrix;
    if (a !== 65536 || b !== 0 || c !== 0 || d !== 65536) return;
    const entry = mp4.getTrackById(video.id).mdia.minf.stbl.stsd.entries[0] as unknown as {
      avcC?: { write(stream: DataStream): void };
    };
    if (!entry.avcC) return;
    const stream = new DataStream(undefined, 0, Endianness.BIG_ENDIAN);
    entry.avcC.write(stream);
    const durationUs = (video.samples_duration / video.timescale) * 1e6;
    track = {
      id: video.id,
      timescale: video.timescale,
      durationUs,
      frameMs: durationUs / 1000 / video.nb_samples,
      config: {
        codec: video.codec,
        codedWidth: video.video!.width,
        codedHeight: video.video!.height,
        description: new Uint8Array(stream.buffer, 8), // Without the box header.
        hardwareAcceleration: 'prefer-software',
      },
    };
  };
  let ready = false;
  const onReady = mp4.onReady;
  mp4.onReady = (info) => {
    ready = true;
    onReady(info);
  };
  await feed(file, mp4, () => !ready);
  return track;
}

/** Hand every sample to `use`, until the end of the file or until `use` returns false. */
async function demux(file: Blob, track: Track, use: (sample: Sample) => Promise<boolean>): Promise<boolean> {
  const mp4 = createFile();
  const ready: Sample[] = [];
  let found = false;
  mp4.onReady = () => {
    mp4.setExtractionOptions(track.id, null, { nbSamples: 1 });
    mp4.start();
  };
  mp4.onSamples = (_id, _user, samples) => void ready.push(...samples);
  const drain = async () => {
    for (let sample = ready.shift(); sample; sample = ready.shift()) {
      found = true;
      if (!(await use(sample))) return false;
      mp4.releaseUsedSamples(track.id, sample.number);
    }
    return true;
  };
  await feed(file, mp4, drain);
  mp4.flush();
  await drain();
  return found;
}

async function feed(
  file: Blob,
  mp4: ReturnType<typeof createFile>,
  goOn: () => boolean | Promise<boolean>,
): Promise<void> {
  let offset = 0;
  while (offset < file.size && (await goOn())) {
    const bytes = await file.slice(offset, offset + CHUNK_BYTES).arrayBuffer();
    // The demuxer says where to continue, which skips the video data when the index is at the end.
    const next = mp4.appendBuffer(MP4BoxBuffer.fromArrayBuffer(bytes, offset));
    offset = next !== undefined && next > offset ? next : offset + bytes.byteLength;
  }
  await goOn();
}

class ElementPlayer implements Player {
  readonly decodesOnCpu = false;
  private readonly url: string;
  private frameMs = NaN;
  private lastTime = NaN;
  private lastCount = NaN;
  private callback = 0;

  constructor(
    file: Blob,
    private readonly video: HTMLVideoElement,
    private readonly onFrame: OnFrame,
  ) {
    this.url = URL.createObjectURL(file);
    video.src = this.url;
    this.callback = video.requestVideoFrameCallback(this.next);
  }

  get paused(): boolean {
    return this.video.paused;
  }

  play = () => this.video.play();
  pause = () => this.video.pause();

  close(): void {
    this.video.cancelVideoFrameCallback(this.callback);
    this.video.pause();
    this.video.removeAttribute('src');
    URL.revokeObjectURL(this.url);
  }

  private readonly next = (_: number, { mediaTime, presentedFrames, width, height }: VideoFrameCallbackMetadata) => {
    const step = (mediaTime - this.lastTime) * 1000;
    // The shortest recent step is the real frame time; skipped frames only make steps longer.
    if (step > 1 && step < 200) this.frameMs = Number.isNaN(this.frameMs) ? step : Math.min(this.frameMs * 1.01, step);
    const skipped = Math.max(0, presentedFrames - this.lastCount - 1) || 0;
    this.lastTime = mediaTime;
    this.lastCount = presentedFrames;
    this.onFrame({ source: this.video, width, height, frameMs: this.frameMs, skipped });
    this.callback = this.video.requestVideoFrameCallback(this.next);
  };
}
