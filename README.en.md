<div align="center">
<img src="public/icon.svg" width="72" alt="">

# webgpu-video

**Upscale and sharpen video while it plays, on the viewer's own GPU.**<br>
The SPANV2 model (2026) in hand-written shaders: 360p to 1440p at 30 fps, 3× faster than ONNX Runtime Web.

[![CI](https://github.com/pnthang04/webgpu-video/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pnthang04/webgpu-video/actions/workflows/ci.yml)
![WebGPU](https://img.shields.io/badge/WebGPU-WGSL-005a9c?logo=webgpu&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-3178c6?logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-646cff?logo=vite&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005ced?logo=onnx&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ed?logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-326ce5?logo=kubernetes&logoColor=white)
[![MIT license](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

[**Live demo**](https://pnthang04.github.io/webgpu-video/) · [Benchmark your machine](https://pnthang04.github.io/webgpu-video/bench.html) · [Tiếng Việt](README.md)

<img src="docs/images/demo.webp" width="760" alt="Left of the line is the original video, right of it the sharpened one, with the GPU time of every step below">
</div>

## Results

### Speed

SPANV2 upscaling 640×360 to 2560×1440. 30 fps leaves 33 ms per frame.

| Runner | RX 5500M (discrete) | Radeon Vega (integrated) | Largest error |
|---|---:|---:|---:|
| ONNX Runtime Web, default | 102.7 ms | 313.2 ms | 0.000007 |
| ONNX Runtime Web, fastest setup | 92.9 ms | 264.9 ms | 0.000007 |
| One pixel at a time | 62.5 ms | 104.9 ms | 0.000007 |
| Two pixels at a time | 34.1 ms | 115.9 ms | 0.000007 |
| + data stored by channel | **28.2 ms** | 115.2 ms | 0.000007 |
| + 16-bit storage (used by the demo) | **29.7 ms** | **92.2 ms** | 0.01 |
| **Demo vs. fastest ONNX Runtime** | **3.1×** | **2.9×** | |

<sub>Median of 40 runs after a 1 second GPU warm-up, Chrome 160, Windows 11. The fastest ONNX Runtime setup fixes the image size and turns on graph capture. Input and output stay on the GPU for every runner. Error is against ONNX Runtime on the CPU with random noise as input, for values from 0 to 1; on real video the 16-bit version has the same PSNR. Raw data: [docs/benchmarks](docs/benchmarks).</sub>

On the RX 5500M the demo held 30 fps for 70 seconds, losing 8 of about 2,100 frames. That is close to the limit, so film at 480p is still too much. The Radeon Vega is not fast enough, so the page shows the original there and the video stays smooth.

### Recomputing only what changed

Lectures and screen recordings mostly stand still. The engine compares every frame with the previous one on the GPU and runs the model only where something changed. The result is **identical to the last bit** to recomputing the whole picture.

| Real playback on an RX 5500M | Picture recomputed | GPU per frame | Frames lost |
|---|---:|---:|---:|
| 480p screen recording, whole picture | 100% | 40 ms | 22-23% |
| 480p screen recording, **only changes** | 16% | **17 ms** | **0.4-2.1%** |
| 360p film, whole picture | 100% | 25 ms | 0-2% |
| 360p film, only changes | 99% | 25 ms | 0-2% |

<sub>Four rounds in two orders, decoding on the CPU. Whichever ran first lost about 2% of its frames while starting. The screen recording is synthetic: code being typed, a webcam in the corner, scrolling every 3 seconds, another page every 8 seconds.</sub>

### Quality

Gain over a plain resize (bicubic) in brightness PSNR, averaged over 5 clips: animation, dark scene, fine detail, face, text. A higher CRF means stronger compression.

| Model | Uncompressed | CRF 18 | CRF 23 | CRF 28 | Worst clip at CRF 23 |
|---|---:|---:|---:|---:|---:|
| ESPCN ×3 (2016) | +0.08 dB | +0.04 dB | −0.04 dB | −0.10 dB | −0.81 dB |
| SPANV2 ×4 (2026) | **+1.97 dB** | +0.77 dB | +0.43 dB | +0.18 dB | −0.07 dB |
| **SPANV2-H ×4** (used by the demo) | +1.37 dB | **+1.04 dB** | **+0.85 dB** | **+0.62 dB** | **+0.41 dB** |

The published model was trained on clean images, so it sharpens compression damage too. SPANV2-H was fine-tuned in this project: 50 minutes on a CPU, with 72 real camera clips compressed with H.264 at several levels. None of the films in the test were used for training.

<img src="docs/images/quality.webp" width="860" alt="Four columns at CRF 23: bicubic, SPANV2, SPANV2-H and the original">

**The trade-off:** SPANV2-H is cleaner but looks slightly softer than SPANV2, and is worse on uncompressed video. The text clip lifts the average: without it, the gain at CRF 23 is +0.67 dB, against +0.18 dB for SPANV2. Every clip, with SSIM: [quality.json](docs/benchmarks/quality.json).

## The most useful finding

**The model became 2.7 times slower as soon as real video played.** On its own it takes 27 ms, but with video it took 72 ms and the demo fell to 12 fps. It took four hypotheses to get there: the driver lowers the memory clock from 988 to 198 MHz because it does not look busy enough, while the GPU core keeps running at full speed. Copying an extra 128 MB inside video memory after every frame sounds wasteful, yet it took the demo **from 12 to 30 fps**.

| Video decoded by | No extra copy | Extra 128 MB copy |
|---|---:|---:|
| GPU | slow 100% of the time | 2% |
| CPU | 26% | 0% |

<sub>Mean of 6 rounds in random order on an RX 5500M. The numbers are the share of time in which the model was slow.</sub>

The full story, with the wrong hypotheses and what did not help (Winograd, 16-bit math, loop unrolling and more), is in the [experiment log](docs/EXPERIMENTS.md) (Vietnamese).

## How it works

```mermaid
flowchart LR
    F["MP4 file"] -->|decoded on the CPU| V["Frame"]
    V --> P["Prepare<br/>input"]
    P --> C["15 convolutions<br/>+ attention"]
    C --> H["Last layer<br/>upscale ×4"]
    H --> S["Screen"]
    T["Controller"] -.->|on, off| C
    C -.->|measured time| T
```

1. **Merged steps.** The convolution, addition and multiplication of each attention block share one shader, which saves trips to memory. The last three layers are merged as well.
2. **Two pixels at a time.** Neighbors share most of their input and all of their weights.
3. **Careful rollout.** Like a new version on a server: time one frame, run hidden for 1.5 seconds, and only show the result if the GPU keeps up. When frames get lost it goes back to the original and waits longer before each new try. A missing measurement never turns the model on.
4. **Compute only what changed.** The picture is split into 8×16 cells. Changed cells grow by 16 pixels, exactly how far the model looks, and all others keep their previous result.
5. **No backlog.** When the GPU falls behind, new frames are dropped instead of queued.

## Run it

You need Node.js 24 and a browser with WebGPU, such as a recent Chrome or Edge.

```sh
npm install
npm run dev -- --port 5199
```

| Command | What it does |
|---|---|
| `npm test` | Compares the reference with ONNX Runtime and tests the controller |
| `npm run build` | Type-checks and bundles into `dist/` |
| `node scripts/bench.mjs --gpu high` | Benchmarks the discrete GPU while `npm run dev` is running |
| `node scripts/bench.mjs --gpu software --url "http://127.0.0.1:5199/tune.html#check"` | Checks every shader, no GPU needed |

> [!TIP]
> On laptops with two GPUs, Chrome usually picks the integrated one. To change it: Windows Settings → System → Display → Graphics → Chrome → High performance.

## Use it on YouTube

![The same 360p YouTube frame: original on the left, sharpened on the right](docs/images/youtube.webp)

A Chrome extension adds a **NÉT** ("sharp") button to the YouTube player. It shares the engine and the controller with the demo page, asks for no permission besides YouTube, and sends no data anywhere.

```sh
npm install
npm run build:extension
```

1. Open `chrome://extensions`, turn on **Developer mode**, choose **Load unpacked** and pick the `dist-extension` folder.
2. Open a YouTube video, set the quality to **360p** and press **NÉT**. Yellow means the GPU is being measured or cannot keep up, green means the video is being sharpened.

On an RX 5500M, YouTube at 360p plays at the full 30 fps and the model takes about 24 ms per frame (tested for about 40 seconds). A [Python course](https://www.youtube.com/watch?v=rfscVS0vtbw) at 480p also plays at 30 fps, because only about 20% of the picture has to be recomputed. When the GPU cannot keep up, the original picture shows again. Lectures and screen recordings can be watched at 480p. Videos taller than 480p are left alone.

## CI/CD

Every push runs four jobs in parallel. The demo is published only when all of them pass.

| Job | Blocks when |
|---|---|
| **Test and build** | Types, the controller or the weight packing are wrong |
| **Shaders** | Any shader differs from ONNX Runtime, or computing part of the picture gives a different result than computing all of it. Runs on a software GPU |
| **Model quality** | A checksum does not match the registry, the live model does not beat bicubic by enough, or another model is better |
| **Kubernetes** | An update drops even one request |

[`registry.json`](public/models/registry.json) names the live model. Rolling out or rolling back is a one-line change to `live`.

The demo is a static site and does not need Kubernetes. [`k8s/`](k8s) is here for practice: health checks, autoscaling, updates without downtime, and a container that runs as a normal user. Try it with [kind](https://kind.sigs.k8s.io):

```sh
docker build -t webgpu-video:local .
kind create cluster && kind load docker-image webgpu-video:local
kubectl apply -k k8s
kubectl port-forward service/webgpu-video 8080:80
```

## Layout

```text
src/engine/     shaders, weight packing, GPU pipeline, CPU reference
src/            demo, controller, player, benchmark page
scripts/        model conversion, scoring, fine-tuning, benchmarks
public/models/  models and their registry
docs/           plan, experiment log, raw data
tests/          tests
extension/      YouTube extension manifest, code in src/extension.ts
k8s/            Kubernetes configuration
```

## Limits

- Measured on one laptop with two AMD GPUs. No numbers yet for NVIDIA, Intel, Apple or phones.
- The memory workaround is only active on AMD RDNA 1, the one family measured. Other GPUs may have the same problem without anyone knowing.
- The demo plays without sound.
- Useful for 480p and below. Video that is already sharp is better left alone.

## License

The code is under the [MIT license](LICENSE). Models, clip and libraries have their own: [THIRD_PARTY.md](THIRD_PARTY.md).
