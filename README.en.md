<div align="center">
<img src="public/icon.svg" width="72" alt="">

# webgpu-video

**Upscale and sharpen video while it plays, on the viewer's own GPU.**<br>
Hand-written shaders, 4 times faster than ONNX Runtime Web on a mid-range laptop GPU.

[![CI](https://github.com/pnthang04/webgpu-video/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pnthang04/webgpu-video/actions/workflows/ci.yml)
![WebGPU](https://img.shields.io/badge/WebGPU-WGSL-005a9c?logo=webgpu&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-3178c6?logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-646cff?logo=vite&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005ced?logo=onnx&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ed?logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-326ce5?logo=kubernetes&logoColor=white)
[![MIT license](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

[**Live demo**](https://pnthang04.github.io/webgpu-video/) · [Benchmark your machine](https://pnthang04.github.io/webgpu-video/bench.html) · [Tiếng Việt](README.md)

<img src="docs/images/demo.webp" width="760" alt="Original video left of the divider, sharpened video right of it, GPU time per step below">
</div>

## Results

Upscaling 640×360 to 1920×1080 with the same model, on Chrome 160 and Windows 11:

| Runner | RX 5500M (discrete) | Radeon Vega (integrated) | Largest error |
|---|---:|---:|---:|
| ONNX Runtime Web, WebGPU | 81.7 ms | 146.7 ms | 0.0000009 |
| **This project, 32-bit** | **20.3 ms** | **119.1 ms** | 0.0000007 |
| This project, 16-bit | 31.1 ms | 128.1 ms | 0.005 |
| **Speedup over ONNX Runtime** | **4.0×** | **1.2×** | |

<sub>Median of 40 runs after a 1 second GPU warm-up. ONNX Runtime uses its default settings, and input and output stay on the GPU for every runner. Error is against ONNX Runtime on the CPU, for brightness from 0 to 1. Raw data: [docs/benchmarks](docs/benchmarks).</sub>

On the RX 5500M the sample clip plays at its full 30 fps with no dropped frames. The integrated GPU is too slow at this size, so pick a smaller working size there.

## How it works

```mermaid
flowchart LR
    V["Video frame"] -->|no CPU copy| P["Shrink<br/>extract brightness"]
    P --> C["4 convolutions<br/>hand-written shaders"]
    C --> D["Shuffle pixels ×3<br/>add color back"]
    D --> S["Screen"]
```

1. **Frames stay on the GPU.** Video goes from the decoder to the shaders to the screen.
2. **Four channels at a time.** Weights are rearranged into 4×4 matrices in the order the shader reads them. On a 96×54 image this is about 16 times faster than a direct loop.
3. **The fastest version wins.** The page tries the 16-bit and 32-bit shaders and uses the quicker one. 16-bit moves less data, yet was slower on both GPUs measured, so guessing does not work.
4. **No frame backlog.** When the GPU falls behind, new frames are dropped rather than queued.

## Run it

You need Node.js 24 and a browser with WebGPU, such as a recent Chrome or Edge.

```sh
npm install
npm run dev -- --port 5199
```

| Command | Purpose |
|---|---|
| `npm test` | Compare the reference with ONNX Runtime and check the weight layout |
| `npm run build` | Type-check and bundle into `dist/` |
| `node scripts/bench.mjs --gpu high` | Benchmark the discrete GPU while `npm run dev` is running |

> [!TIP]
> On laptops with two GPUs, Chrome usually uses the integrated one. To use the discrete one: Windows Settings → System → Display → Graphics → Chrome → High performance.

## CI/CD

Every push runs three jobs in parallel. The demo is published only when all three pass.

| Job | Fails when |
|---|---|
| **Test and build** | A computed result or a type is wrong |
| **Model quality** | Weights differ from the original file, or the model beats bicubic by less than 0.2 dB |
| **Kubernetes** | A version update drops even one request |

The demo is a static site and does not need Kubernetes. [`k8s/`](k8s) is here as practice: health checks, autoscaling, updates without downtime, and a container without root. Run it locally with [kind](https://kind.sigs.k8s.io):

```sh
docker build -t webgpu-video:local .
kind create cluster && kind load docker-image webgpu-video:local
kubectl apply -k k8s
kubectl port-forward service/webgpu-video 8080:80
```

## Limitations

- **The visual gain is small.** The current model beats bicubic by only 0.24 dB PSNR on 20 frames of the sample clip. It is tiny and easy to verify, which suits building the engine first.
- Measured on one laptop with two AMD GPUs. There are no numbers yet for NVIDIA, Intel, Apple or phones.
- CI has no GPU, so the shaders are checked by the benchmark page, not automatically.

## Next

- [ ] Run a model with a clearer visual gain and still hold 30 fps
- [ ] Skip image areas that did not change between frames
- [ ] Try convolutions with fewer multiplications (Winograd)
- [ ] Check the shaders automatically in CI

## License

The code is under [MIT](LICENSE). The model, sample clip and libraries have their own licenses: [THIRD_PARTY.md](THIRD_PARTY.md).
