<div align="center">
<img src="public/icon.svg" width="72" alt="">

# webgpu-video

**Phóng to và làm nét video ngay khi đang phát, bằng GPU của người xem.**<br>
Shader tự viết, nhanh gấp 4 lần ONNX Runtime Web trên một GPU laptop tầm trung.

[![CI](https://github.com/pnthang04/webgpu-video/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pnthang04/webgpu-video/actions/workflows/ci.yml)
![WebGPU](https://img.shields.io/badge/WebGPU-WGSL-005a9c?logo=webgpu&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-3178c6?logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-646cff?logo=vite&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005ced?logo=onnx&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ed?logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-326ce5?logo=kubernetes&logoColor=white)
[![Giấy phép MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

[**Xem demo**](https://pnthang04.github.io/webgpu-video/) · [Đo trên máy bạn](https://pnthang04.github.io/webgpu-video/bench.html) · [English](README.en.md)

<img src="docs/images/demo.webp" width="760" alt="Bên trái đường kẻ là video gốc, bên phải là video đã làm nét, bên dưới là thời gian từng bước trên GPU">
</div>

## Kết quả

Phóng 640×360 lên 1920×1080, cùng một model, đo trên Chrome 160, Windows 11:

| Cách chạy | RX 5500M (card rời) | Radeon Vega (tích hợp) | Sai số lớn nhất |
|---|---:|---:|---:|
| ONNX Runtime Web, WebGPU | 81,7 ms | 146,7 ms | 0,0000009 |
| **Dự án này, 32-bit** | **20,3 ms** | **119,1 ms** | 0,0000007 |
| Dự án này, 16-bit | 31,1 ms | 128,1 ms | 0,005 |
| **Nhanh hơn ONNX Runtime** | **4,0 lần** | **1,2 lần** | |

<sub>Trung vị của 40 lần, sau 1 giây làm nóng GPU. ONNX Runtime dùng cấu hình mặc định, dữ liệu vào và ra đều nằm sẵn trên GPU. Sai số so với ONNX Runtime trên CPU, độ sáng từ 0 đến 1. Số liệu gốc: [docs/benchmarks](docs/benchmarks).</sub>

Trên RX 5500M, clip mẫu chạy đủ 30 fps và không rớt khung nào. GPU tích hợp chưa đủ nhanh ở cỡ này, nên hãy chọn kích thước xử lý nhỏ hơn.

## Cách hoạt động

```mermaid
flowchart LR
    V["Khung hình video"] -->|không chép qua CPU| P["Thu nhỏ<br/>tách độ sáng"]
    P --> C["4 lớp tích chập<br/>shader tự viết"]
    C --> D["Ghép điểm ảnh ×3<br/>trộn lại màu"]
    D --> S["Màn hình"]
```

1. **Khung hình ở nguyên trên GPU.** Video đi thẳng từ bộ giải mã vào shader rồi ra màn hình.
2. **Tính 4 kênh một lần.** Trọng số được xếp lại thành ma trận 4×4 theo đúng thứ tự shader đọc. Ở ảnh 96×54, cách này nhanh gấp khoảng 16 lần vòng lặp viết thẳng.
3. **Tự chọn bản nhanh nhất.** Trang web chạy thử bản 16-bit và 32-bit rồi dùng bản thắng. Bản 16-bit đọc ít dữ liệu hơn nhưng lại chậm hơn trên cả hai GPU đã đo, nên không thể đoán trước.
4. **Không để dồn khung.** Khi GPU không kịp, khung mới bị bỏ thay vì xếp hàng làm trễ hình.

## Chạy thử

Cần Node.js 24 và trình duyệt có WebGPU, như Chrome hoặc Edge bản mới.

```sh
npm install
npm run dev -- --port 5199
```

| Lệnh | Việc |
|---|---|
| `npm test` | So bản tham chiếu với ONNX Runtime, kiểm tra cách xếp trọng số |
| `npm run build` | Kiểm tra kiểu và đóng gói vào `dist/` |
| `node scripts/bench.mjs --gpu high` | Đo tốc độ trên card rời, cần `npm run dev` đang chạy |

> [!TIP]
> Trên laptop hai GPU, Chrome thường dùng GPU tích hợp. Muốn dùng card rời: Windows Settings → System → Display → Graphics → Chrome → High performance.

## CI/CD

Mỗi lần push, GitHub Actions chạy ba việc song song. Cả ba qua thì demo mới được đăng.

| Bước | Chặn khi |
|---|---|
| **Test và build** | Sai kết quả tính toán hoặc lỗi kiểu |
| **Chất lượng model** | Trọng số không khớp file gốc, hoặc model không hơn bicubic ít nhất 0,2 dB |
| **Kubernetes** | Cập nhật phiên bản làm rớt dù chỉ một request |

Demo là web tĩnh nên không cần Kubernetes. Phần [`k8s/`](k8s) có ở đây để thực hành: health check, tự co giãn, cập nhật không gián đoạn, container chạy bằng user thường. Chạy trên máy bạn với [kind](https://kind.sigs.k8s.io):

```sh
docker build -t webgpu-video:local .
kind create cluster && kind load docker-image webgpu-video:local
kubectl apply -k k8s
kubectl port-forward service/webgpu-video 8080:80
```

## Cấu trúc

```text
src/engine/   shader, xếp trọng số, pipeline GPU, bản tham chiếu CPU
src/          trang demo và trang đo tốc độ
scripts/      chuyển model, chấm chất lượng, đo tự động
tests/        kiểm thử
k8s/          cấu hình Kubernetes
```

## Hạn chế

- **Độ nét tăng ít.** Model hiện tại chỉ hơn bicubic 0,24 dB PSNR trên 20 khung của clip mẫu. Nó nhỏ và dễ kiểm chứng, hợp để làm engine trước.
- Mới đo trên một laptop với hai GPU AMD. Chưa có số cho NVIDIA, Intel, Apple và điện thoại.
- CI không có GPU, nên shader được kiểm tra bằng trang đo tốc độ, chưa tự động.

## Bước tiếp theo

- [ ] Chạy model làm nét rõ hơn mà vẫn giữ 30 fps
- [ ] Bỏ qua vùng ảnh không đổi giữa hai khung
- [ ] Thử cách tính tích chập tốn ít phép nhân hơn (Winograd)
- [ ] Kiểm tra shader tự động trong CI

## Giấy phép

Mã nguồn theo [MIT](LICENSE). Model, clip mẫu và thư viện có giấy phép riêng: [THIRD_PARTY.md](THIRD_PARTY.md).
