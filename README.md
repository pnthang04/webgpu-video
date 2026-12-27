<div align="center">
<img src="public/icon.svg" width="72" alt="">

# webgpu-video

**Phóng to và làm nét video ngay khi đang phát, bằng GPU của người xem.**<br>
Model SPANV2 (2026) chạy bằng shader tự viết, 360p lên 1440p ở 30 fps, nhanh gấp 3 lần ONNX Runtime Web.

[![CI](https://github.com/pnthang04/webgpu-video/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pnthang04/webgpu-video/actions/workflows/ci.yml)
![WebGPU](https://img.shields.io/badge/WebGPU-WGSL-005a9c?logo=webgpu&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-3178c6?logo=typescript&logoColor=white)
![Vite](https://img.shields.io/badge/Vite-646cff?logo=vite&logoColor=white)
![ONNX](https://img.shields.io/badge/ONNX-005ced?logo=onnx&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ed?logo=docker&logoColor=white)
![Kubernetes](https://img.shields.io/badge/Kubernetes-326ce5?logo=kubernetes&logoColor=white)
[![Giấy phép MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

[**Xem demo**](https://pnthang04.github.io/webgpu-video/) · [Đo trên máy bạn](https://pnthang04.github.io/webgpu-video/bench.html) · [Nhật ký thí nghiệm](docs/EXPERIMENTS.md) · [English](README.en.md)

<img src="docs/images/demo.webp" width="760" alt="Bên trái đường kẻ là video gốc, bên phải là video đã làm nét, bên dưới là thời gian từng bước trên GPU">
</div>

## Kết quả

### Tốc độ

SPANV2 phóng 640×360 lên 2560×1440. Muốn đạt 30 fps thì mỗi khung phải dưới 33 ms.

| Cách chạy | RX 5500M (card rời) | Radeon Vega (tích hợp) | Sai số lớn nhất |
|---|---:|---:|---:|
| ONNX Runtime Web, mặc định | 102,7 ms | 313,2 ms | 0,000007 |
| ONNX Runtime Web, cấu hình nhanh nhất | 92,9 ms | 264,9 ms | 0,000007 |
| Tính từng điểm ảnh | 62,5 ms | 104,9 ms | 0,000007 |
| Tính hai điểm ảnh mỗi lượt | 34,1 ms | 115,9 ms | 0,000007 |
| + xếp dữ liệu theo kênh | **28,2 ms** | 115,2 ms | 0,000007 |
| + lưu 16-bit (demo dùng bản này) | **29,7 ms** | **92,2 ms** | 0,01 |
| **Demo so với ONNX Runtime nhanh nhất** | **3,1 lần** | **2,9 lần** | |

<sub>Trung vị của 40 lần, sau 1 giây làm nóng GPU, Chrome 160, Windows 11. Cấu hình nhanh nhất của ONNX Runtime là cố định kích thước ảnh và bật graph capture. Dữ liệu vào và ra đều nằm sẵn trên GPU. Sai số so với ONNX Runtime trên CPU với ảnh nhiễu ngẫu nhiên, giá trị từ 0 đến 1; trên video thật, bản 16-bit cho cùng PSNR. Số liệu gốc: [docs/benchmarks](docs/benchmarks).</sub>

Trên RX 5500M, demo giữ 30 fps trong 70 giây liên tục, mất 8 khung trong khoảng 2.100. Mức này sát giới hạn, nên phim 480p thì chưa kịp. Radeon Vega chưa đủ nhanh, nên trang tự phát bản gốc và video vẫn mượt.

### Chỉ tính lại vùng thay đổi

Bài giảng và video quay màn hình phần lớn đứng yên. Engine so từng khung với khung trước ngay trên GPU và chỉ chạy model ở chỗ có thay đổi. Kết quả **giống hệt từng bit** so với tính cả hình.

| Video phát thật trên RX 5500M | Phần hình tính lại | GPU mỗi khung | Khung bị mất |
|---|---:|---:|---:|
| Quay màn hình 480p, tính cả hình | 100% | 40 ms | 22-23% |
| Quay màn hình 480p, **chỉ vùng thay đổi** | 16% | **17 ms** | **0,4-2,1%** |
| Phim 360p, tính cả hình | 100% | 25 ms | 0-2% |
| Phim 360p, chỉ vùng thay đổi | 99% | 25 ms | 0-2% |

<sub>Bốn vòng, hai thứ tự, giải mã bằng CPU. Vòng nào chạy trước cũng mất khoảng 2% khung lúc khởi động. Video màn hình là clip dựng: code đang gõ, webcam ở góc, cuộn trang mỗi 3 giây, đổi trang mỗi 8 giây.</sub>

### Chất lượng

Mức hơn cách phóng to thường (bicubic), PSNR kênh sáng, trung bình 5 clip: hoạt hình, cảnh tối, nhiều chi tiết, mặt người, chữ. CRF càng cao thì video nén càng mạnh.

| Model | Không nén | CRF 18 | CRF 23 | CRF 28 | Clip kém nhất ở CRF 23 |
|---|---:|---:|---:|---:|---:|
| ESPCN ×3 (2016) | +0,08 dB | +0,04 dB | −0,04 dB | −0,10 dB | −0,81 dB |
| SPANV2 ×4 (2026) | **+1,97 dB** | +0,77 dB | +0,43 dB | +0,18 dB | −0,07 dB |
| **SPANV2-H ×4** (demo dùng bản này) | +1,37 dB | **+1,04 dB** | **+0,85 dB** | **+0,62 dB** | **+0,41 dB** |

Model gốc được huấn luyện trên ảnh sạch, nên nó làm nét luôn cả vết vỡ do nén. SPANV2-H là bản tinh chỉnh trong dự án này: 50 phút trên CPU, với 72 đoạn video quay thật được nén H.264 ở nhiều mức. Không phim nào trong 5 clip thử được dùng để train.

<img src="docs/images/quality.webp" width="860" alt="So sánh bốn cột ở CRF 23: bicubic, SPANV2, SPANV2-H và ảnh gốc">

**Đánh đổi:** SPANV2-H sạch hơn nhưng nhìn mềm hơn SPANV2 một chút, và kém hơn trên video không nén. Clip chữ kéo trung bình lên cao: bỏ nó ra, mức hơn ở CRF 23 là +0,67 dB, so với +0,18 dB của SPANV2. Chi tiết từng clip, kèm SSIM: [quality.json](docs/benchmarks/quality.json).

## Điều đáng kể nhất

**Model chậm 2,7 lần ngay khi có video thật.** Đo riêng mất 27 ms, phát video thì mất 72 ms và demo chỉ còn 12 fps. Mất bốn giả thuyết mới ra: driver hạ xung bộ nhớ từ 988 xuống 198 MHz vì thấy nó không đủ bận, trong khi nhân GPU vẫn chạy hết tốc độ. Chép thêm 128 MB trong VRAM sau mỗi khung, nghe như phí công, lại đưa demo **từ 12 lên 30 fps**.

| Giải mã video bằng | Không chép thêm | Chép thêm 128 MB |
|---|---:|---:|
| GPU | chậm 100% thời gian | 2% |
| CPU | 26% | 0% |

<sub>Trung bình 6 vòng, thứ tự ngẫu nhiên, trên RX 5500M. Con số là tỷ lệ thời gian model bị chậm.</sub>

Toàn bộ quá trình, gồm cả các giả thuyết sai và những thứ đã thử mà không giúp (Winograd, tính bằng 16-bit, trải vòng lặp…), nằm trong [nhật ký thí nghiệm](docs/EXPERIMENTS.md).

## Cách hoạt động

```mermaid
flowchart LR
    F["File MP4"] -->|giải mã bằng CPU| V["Khung hình"]
    V --> P["Chuẩn bị<br/>đầu vào"]
    P --> C["15 lớp tích chập<br/>+ attention"]
    C --> H["Lớp cuối<br/>phóng ×4"]
    H --> S["Màn hình"]
    T["Bộ điều khiển"] -.->|bật, tắt| C
    C -.->|thời gian đo được| T
```

1. **Gộp phép tính.** Tích chập, cộng và nhân của khối attention nằm chung một shader, nên bớt được nhiều lần đọc ghi bộ nhớ. Ba lớp cuối cũng gộp thành một.
2. **Hai điểm ảnh mỗi lượt.** Hai điểm cạnh nhau dùng chung phần lớn dữ liệu và cùng bộ trọng số.
3. **Bật từ từ, tự lùi.** Giống đưa phiên bản mới lên server: đo một khung, chạy ngầm 1,5 giây, đủ nhanh mới hiện kết quả. Bỏ khung nhiều thì quay về bản gốc và chờ lâu dần trước khi thử lại. Thiếu số đo thì không bật.
4. **Chỉ tính chỗ thay đổi.** Hình chia thành ô 8×16. Ô có thay đổi được nới ra 16 điểm ảnh, đúng bằng tầm nhìn của model, các ô còn lại giữ kết quả cũ.
5. **Không để dồn khung.** GPU không kịp thì khung mới bị bỏ thay vì xếp hàng làm trễ hình.

## Chạy thử

Cần Node.js 24 và trình duyệt có WebGPU, như Chrome hoặc Edge bản mới.

```sh
npm install
npm run dev -- --port 5199
```

| Lệnh | Việc |
|---|---|
| `npm test` | So bản tham chiếu với ONNX Runtime, kiểm tra bộ điều khiển |
| `npm run build` | Kiểm tra kiểu và đóng gói vào `dist/` |
| `node scripts/bench.mjs --gpu high` | Đo tốc độ trên card rời, cần `npm run dev` đang chạy |
| `node scripts/bench.mjs --gpu software --url "http://127.0.0.1:5199/tune.html#check"` | Kiểm tra mọi shader, không cần GPU |

> [!TIP]
> Trên laptop hai GPU, Chrome thường dùng GPU tích hợp. Muốn dùng card rời: Windows Settings → System → Display → Graphics → Chrome → High performance.

## Dùng trên YouTube

![Cùng một khung hình YouTube 360p: bản gốc bên trái, đã làm nét bên phải](docs/images/youtube.webp)

Extension Chrome thêm nút **NÉT** vào trình phát YouTube. Nó dùng chung engine và bộ điều khiển với trang demo, không xin quyền nào ngoài YouTube và không gửi dữ liệu đi đâu.

```sh
npm install
npm run build:extension
```

1. Mở `chrome://extensions`, bật **Developer mode**, chọn **Load unpacked** rồi chọn thư mục `dist-extension`.
2. Mở một video YouTube, chọn chất lượng **360p**, bấm **NÉT**. Chữ vàng là đang đo GPU hoặc GPU chưa kịp, chữ xanh là đang làm nét.

Trên RX 5500M, YouTube 360p chạy đủ 30 fps, model mất khoảng 24 ms mỗi khung (thử trong khoảng 40 giây). Một [khóa học Python](https://www.youtube.com/watch?v=rfscVS0vtbw) ở 480p cũng đủ 30 fps, vì chỉ khoảng 20% hình phải tính lại. GPU không kịp thì hình gốc hiện lại. Bài giảng và video màn hình có thể xem ở 480p. Video cao hơn 480p được để nguyên.

## CI/CD

Mỗi lần push, GitHub Actions chạy bốn việc song song. Cả bốn qua thì demo mới được đăng.

| Bước | Chặn khi |
|---|---|
| **Test và build** | Lỗi kiểu, hoặc bộ điều khiển và cách xếp trọng số sai |
| **Shader** | Bất kỳ shader nào lệch khỏi ONNX Runtime, hoặc tính một phần hình cho kết quả khác tính cả hình. Chạy trên GPU giả lập |
| **Chất lượng model** | Checksum không khớp danh sách model, model đang dùng không đủ hơn bicubic, hoặc có model khác tốt hơn |
| **Kubernetes** | Cập nhật phiên bản làm rớt dù chỉ một request |

Model đang chạy được ghi trong [`registry.json`](public/models/registry.json). Đổi model hay quay lại bản cũ là sửa một dòng `live`.

Demo là web tĩnh nên không cần Kubernetes. Phần [`k8s/`](k8s) có ở đây để thực hành: health check, tự co giãn, cập nhật không gián đoạn, container chạy bằng user thường. Chạy trên máy bạn với [kind](https://kind.sigs.k8s.io):

```sh
docker build -t webgpu-video:local .
kind create cluster && kind load docker-image webgpu-video:local
kubectl apply -k k8s
kubectl port-forward service/webgpu-video 8080:80
```

## Cấu trúc

```text
src/engine/     shader, xếp trọng số, pipeline GPU, bản tham chiếu CPU
src/            trang demo, bộ điều khiển, trình phát, trang đo tốc độ
scripts/        chuyển model, chấm chất lượng, tinh chỉnh, đo tự động
public/models/  model và danh sách phiên bản
docs/           kế hoạch, nhật ký thí nghiệm, số liệu gốc
tests/          kiểm thử
extension/      khai báo extension YouTube, mã ở src/extension.ts
k8s/            cấu hình Kubernetes
```

## Hạn chế

- Mới đo trên một laptop với hai GPU AMD. Chưa có số cho NVIDIA, Intel, Apple và điện thoại.
- Cách giữ bộ nhớ bận chỉ bật cho GPU AMD RDNA 1, dòng duy nhất đã đo. Card khác có thể gặp vấn đề tương tự mà chưa ai biết.
- Demo phát không có tiếng.
- Có ích với video 480p trở xuống. Video đã nét sẵn thì nên xem bản gốc.

## Giấy phép

Mã nguồn theo [MIT](LICENSE). Model, clip mẫu và thư viện có giấy phép riêng: [THIRD_PARTY.md](THIRD_PARTY.md).
