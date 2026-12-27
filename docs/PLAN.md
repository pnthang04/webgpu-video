# Kế hoạch đào sâu

**Mục tiêu:** làm nét video *đã nén* từ 360p lên 1440p ở 30 fps trên RX 5500M, bằng SPANV2 (2026) và shader tự viết.

Mục tiêu ban đầu là 270p lên 1080p. Bước 1 cho thấy thu video 360p xuống 270p trước khi làm nét thì gần như không được gì, nên đổi sang chạy thẳng ở 360p.

| Bước | Kết quả | Trạng thái |
|---|---|---|
| 1. Đo cho đúng | 5 clip, 4 mức nén, PSNR và SSIM. ESPCN cũ hoá ra gần như không hơn bicubic | Xong |
| 2. SPANV2 bằng engine của mình | Sai số 0,000007 so với ONNX Runtime | Xong |
| 3. Tối ưu có bằng chứng | 92,9 ms (ONNX Runtime nhanh nhất) xuống 29,7 ms. Xem [nhật ký](EXPERIMENTS.md) | Xong |
| 4. Trị vết nén | Tinh chỉnh 50 phút trên CPU, không cần Colab. Ở CRF 23: từ +0,43 lên +0,85 dB, không clip nào kém bicubic | Xong |
| 5. Tự thích ứng | Bật từ từ, tự lùi, danh sách model có checksum | Xong |
| 6. Dùng ngoài đời | Extension YouTube, 30 fps ở 360p | Xong |
| 7. Chỉ tính vùng thay đổi | Video màn hình 480p: từ 40 xuống 17 ms mỗi khung, kết quả giống hệt | Xong |

## Phần dành cho bạn

Code chạy được chưa đủ, phỏng vấn sẽ hỏi *vì sao*. Tự làm các bài dưới đây, ghi số đo và lời giải thích vào nhật ký. Mỗi bài khoảng một buổi tối.

1. **Đọc hiểu.** Mở `src/engine/shaders.ts`, hàm `convShader`. Tự vẽ ra giấy: với kernel `1x2`, một lượt chạy đọc những điểm ảnh nào, và điểm nào được dùng chung?
2. **Đổi kích thước workgroup.** Chạy `tune.html` với `f32_4x8_1x2_planar`, `f32_8x8_1x2_planar` và `f32_16x16_1x2_planar`. Đoán kết quả *trước* khi đo.
3. **Giải thích hai GPU khác nhau.** Lưu 16-bit không giúp RX 5500M nhưng giúp Radeon Vega 20%. Gợi ý: card rời có bộ nhớ riêng, card tích hợp dùng chung RAM với CPU.
4. **Tính tay mức trần.** SPANV2 có 139 nghìn phép nhân cộng mỗi điểm ảnh. Tính thời gian tối thiểu ở 640×360 với 4.033 GFLOPS, rồi so với 26 ms đo được.
5. **Phá rồi sửa.** Sửa một con số trong shader, chạy bước kiểm tra shader và xem nó báo gì.
6. **Đo trên máy khác.** Nhờ bạn bè mở trang đo tốc độ, nhất là máy NVIDIA, Intel hoặc Mac. Dự án đang thiếu số liệu này nhất.

## Câu hỏi phỏng vấn nên tự trả lời được

- Vì sao tính hai điểm ảnh mỗi lượt lại nhanh gần gấp đôi? Vì sao bốn điểm lại chậm hơn hai?
- Winograd cần ít phép nhân hơn 2,25 lần, sao ở đây lại chậm hơn?
- Model chậm 2,7 lần khi phát video thật. Bốn giả thuyết là gì, thí nghiệm nào loại từng cái, và số đo nào chứng minh cái cuối?
- Vì sao chép thêm 128 MB vô ích lại làm nhanh hơn? Vì sao không bật cho mọi GPU?
- Vì sao bộ điều khiển phải chạy ngầm 1,5 giây thay vì đo một khung rồi quyết định?
- Vì sao chỉ tính lại một phần hình mà kết quả vẫn giống hệt? Lề 16 điểm ảnh từ đâu ra?
- PSNR tăng có nghĩa là hình đẹp hơn không?

## Có thể làm tiếp

- **Dùng thông tin khung trước:** model hiện xử lý từng khung riêng, nên có thể nhấp nháy.
- **Tìm lượng chép vừa đủ:** 128 MB tốn khoảng 3 ms mỗi khung. Dùng `playback-test.html#copyMb=80,96,112` để tìm mức thấp nhất mà vẫn ổn định. Bài này rất đáng làm.

## Tài liệu, đọc theo thứ tự

1. [SPAN](https://arxiv.org/abs/2311.12770): mục 3, kiến trúc gốc.
2. [NTIRE 2026 Efficient SR](https://arxiv.org/abs/2604.03198): mục 4.1, SPANV2 và kernel gộp. [Code và trọng số](https://github.com/Amazingren/NTIRE2026_ESR) (MIT).
3. [AetherVSR](https://github.com/yassinsolim/AetherVSR/blob/main/BENCHMARKS.md): dự án gần giống nhất, đọc phần "Bottleneck characterization".
4. [GPU Goldmines](https://arxiv.org/abs/2610.17321): vì sao mỗi GPU cần cấu hình riêng.
5. [AIS 2024](https://arxiv.org/abs/2404.16484): làm nét ảnh nén theo thời gian thực.
6. [Winograd cho CNN](https://arxiv.org/abs/1509.09308) và [ClassSR](https://arxiv.org/abs/2103.04039): chỉ khi cần.
