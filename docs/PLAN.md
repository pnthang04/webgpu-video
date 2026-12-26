# Kế hoạch đào sâu

**Mục tiêu:** làm nét video *đã nén* từ 270p lên 1080p ở 30 fps trên RX 5500M, bằng SPANV2 (2026) và shader tự viết.

## Đang ở đâu

Đo ngày 27/12/2026 trên clip mẫu, 20 khung hình, PSNR kênh sáng. Các số là mức hơn bicubic ở cùng tỷ lệ phóng.

| Model | Phép nhân mỗi điểm ảnh | Ảnh sạch | H.264 CRF 23 | H.264 CRF 30 |
|---|---:|---:|---:|---:|
| ESPCN ×3 (2016, đang dùng) | 59 nghìn | +0,24 dB | +0,14 dB | +0,10 dB |
| SPAN ×4 (2024) | 150 nghìn | +0,95 dB | +0,18 dB | +0,02 dB |
| **SPANV2 ×4 (2026)** | 139 nghìn | +0,91 dB | **+0,29 dB** | +0,07 dB |

- Model mới tốt hơn rõ trên ảnh sạch, nhưng gần như mất lợi thế khi video bị nén. SPAN còn làm nét cả ô vuông do nén.
- **Giới hạn của phép đo:** chỉ một clip hoạt hình, và ảnh đầu vào rất nhỏ (156×90 với ×4) nên vết nén nặng hơn video 270p thật. Bước 1 đo lại cho đúng.

Tốc độ trên RX 5500M với ONNX Runtime Web: SPANV2 480×270 → 1920×1080 mất **99,7 ms**, SPAN mất 103,7 ms. Cần dưới 33 ms.

Engine hiện tại đạt khoảng 675 tỷ phép nhân/giây với ESPCN. Nếu giữ được mức đó, SPANV2 ở 270p mất khoảng 27 ms. Đây là ước tính, chưa đo.

## Bước 1: Đo cho đúng

- [ ] Lấy 4-5 clip 1080p có giấy phép mở: người thật, phim hoạt hình, chữ, cảnh tối, chuyển động nhanh.
- [ ] Thu xuống 270p, nén H.264 ở CRF 18, 23, 28, phóng lại rồi so với bản gốc.
- [ ] Báo cáo PSNR và SSIM cho từng clip, không chỉ số trung bình. Đưa vào CI.

**Xong khi:** một lệnh in ra bảng cho mọi model. **Học được:** đánh giá model mà không tự lừa mình.

## Bước 2: Chạy SPANV2 bằng engine của mình

- [ ] Đổi mô tả model từ danh sách lớp nối tiếp sang đồ thị nhỏ.
- [ ] Thêm: đầu vào RGB, conv 1×1, conv depthwise, cộng, nhân, nối kênh.
- [ ] Gộp conv 1×1, cộng và nhân của khối attention vào một shader. Đội thắng NTIRE 2026 gộp đúng ba phép này để bớt đọc ghi bộ nhớ.
- [ ] So từng lớp với ONNX Runtime.

**Xong khi:** sai số dưới 1e-4 so với ONNX Runtime, và nhanh hơn 99,7 ms. **Học được:** cách một engine suy luận hoạt động.

## Bước 3: Tối ưu có bằng chứng

- [ ] Đo hai trần của card: tốc độ copy bộ nhớ và tốc độ nhân cộng thuần.
- [ ] Tìm điểm nghẽn: giữ số phép nhân, đổi lượng đọc ghi rồi xem thời gian đổi thế nào.
- [ ] Thử từng thứ một: kích thước workgroup, số kênh ra tính mỗi lượt, đọc trước vào bộ nhớ workgroup.
- [ ] Ghi cả thí nghiệm thất bại, gồm lý do bản 16-bit đang chậm hơn 32-bit.

Gợi ý đầu tiên: `packedConv` đang tính cả 64 kênh ra trong một lượt. Trên Apple M5, AetherVSR thấy 16 kênh là tốt nhất, nhiều hơn thì thiếu thanh ghi. RX 5500M có thể khác, nên phải đo.

**Xong khi:** SPANV2 270p → 1080p có p95 dưới 28 ms. Không đạt thì bớt khối hoặc hạ đầu vào xuống 180p, và ghi rõ. **Học được:** profiling GPU, phần đáng giá nhất khi phỏng vấn.

## Bước 4: Trị vết nén

- [ ] Tinh chỉnh SPANV2 có sẵn trên ảnh nén H.264, chạy trên Colab. Không train từ đầu.
- [ ] So bản gốc và bản tinh chỉnh bằng bộ đo ở bước 1, trên clip không dùng để train.

**Xong khi:** ở CRF 23 hơn bicubic ít nhất 0,5 dB và không clip nào kém bicubic. Không đạt thì giữ model gốc và chỉ bật khi video nét. **Học được:** fine-tune đúng vào lỗi đã đo được.

## Bước 5: Tự thích ứng (làm sau cùng)

- [ ] Chạy ngầm model nặng trên vài khung để đo, đủ nhanh mới chuyển sang.
- [ ] Tụt dưới 30 fps thì tự về model nhẹ. Thiếu số đo thì không chuyển.
- [ ] Danh sách model có phiên bản, checksum, PSNR và tốc độ.

**Xong khi:** giả lập máy chậm thì web tự lùi model mà video không đứng. **Học được:** rollout và rollback, giống MLOps phía server.

## Chưa làm

- **Winograd:** giảm 2,25 lần số phép nhân nhưng thêm phép cộng và bộ nhớ. Chỉ thử nếu bước 3 cho thấy nghẽn ở phép tính.
- **Bỏ qua vùng ảnh dễ hoặc đứng yên:** ClassSR tiết kiệm khoảng 50% phép tính trên ảnh 8K. Với video nhỏ có thể ít hơn.
- **Real-ESRGAN:** quá nặng cho real-time trên card này.

## Tài liệu, đọc theo thứ tự

1. [SPAN](https://arxiv.org/abs/2311.12770): mục 3, kiến trúc gốc.
2. [NTIRE 2026 Efficient SR](https://arxiv.org/abs/2604.03198): mục 4.1, SPANV2 và kernel gộp. [Code và trọng số](https://github.com/Amazingren/NTIRE2026_ESR) (MIT).
3. [AetherVSR](https://github.com/yassinsolim/AetherVSR/blob/main/BENCHMARKS.md): dự án gần giống nhất, đọc phần "Bottleneck characterization".
4. [GPU Goldmines](https://arxiv.org/abs/2610.17321): vì sao mỗi GPU cần cấu hình riêng.
5. [AIS 2024](https://arxiv.org/abs/2404.16484): làm nét ảnh nén theo thời gian thực.
6. [Winograd cho CNN](https://arxiv.org/abs/1509.09308) và [ClassSR](https://arxiv.org/abs/2103.04039): chỉ khi cần.
