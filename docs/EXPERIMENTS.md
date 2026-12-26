# Nhật ký thí nghiệm

Máy đo: AMD RX 5500M 4 GB (RDNA 1) và Radeon Vega tích hợp, Ryzen 5 5600H, Chrome 160, Windows 11. Ngày 27/12/2026.
Tất cả là SPANV2 ×4 trừ khi ghi khác. Mỗi số là trung vị sau khi làm nóng GPU. Giữa các lần đo có thể lệch khoảng 5%.

Lệnh đo: `npm run dev -- --port 5199`, rồi `node scripts/bench.mjs --url "http://127.0.0.1:5199/tune.html#kernels=f32_8x8_1x2_planar&size=640x360"`.

## Trần của card

| Phép đo | RX 5500M |
|---|---:|
| Chép bộ nhớ | 89-98 GB/s |
| Nhân cộng thuần (`fma`) | 4.033 GFLOPS |

SPANV2 ở 640×360 cần khoảng 32 tỷ phép nhân cộng, tức 64 tỷ phép tính. Ở mức trần, nó mất 16 ms. Bản cuối mất 26 ms trên GPU, tức khoảng 60% trần.

## Cái gì giúp nhanh hơn

| Thay đổi, 640×360 | Trước | Sau | Vì sao |
|---|---:|---:|---|
| Tính 2 điểm ảnh mỗi lượt thay vì 1 | 62,1 ms | 33,8 ms | Hai điểm cạnh nhau dùng chung phần lớn dữ liệu đầu vào và cùng bộ trọng số |
| Xếp dữ liệu theo kênh | 33,8 ms | 28,5 ms | Các điểm cạnh nhau của một nhóm kênh nằm liền nhau trong bộ nhớ |
| Lưu 16-bit, tính 32-bit | 28,5 ms | 28,7 ms | Không giúp trên RX 5500M, nhưng trên Radeon Vega giảm từ 115,4 xuống 92,3 ms |
| Giải mã video bằng CPU | 71 ms | 26,5 ms | Xem mục dưới |

Ngoài ra, các lớp không dùng cùng lúc chia nhau 4 vùng nhớ thay vì 16, và shader giống nhau chỉ biên dịch một lần.

## Phát hiện lớn nhất: bộ giải mã video làm model chậm 2,7 lần

Đo riêng thì model mất 26 ms, nhưng khi phát video thật lại mất 71 ms và chỉ còn 12 fps. Lần lượt loại trừ:

| Nghi ngờ | Cách thử | Kết quả |
|---|---|---|
| GPU chưa tăng xung | Cho model chạy liên tục 12 giây | Đứng yên ở 71 ms. Loại |
| Phép đo dùng ảnh toàn số 0 | Đo lại bằng ảnh nhiễu | Chỉ chậm hơn 0-6%. Loại |
| Vẽ lên màn hình | Ẩn canvas | Vẫn 71 ms. Loại |
| **Bộ giải mã video trên GPU** | Tạm dừng video, rồi tắt giải mã bằng GPU | Vài giây sau khi dừng, 75 ms tụt còn 30 ms. Tắt hẳn thì phần lớn các lần đo còn 30 ms |

Cách sửa: trang tự đọc file MP4 và yêu cầu WebCodecs giải mã bằng CPU. Khi phát thật: **từ 12 lên 30 fps**.

Nguyên nhân sâu hơn thì **chưa chứng minh được**. Khả năng cao là driver giữ GPU ở mức xung thấp khi bộ giải mã chạy, nhưng trình duyệt không cho xem xung nhịp. Cũng chưa biết card khác có bị không.

## Cái gì không giúp

Đo ở 480×270, bản so sánh mất 20,4-20,7 ms.

| Thử | Kết quả | Ghi chú |
|---|---:|---|
| Chia kênh ra thành nhiều lượt | 33,7-81,7 ms | AetherVSR thấy tốt trên Apple M5. Ở đây thì ngược lại |
| Winograd F(2×2, 3×3) | 35,8 ms | Kết quả đúng (sai số 5e-6), ít phép nhân hơn 2,25 lần, nhưng thêm nhiều đọc ghi |
| Viết `fma` bằng tay | 25,0 ms | Trình biên dịch tự làm tốt hơn |
| Trải vòng lặp ra | 68,1 ms | Biên dịch cũng rất lâu |
| Trọng số trong uniform buffer | 20,5 ms | Không đổi |
| Tính toàn bộ bằng 16-bit | 36,7-45,1 ms | Sai số tới 0,68, không dùng được |
| Kích thước workgroup, 4×8 đến 16×16 | 20-22 ms | Gần như không đổi |
| 4 điểm ảnh mỗi lượt | 25,3 ms | 2 điểm là tốt nhất trên RX 5500M |

Bước attention tốn thêm khoảng 0,8 ms so với tích chập thường. Bỏ phép đọc `skip` không nhanh hơn, còn bỏ phép nhân ma trận thì gần hết phần chênh. Vậy phần tốn là phép tính, không phải bộ nhớ. Viết lại phép nhân đó theo cách khác không cải thiện gì.

## Tự bật và tự lùi

Bản đầu chỉ đo từng khung lẻ rồi quyết định. Nó luôn từ chối, kể cả trên card đủ mạnh, vì GPU đang rảnh chạy ở xung thấp. Bản hiện tại cho model chạy ngầm trên mọi khung trong 1,5 giây rồi mới quyết định.

Không có mức trung gian là có chủ ý. Thu video 360p xuống 270p trước khi làm nét thì nhanh hơn, nhưng kết quả gần như bằng cách phóng to thường (từ -0,06 đến +0,04 dB).
