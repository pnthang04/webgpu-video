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
| Tính 2 điểm ảnh mỗi lượt thay vì 1 | 62,5 ms | 34,1 ms | Hai điểm cạnh nhau dùng chung phần lớn dữ liệu đầu vào và cùng bộ trọng số |
| Xếp dữ liệu theo kênh | 34,1 ms | 28,2 ms | Các điểm cạnh nhau của một nhóm kênh nằm liền nhau trong bộ nhớ |
| Lưu 16-bit, tính 32-bit | 28,2 ms | 29,7 ms | Không giúp trên RX 5500M, nhưng trên Radeon Vega giảm từ 115,2 xuống 92,2 ms |
| Giữ bộ nhớ GPU luôn bận, khi phát video | 72 ms | 27,5 ms | Xem mục dưới |

Ngoài ra, các lớp không dùng cùng lúc chia nhau 4 vùng nhớ thay vì 16, và shader giống nhau chỉ biên dịch một lần.

## Phát hiện lớn nhất: model chậm 2,7 lần khi phát video thật

Đo riêng thì model mất 26-30 ms. Khi phát video thật, nó mất 72 ms và demo chỉ còn 12 fps. Mất bốn giả thuyết mới tới được nguyên nhân:

| Giả thuyết | Thí nghiệm | Kết quả |
|---|---|---|
| 1. GPU chưa kịp tăng xung | Cho model chạy liên tục 12 giây | Sai: đứng yên ở 71 ms |
| 2. Bộ giải mã video trên GPU | Tắt giải mã bằng GPU | **Đúng một nửa:** nhanh lên 30 ms, nhưng về sau vẫn thấy chậm từng đợt, cả khi không có video |
| 3. Vùng nhớ của model bị đẩy khỏi VRAM | Lúc đang chậm, đo tốc độ chép trên vùng nhớ cũ và mới | Sai: cả hai đều nhanh như nhau |
| 4. Driver hạ xung bộ nhớ | Đọc xung bộ nhớ cùng lúc với tốc độ model | **Đúng** |

Manh mối quyết định đến từ việc ghi tốc độ theo từng giây thay vì lấy một con số trung bình. Model nhảy giữa **đúng hai mức**, 30 và 74 ms, mỗi đợt vài giây. Cùng lúc đó, phép nhân cộng thuần đứng yên ở 28 ms. Nhân GPU không đổi, vậy phải là bộ nhớ.

Trình duyệt không cho đọc xung nhịp, nhưng Windows thì có (`scripts/gpu_clocks.py`). Ghép hai chuỗi số đo theo thời gian, hai lượt, không có video:

| Xung bộ nhớ | Xung nhân | Model mỗi khung |
|---:|---:|---:|
| 198 MHz | khoảng 1.450 MHz | **73 ms** |
| 988 MHz | khoảng 1.430 MHz | **30 ms** |

Vậy driver hạ bộ nhớ xuống mức tiết kiệm điện khi thấy nó không đủ bận. Cách sửa là giữ cho nó bận: sau mỗi khung, chép thêm một ít dữ liệu ngay trong VRAM. Phát video thật ở 30 fps, 6 vòng, thứ tự ngẫu nhiên:

| Giải mã | Chép thêm | Tỷ lệ thời gian bị chậm | Từng vòng | Khung bị mất |
|---|---:|---:|---|---:|
| GPU | 0 | **100%** | 100% cả 6 vòng | 52% |
| GPU | 64 MB | 12% | 0-23% | 17% |
| GPU | 128 MB | 2% | 0-6% | 4% |
| CPU | 0 | 26% | 21-29% | 34% |
| CPU | 64 MB | 0% | 0-1% | 2% |
| CPU | 128 MB | **0%** | 0% cả 6 vòng | 2% |

Engine giờ chép thêm 128 MB mỗi khung, tốn khoảng 3 ms, nhưng chỉ trên dòng GPU đã đo (RDNA 1). Demo đạt 30 fps với cả hai cách giải mã.

**Chắc tới đâu?**
- Chắc: làm bộ nhớ bận hơn thì hết chậm. Khác biệt lặp lại ở cả 6 vòng, các nhóm không chồng lên nhau.
- Chắc: khi phát thật bằng bộ giải mã GPU mà không chép thêm, bộ nhớ nằm ở 198 MHz 100% thời gian. Chép thêm 128 MB thì 0%.
- Chưa rõ: vì sao bộ giải mã trên GPU làm driver dễ hạ xung hơn. Có [báo cáo tương tự trên RX 5700](https://community.amd.com:443/t5/graphics-cards/low-mem-clock-speed-when-videos-in-the-background-rx-5700/td-p/117999), cùng thế hệ: xung bộ nhớ tụt từ 1750 xuống 1000 MHz khi có video phát nền.
- Chưa biết: card khác có bị không. Cách sửa cũng làm card tốn điện hơn.

Chạy lại: `node scripts/bench.mjs --url "http://127.0.0.1:5199/playback-test.html#seed=1"`. Số liệu gốc: [playback-rx-5500m.json](benchmarks/playback-rx-5500m.json).

**Bài học về cách đo:**
- Phép đo trần của card bỏ qua các lượt đầu "để làm nóng", nên chính nó đánh thức bộ nhớ và che mất vấn đề.
- Trung vị che mất việc có hai trạng thái. Phải xem cả chuỗi theo thời gian.
- Đừng sửa code khi đang đo: server dev tự nạp lại trang và làm hỏng một vòng. Vòng đó đã bị bỏ.

## Chỉ tính lại vùng thay đổi

**Đo trước khi làm.** Bao nhiêu phần hình thực sự đổi giữa hai khung, sau khi đã nén H.264 và cộng cả phần lề model cần?

| Video 360p | Phải tính lại, so bằng nhau tuyệt đối | Cho phép lệch 4/255 |
|---|---:|---:|
| Code đang gõ | 6% | 2% |
| Code, cuộn trang, webcam ở góc | 18-20% | 14-15% |
| Phim | 99% | 98% |

Mình từng lo vết nén làm vùng đứng yên vẫn đổi nhẹ. Thực tế thì không: x264 chép nguyên các khối không đổi. So tuyệt đối đã đủ lợi, nên không cần ngưỡng, và chất lượng không giảm chút nào.

**Lề phải rộng bao nhiêu?** Model có 15 lớp 3×3 và một lớp cuối, nên một điểm ảnh ảnh hưởng tới kết quả cách nó 16 điểm. Kết quả trung gian của khung trước đã bị ghi đè, nên các lớp trong cần thêm 16 điểm nữa. Bước kiểm tra shader so với tính cả hình và đòi sai số đúng bằng 0. Cố tình bớt lề đi 8 điểm thì nó báo lỗi ngay.

**Bản đầu làm phim chậm đi.** Khi cả hình thay đổi, thời gian tăng từ 30 lên 35 ms, đủ để phim 360p mất mốc 30 fps.

| Bản | 640×360, cả hình thay đổi |
|---|---:|
| Không có tính năng này | 30,0 ms |
| Lập danh sách ô, `dispatchWorkgroupsIndirect` | 35,2 ms |
| Thêm bản shader cũ để GPU tự chọn, vẫn dùng indirect | 36,0 ms |
| Gọi đủ mọi nhóm, ô không đổi thì thoát ngay | 26,9-29,5 ms |

- Mình đoán các ô trong danh sách bị xáo trộn làm GPU đọc bộ nhớ kém hiệu quả. **Sai:** bản thứ hai chạy đúng shader cũ, theo đúng thứ tự cũ, mà vẫn chậm.
- Điểm chung của hai bản chậm là lệnh indirect. Mỗi lớp ở giữa tốn thêm khoảng 0,4 ms. Bỏ nó đi thì hết.
- Chưa rõ: vì sao lệnh indirect tốn vậy, và vì sao bản cuối có lúc nhanh hơn cả bản gốc. Kết quả đã được so ở 640×360 và 854×480: không giá trị nào khác.

**Phát thật,** clip màn hình 480p: mất 22-23% khung khi tính cả hình, 0,4-2,1% khi chỉ tính vùng thay đổi. Phim thì như nhau. Lúc đổi trang, cả hình phải tính lại trong khoảng 48 ms, nên có thể mất một khung.

Clip trên là mình dựng, nên thử thêm một khóa học Python thật trên YouTube bằng extension: ở 480p phải tính lại 19-20% hình, 16-18 ms mỗi khung, 30 fps trong 20 giây. Hình nén AV1 của YouTube cũng giữ nguyên các vùng đứng yên.

Số liệu gốc: [sparse-rx-5500m.json](benchmarks/sparse-rx-5500m.json). Chạy lại: `scripts/make_screencast.py`, rồi `node scripts/bench.mjs --url "http://127.0.0.1:5199/playback-test.html#seed=1&decoder=cpu&sparse=0,1&copyMb=128&clip=/data/screencast-480.mp4"`.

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

## Tinh chỉnh cho video nén

Model gốc chỉ được huấn luyện trên ảnh sạch. Lấy trọng số có sẵn, học thêm 8.300 bước trên 72 đoạn video REDS, mỗi đoạn có bản sạch và bản nén ở CRF 18, 21, 24, 27, 30. Tám đoạn khác dùng để chọn bản tốt nhất. Mức thay đổi trên tám đoạn đó, so với model gốc:

| Thời gian | Sạch | CRF 18 | CRF 21 | CRF 24 | CRF 27 | CRF 30 |
|---|---:|---:|---:|---:|---:|---:|
| 5 phút | −0,43 | +0,28 | +0,30 | +0,28 | +0,23 | +0,18 |
| 25 phút | −0,29 | +0,27 | +0,32 | +0,33 | +0,29 | +0,24 |
| 50 phút | −0,24 | +0,28 | +0,33 | +0,34 | +0,30 | +0,25 |

- Phần lớn lợi ích đến trong 5 phút đầu. Sau đó chủ yếu là lấy lại chất lượng trên ảnh sạch.
- Dự định chạy 120 phút nhưng máy thiếu RAM nên dừng ở phút 50. Lúc đó đường cong đã gần phẳng.
- Mình có xem điểm trên 5 clip thử một lần ở phút thứ 5 để biết hướng này có đúng không. Bản cuối được chọn chỉ dựa trên tám đoạn REDS.
- PSNR thưởng cho ảnh mềm và an toàn. Nhìn bằng mắt, bản tinh chỉnh sạch hơn nhưng kém sắc hơn bản gốc một chút.

## So với ONNX Runtime có công bằng không?

Lúc đầu mình chỉ so với cấu hình mặc định và được 3,6 lần. Thử thêm các tùy chọn của nó: bố cục NCHW chậm hơn (185 ms), còn cố định kích thước ảnh và bật graph capture thì nhanh hơn (88-95 ms). README dùng cấu hình nhanh nhất này làm mốc, nên con số là 3,1 lần.

## Tự bật và tự lùi

Bản đầu chỉ đo từng khung lẻ rồi quyết định. Nó luôn từ chối, kể cả trên card đủ mạnh, vì GPU đang rảnh thì chạy chậm. Bản hiện tại cho model chạy ngầm trên mọi khung trong 1,5 giây rồi mới quyết định.

Không có mức trung gian là có chủ ý. Thu video 360p xuống 270p trước khi làm nét thì nhanh hơn, nhưng kết quả gần như bằng cách phóng to thường (từ -0,06 đến +0,04 dB).
