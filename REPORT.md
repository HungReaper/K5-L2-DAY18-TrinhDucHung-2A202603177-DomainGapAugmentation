# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603177
Link fork GitHub: https://github.com/HungReaper/K5-L2-DAY18-TrinhDucHung-2A202603177-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab, GPU NVIDIA L4 (tất cả các lượt trong bảng)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập | car | person | Giữ nguyên | Chỉnh | Thêm | Xóa |
|---|---:|---:|---:|---:|---:|---:|
| test_real (24 ảnh) | 103 | 21 | 122 | 2 | 0 | 19 |
| real_train (30 ảnh) | 134 | 14 | 140 | 4 | 4 | 33 |

Phần lớn chỉnh sửa là xóa box thừa: YOLO26x gán `person` cho người đang đi xe đạp và gán nhãn cả những vật nhỏ hơn khoảng 12×12 pixel. Có hai lỗi rõ nhất trên tập train. Ở `r060`, model gán `car` cho nắp capô của chính xe gắn camera, nên tôi xóa box này. Ở `r053`, model bỏ sót chiếc xe tải trắng bên trái, nên tôi thêm box `car` vì theo quy tắc xe tải tính là `car`. Trường hợp khó quyết định là `r029`: một người đứng trên vỉa hè cạnh xe đạp. Nếu người đó đứng hoặc dắt xe thì phải gán `person`, nếu đang đạp thì phải bỏ, nhưng ở cỡ ảnh 480×300 khó phân biệt hai trường hợp.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 66.9

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 44.5 | 62.8 | 26.2 | 89.2 |
| synth_only | 30.5 | 37.9 | 23.2 | 97.4 |

`synth_only` gần như hoàn hảo trên ảnh mô phỏng (97.4) nhưng chỉ đạt 30.5 trên ảnh thật, kém `real_only` 14.0 điểm. Precision vẫn khá (72.7) nhưng recall chỉ 25.8: model bỏ sót khoảng ba phần tư số vật. Ví dụ rõ nhất là `r015` trong `synth_only_misses.jpg`: hai ô tô trắng đỗ sát mép phải, rất to và bị khung hình cắt mất một phần, nhưng model bỏ sót cả hai. Ngoài ra `r011` bỏ sót chiếc xe tải chở hàng, còn `r028` và `r032` bỏ sót nhiều xe nhỏ ở xa. Khác biệt chính là ảnh thật có kính chắn gió phản sáng, nền trời cháy sáng, vùng bóng râm tối và nhiều loại xe đa dạng. Ảnh CARLA có màu sạch, ánh sáng đều và ít mẫu xe hơn. Lớp `car` giảm mạnh nhất so với `real_only` (62.8 xuống 37.9), còn `person` chỉ giảm 3 điểm vì ngay cả `real_only` cũng chỉ có 14 người để học. Dù vậy, người đi bộ trong bóng cây ở `r026` vẫn bị bỏ sót vì gần như lẫn vào nền.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mọi lượt đều dùng 30 ảnh thật, 400 bước, `imgsz` 480, `freeze` 10, seed 0. Tôi không lọc ảnh mô phỏng theo điều kiện (đêm, mưa, sương) mà để lab lấy ngẫu nhiên theo seed. Mỗi lượt tôi chỉ đổi một thứ so với lượt trước.

| Lượt | Đổi gì so với lượt trước | AP50 thật | car | person | Recall | Precision |
|---|---|---:|---:|---:|---:|---:|
| real_only | (mốc) | 44.5 | 62.8 | 26.2 | 54.0 | 70.5 |
| thu1 | thêm 200 ảnh mô phỏng | 52.5 | 67.1 | 38.0 | 52.4 | 76.5 |
| thu2 | giảm còn 100 ảnh mô phỏng | 50.7 | 67.4 | 33.9 | 54.0 | 73.6 |
| thu3 | thu2 + lật ngang `fliplr: 0.5` | 51.1 | 64.3 | 37.9 | 57.3 | 75.5 |
| thu4 | thu3 + dán người (`paste_person: 3`, 30 bản sao ảnh thật) | 51.6 | 66.0 | 37.3 | 58.1 | 64.9 |

**thu1.** Tôi đoán ảnh mô phỏng sẽ bù cho việc chỉ có 30 ảnh thật. Kết quả tăng 8 điểm so với `real_only`, chủ yếu nhờ `person` (26.2 lên 38.0), vì tập thật chỉ có 14 người còn ảnh mô phỏng có rất nhiều. So `thu1_misses.jpg` với `synth_only_misses.jpg`: model đã bắt được chiếc hatchback trắng ở `r015` và người đi bộ giữa ảnh `r026`, nhưng vẫn sót xe nhỏ ở xa trong `r028`.

**thu2.** Tôi giảm xuống 100 ảnh để xem ít hơn có đỡ "nhiễm" phong cách mô phỏng không. AP50 giảm 1.8 điểm, và giảm gần hết ở `person` (38.0 xuống 33.9), còn `car` gần như giữ nguyên. Vậy là nhiều ảnh mô phỏng hơn thì tốt hơn cho `person`. (Dòng `note` của `thu2` vẫn ghi "200 ảnh" vì tôi chép từ `thu1` mà quên sửa. Cấu hình thật là 100 ảnh. Tôi giữ nguyên để không phải train lại.)

**thu3 (augmentation đơn giản).** Tôi bật lật ngang vì xe và người xuất hiện ở cả hai bên đường. Trong `thu3_batch.jpg`, chữ "CARLA" trên xe buýt ở `train-s-01-0056` bị ngược, tức là ảnh đã được lật, mà box người vẫn ôm đúng vật. Recall tăng từ 54.0 lên 57.3, `person` tăng 4 điểm nhưng `car` giảm 3 điểm, nên tổng chỉ nhích 0.4. Tôi coi kết quả này là trung tính.

**thu4 (augmentation nâng cao).** Vì `person` vẫn yếu, tôi dán thêm tối đa 3 người cắt từ simulator vào bản sao của 30 ảnh thật. Trong `thu4_augmented.jpg`, ở ảnh `r045` có một người được dán đứng giữa làn đường, cỡ khá to, màu sắc hơi "game". Ở ảnh thứ hai thì không dán được ai, vì số người dán là ngẫu nhiên từ 0 đến 3. Recall cao nhất (58.1) nhưng precision tụt từ 75.5 xuống 64.9, và `person` không tăng. Tôi nghĩ người dán vào trông khác người thật, đứng ở vị trí lạ, nên model học được thêm chút recall mà báo nhầm nhiều hơn.

Điều tôi để ý thêm khi xem `thu3_batch.jpg`: nhiều ảnh mô phỏng có cùng một chiếc xe buýt CARLA đứng ngang đường và một người đứng trước nó. Bộ ảnh mô phỏng vì thế khá lặp lại, nên lượt tới tôi muốn thử loại bớt những ảnh này bằng `synth.exclude`.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 44.5 | 62.8 | 26.2 | 54.0 | 70.5 | 89.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 30.5 | 37.9 | 23.2 | 25.8 | 72.7 | 97.4 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 52.5 | 67.1 | 38.0 | 52.4 | 76.5 | 99.8 |
| thu4 | 30+100+30 | 400 | 480 | 10 | 51.6 | 66.0 | 37.3 | 58.1 | 64.9 | 100.0 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 51.1 | 64.3 | 37.9 | 57.3 | 75.5 | 98.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 50.7 | 67.4 | 33.9 | 54.0 | 73.6 | 98.1 |

**Cấu hình chọn: `thu1`** (30 ảnh thật + 200 ảnh mô phỏng, không augmentation). AP50 trên ảnh thật đạt 52.5, **cao hơn `real_only` 8.0 điểm**, và precision cũng cao nhất (76.5).

Kết luận chính là trộn ảnh mô phỏng vào ảnh thật giúp rõ rệt, nhất là với `person`, lớp mà tập thật có quá ít mẫu. Ngược lại, chỉ dùng ảnh mô phỏng thì kém hẳn (30.5), vì domain gap lớn. Lật ngang và dán người không làm điểm tốt hơn `thu1`. Bước tiếp theo đáng thử là gộp 200 ảnh mô phỏng với lật ngang, và loại bớt ảnh mô phỏng lặp lại.

Giới hạn: tôi chọn cấu hình dựa trên chính 24 ảnh dùng để so sánh, nên con số 52.5 có phần lạc quan. Tập này chỉ có 21 người, nên chỉ cần bắt được hay sót một hai người là AP50 `person` đã đổi vài điểm. Bốn lượt `thu1`–`thu4` chỉ chênh nhau dưới 2 điểm, lại đều chạy một seed duy nhất, nên tôi không chắc thứ hạng giữa chúng là thật. Chỉ có khoảng cách 6–8 điểm so với `real_only` là đủ lớn để tin.
