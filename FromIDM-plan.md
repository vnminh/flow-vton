# Kế hoạch: gắn khoanh vùng vào IDM-VTON, so với Leffa

- **Cập nhật:** 27/12/2026
- **Cỡ ảnh:** 1024 × 768. **Máy:** 1 GPU 24 GB là mức nên có, 48 GB thì thoải mái. Chưa đo bộ nhớ thật
- **Vì sao làm hướng này:** [confirm-plan.md](confirm-plan.md). **Công thức:** [docs/OurMethod.md](docs/OurMethod.md)
- **Để sau:** train base riêng, [FromBase-plan.md](FromBase-plan.md)

## 1. Ý chính

IDM-VTON là model mạnh, đã train sẵn, và **chưa được dạy attention nhìn đúng chỗ**. Leffa dạy điều đó bằng loss khi train. Ta gắn khoanh vùng vào IDM-VTON **mà không train lại nó**, rồi so cả ba.

```mermaid
flowchart LR
    S0["Bước 0<br/>cài đặt, thử 2 ảnh"] --> S1["Bước 1<br/>train mạng warp"]
    S1 -->|"warp.pt, heads.pt"| S2["Bước 2<br/>validation: chọn độ rộng vùng"]
    S2 -->|Đạt| S3["Bước 3<br/>test: IDM, IDM + khoanh vùng, Leffa"]
    S2 -->|Không đạt| X["Dừng"]
    S3 -->|Đạt| S4["Bước 4<br/>mạng warp chính xác hơn"]
    S4 --> S5["Bước 5<br/>train nhẹ kết hợp"]
```

| Bước | Câu hỏi | Có trong script |
| --- | --- | --- |
| 0. Cài đặt | Cả hai model có chạy được không | Có |
| 1. Mạng warp | Đoán vị trí lệch bao nhiêu | Có |
| 2. Validation | Khoanh vùng có giúp IDM không, nên rộng bao nhiêu | Có, **tự dừng nếu không giúp** |
| 3. Test | Hơn IDM bao nhiêu, đứng ở đâu so với Leffa | Có |
| 4. Mạng warp tốt hơn | Flow chính xác hơn có giúp thêm không | Viết sau khi bước 3 đạt |
| 5. Train kết hợp | Train cùng nhau có giúp thêm không | Viết sau khi bước 3 đạt |

## 2. Chạy

**Cần có:** file `zalando-hd-resized.zip` ([VITON-HD](https://github.com/shadow2496/VITON-HD)), máy có PyTorch + CUDA, ổ cứng trống khoảng 100 GB. Script tự tải IDM-VTON và Leffa. **Không cần** R0 hay FLUX.

```bash
tmux
cd /workspace/flow-vton
bash run/idm_all.sh --zip /workspace/zalando-hd-resized.zip
```

- **Bị ngắt:** chạy lại đúng lệnh cũ. Phần đã xong được bỏ qua.
- **Dữ liệu đã giải nén sẵn:** `export VTON_DATA=/đường/dẫn` rồi bỏ `--zip`.
- **Có nhiều GPU:** script tự chia ảnh cho tất cả.

| Tham số | Mặc định | Nghĩa |
| --- | --- | --- |
| `--val-limit` | 100 | Số ảnh validation ở bước 2 |
| `--val-more` | 300 | Tổng số ảnh nếu lần đầu chưa rõ |
| `--test-limit` | 500 | Số cặp test. **0 là đủ 2.032 cặp**, dùng cho bảng cuối |
| `--radii` | `"0 1 2"` | Các độ rộng vùng cần thử, tính bằng ô 16 px |
| `--share` | 0.3 | Head nhìn đúng chỗ từ mức này trở lên thì được khoanh |
| `--force` | 0 | Đặt 1 để chạy test dù bước 2 không đạt |
| `--batch` | 2 | Giảm còn 1 nếu hết bộ nhớ |
| `--out` | `runs/idm` | Đổi khi đổi tham số khác |

## 3. Kết quả nằm ở đâu

| File trong `runs/idm/` | Từ bước | Dùng để |
| --- | --- | --- |
| `log.txt` | Tất cả | Theo dõi tiến độ, tìm lỗi |
| `warp/warp.pt`, `warp/log.txt` | 1 | Mạng warp và độ lệch của nó |
| `heads.pt` | 1 | Head được khoanh |
| `val.md`, `val_view.jpg` | 2 | Bảng và ảnh ghép trên validation |
| `choice.json` | 2 | Đạt hay không, độ rộng được chọn |
| **`test_paired.md`** | 3 | **Bảng chính:** mặc lại đúng áo, có đáp án |
| **`test_unpaired.md`** | 3 | Đổi áo, không có đáp án |
| `view.jpg` | 3 | Ảnh ghép ba model |
| `test/<model>/` | 3 | Toàn bộ ảnh |

## 4. Từng bước

### Bước 1. Mạng warp

**Train lại từ đầu bằng code hiện có, chưa cần đổi cho cỡ 1024.** Mạng nhận ảnh thu nhỏ 256 × 192 và trả vị trí theo tỉ lệ 0 đến 1, nên dùng được cho mọi cỡ. Điểm khớp để dạy nó vốn tìm trên ảnh 1024 × 768.

**Đạt khi** độ lệch trong `warp/log.txt` quanh 16 px trở xuống (đo ở cỡ 512 × 384).

### Bước 2. Chọn độ rộng vùng trên validation

So IDM với IDM + khoanh vùng ở ba độ rộng. Chỉ `lpips_garment` quyết định:

| Kết quả | Điều kiện | Script làm gì |
| --- | --- | --- |
| **Đạt** (`PASSED`) | Có độ rộng giảm trung bình, và cả khoảng tin cậy 95% nằm dưới 0, trên tất cả áo hoặc riêng áo nhiều hoạ tiết | Chọn độ rộng giảm nhiều nhất, sang bước 3 |
| **Chưa rõ** (`UNCLEAR`) | Có mức giảm từ 1% nhưng khoảng còn chứa 0 | Tăng lên 300 ảnh, xét lại một lần |
| **Không đạt** (`NO IMPROVEMENT`) | Còn lại | Dừng, không tốn tiền cho test |

**Lưu ý:** ảnh validation nằm trong tập train của IDM-VTON, nên IDM có thể đã thuộc chúng và lợi ích nhìn thấy **nhỏ hơn thật**. Nếu dừng ở đây mà ảnh trong `val_view.jpg` trông tốt hơn, có thể chạy tiếp bằng `--force 1`.

### Bước 3. So ba model trên test

Mọi model nhận cùng cặp ảnh, cùng mặt nạ, cùng cỡ, và không dán lại nền gốc. Mỗi model dùng số bước và guidance mặc định của tác giả: IDM 30 bước, 2,0; Leffa 50 bước, 2,5.

Mỗi bảng có phần so với IDM và phần so với Leffa:

| So sánh | Chứng minh điều gì |
| --- | --- |
| **IDM + khoanh vùng so với IDM** | **Phương pháp có ích hay không.** Đây là câu trả lời chính |
| IDM + khoanh vùng so với Leffa | Cả hệ thống mạnh đến đâu. **Không** chứng minh cách của ta hơn loss của Leffa, vì hai bên khác model nền (SDXL và SD1.5) |

**Đạt khi** `lpips_garment` giảm so với IDM, khoảng tin cậy không chứa 0, và `fid` không xấu đi rõ.

### Bước 4. Mạng warp chính xác hơn (viết sau)

Mạng hiện lệch khoảng 14 đến 16 px ở cỡ 512, tức khoảng 30 px ở 1024, gần 2 ô. Sẽ thử ảnh vào 512 × 384 và lưới flow dày hơn. Đo lại như bước 2 trên validation trước khi chạm vào test.

### Bước 5. Train nhẹ kết hợp (viết sau)

Train phần attention của IDM cùng mạng warp, dựa trên code train của IDM-VTON. Bắt buộc có **bản đối chứng** train cùng số bước nhưng không khoanh vùng, để tách phần lợi do train thêm.

## 5. Đọc bảng

| Tên | Nghĩa | Tốt khi |
| --- | --- | --- |
| **`lpips_garment`** | Khác ảnh thật, chỉ vùng áo. **Thước đo chính** | Thấp |
| `lpips`, `lpips_sq` | Khác ảnh thật, toàn ảnh, hai loại mạng chấm | Thấp |
| `ssim` | Giống ảnh thật từng điểm | Cao |
| `fid`, `kid` | Cả tập ảnh giống ảnh thật | Thấp |
| `sift` | Số điểm khớp hoạ tiết. Hơi có lợi cho ta, vì mạng warp học từ SIFT | Cao |
| `dino` | Áo trong kết quả giống ảnh áo | Cao |

- Dòng `printed garments` là riêng các áo nhiều hoạ tiết (từ 20 điểm khớp).
- **Khoảng tin cậy chứa 0 thì ghi "chưa chắc chắn".**
- FID trên ít hơn 1.000 ảnh chỉ dùng để so trong cùng bảng.
- **Không trộn số chép từ bài báo vào bảng.**

## 6. Thời gian

Tốc độ thật của IDM-VTON và Leffa ở cỡ này **chưa đo**. Bước 0 in ra `s/image` của cả hai, lấy số đó nhân với số ảnh:

| Phần | Số ảnh | Nếu 10 giây mỗi ảnh (giả định) |
| --- | --- | --- |
| Bước 2 | 400, tối đa 1.200 nếu chưa rõ | 1,1 giờ, tối đa 3,3 giờ |
| Bước 3, 500 cặp | 3.000 | 8,3 giờ |
| Bước 3, đủ 2.032 cặp | 12.192 | 34 giờ |

Cộng thêm tải trọng số, tìm điểm khớp bằng CPU, train mạng warp (lần trước khoảng 10 phút) và chấm điểm. Muốn nhanh thì dùng `--test-limit 200` trước, sau đó tăng lên; ảnh đã có được dùng lại.

## 7. Khi có kết quả

| Kết quả | Làm gì tiếp |
| --- | --- |
| Hơn IDM rõ ràng | Bước 4 rồi bước 5 |
| Chỉ hơn trên áo nhiều hoạ tiết | Vẫn tiếp tục, nhưng nói rõ phạm vi khi viết bài |
| Không hơn IDM | Lợi ích trên R0 có thể do R0 yếu. Bàn lại hướng, **chưa** trả tiền train base |

**Chép về trước khi xoá máy:** `runs/idm/*.md`, `*.json`, `*.jpg`, `log.txt`, `heads.pt`, `warp/`.

## 8. Lỗi dễ gặp

| Hiện tượng | Cách xử lý |
| --- | --- |
| Hết bộ nhớ | `--batch 1` |
| `images made with other settings` | Đã đổi tham số: dùng `--out` khác |
| `no head reaches --share` | IDM không có head nhìn đúng chỗ. Thử `--share 0.2 --out runs/idm_02` |
| Mất mạng khi cài đặt | Chạy lại đúng lệnh cũ |
