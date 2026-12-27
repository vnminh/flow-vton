# Bản giao việc: dùng flow để định hướng attention trong thử đồ

- **Cập nhật:** 27/12/2026
- **Dành cho:** các thành viên chạy ablation và thử nghiệm mở rộng
- **Giải thích chi tiết phương pháp:** [docs/huong-di.md](docs/huong-di.md), nên đọc trước
- **Nhật ký đầy đủ:** [docs/nhat-ky-ket-qua.md](docs/nhat-ky-ket-qua.md) (kế hoạch ban đầu, cả các cách đã thất bại)

## 1. Tóm tắt

**Bài toán.** Model thử đồ nhận ảnh áo và ảnh người đã che áo, rồi vẽ người mặc áo đó. Nó hay đặt hình in, hoạ tiết sai chỗ.

**Ý tưởng.** Một mạng nhỏ (mạng warp) đoán mỗi điểm trên người ứng với điểm nào trên áo. Khi sinh ảnh, ta dùng kết quả đó để giới hạn vùng áo mà mỗi patch người được nhìn. Model gốc **không cần train lại**.

**Kết quả chính.** Trên 74 áo có chữ hoặc hoạ tiết, LPIPS vùng áo giảm **3,4%** (khoảng tin cậy 95%: 1,0 đến 5,9%). LPIPS càng thấp càng giống ảnh thật.

**Chưa đạt.** Độ đúng của chữ không đổi. Cách này sửa **vị trí**, không sửa **nét chữ**.

### Thuật ngữ

| Từ | Nghĩa |
| --- | --- |
| Flow | Với mỗi pixel trên người, toạ độ điểm tương ứng trên ảnh áo |
| Patch | Ô 16 × 16 pixel. Ảnh 512 × 384 có 768 patch |
| Head | Một "bộ mắt" của attention. Model có 25 block × 24 = 600 head |
| Khoanh vùng | Head giữ cách nhìn riêng, nhưng chỉ trong vùng áo mà flow chỉ tới |
| Flow đáp án | Flow khớp từ ảnh người thật. Chỉ để đo mức trần, **không có** khi dùng thật |
| Flow đoán được | Flow của mạng warp, chỉ dùng ảnh áo, ảnh người đã che áo, DensePose và mặt nạ |
| Đúng áo / đổi áo | Mặc lại chính áo trong ảnh (có đáp án) / mặc áo khác (không có đáp án) |

## 2. Phương pháp hiện tại

```mermaid
flowchart LR
    G["Ảnh áo"] --> W["Mạng warp"]
    P["Người che áo + DensePose"] --> W
    W --> F["Flow"]
    F --> A["Tỉ lệ pixel theo patch"]
    A --> N["Vùng được nhìn: nới thêm 1 patch"]
    N --> D["FLUX + LoRA R0: khoanh vùng 58 head"]
    G --> D
    P --> D
    D --> O["Ảnh kết quả"]
```

1. **Từ flow ra tỉ lệ.** `A(i, j)` là phần pixel của patch người `i` rơi vào patch áo `j`, chia mềm cho 4 patch gần nhất. `c(i) = Σ_j A(i, j)` là phần pixel có điểm tương ứng.
2. **Vùng được nhìn.** `N(i)` gồm các patch áo có `A(i, j) > 0`, nới thêm 1 patch mỗi phía.
3. **Khoanh vùng.** Gọi `a` là attention gốc, `m(i)` là tổng attention dành cho áo, `k(i, j) = a(i, j)` nếu `j` thuộc `N(i)` và bằng 0 nếu không:

`a_mới(i, j) = a(i, j) + α · c(i) · ( m(i) · k(i, j) / Σ_j k(i, j) − a(i, j) )`

Chỉ áp dụng cho các patch áo `j`. Phần nhìn vào người, nền và câu lệnh giữ nguyên.

| Thiết lập | Giá trị hiện tại |
| --- | --- |
| Model nền | FLUX.2 klein base 4B + LoRA R0 (r = 32) |
| Ảnh | 512 × 384 |
| Số bước khử nhiễu | 12 |
| Head bị khoanh vùng | 58 head có ít nhất 30% attention áo nằm gần điểm đúng, đo trên 8 áo chỉnh |
| Độ mạnh `α` | 1 |
| Mạng warp | 3,5 triệu tham số, train trên 3.035 cặp |

## 3. Đã biết gì

74 áo, cùng nhiễu ban đầu, so với model gốc:

| Tên nhánh trong code | Cách làm | LPIPS vùng áo (95%) | Áo tốt hơn gốc |
| --- | --- | --- | --- |
| `GPh0.3` | **Khoanh vùng, flow đoán được** | **−3,4%** (−5,9 đến −1,0) | 51/74 |
| `Gh0.3` | Khoanh vùng, flow đáp án | −4,2% (−6,3 đến −2,5) | 61/74 |
| `GAh0.3` | Như trên, flow là affine | −4,2% (−6,3 đến −2,4) | 61/74 |
| `Lh0.3` | Khoanh quanh chỗ model tự nhìn, không flow | −0,4% (−1,7 đến +1,1) | 47/74 |
| `G3-16h0.3` | Flow đáp án bị làm lệch 16 px | −5,6% (−8,4 đến −3,2) | 60/74 |
| `G3-32h0.3` | Flow đáp án bị làm lệch 32 px | −1,2% (−4,2 đến +1,7) | 37/74 |

- **Lợi ích là do flow.** Bản không flow gần như không giúp. Flow của áo khác làm LPIPS xấu đi 13% (mới đo trên 30 áo).
- **Chỉ cần đúng ở mức thô.** Mức cho phép nằm giữa 16 và 32 px. Mạng warp đang lệch trung vị 13,7 px với áo có chữ và 15,6 px với áo hoạ tiết.
- **B-spline chưa hơn affine.**
- **Thay hẳn attention bằng tỉ lệ pixel thì vỡ chữ** (độ đúng của chữ từ 0,565 về 0 trên áo chỉnh). Nguyên nhân: mọi head bị ép nhìn giống nhau.
- **Dạy attention bằng loss lúc train** (nhánh D trước đây) làm attention đúng hơn nhưng ảnh gần như không đổi.

**Đổi áo, 500 người ngẫu nhiên** (`GPh0.3` so với gốc): số điểm khớp SIFT với ảnh áo tăng **17,7%** (8,6 đến 27,4), FID gần như không đổi (22,65 → 22,75). Có ca hỏng: áo chụp nghiêng `02969_00` bị vỡ chữ.

| Thước đo, đúng áo, 500 người | So với gốc (khoảng tin cậy 95%) |
| --- | --- |
| LPIPS vùng áo, tất cả | **−1,0%** (−1,7 đến −0,3), 60% số áo tốt hơn |
| LPIPS vùng áo, 67 áo nhiều hoạ tiết | **−2,6%** (−4,9 đến −0,2), 70% số áo tốt hơn |
| Số điểm khớp SIFT, tất cả | +23,2% (+12,6 đến +35,1) |
| FID | 17,92 → 18,02, gần như không đổi |

LPIPS thay đổi quá 5%: 72 áo tốt lên, 46 áo xấu đi.

Tính chung thì chưa đạt ngưỡng 2%, chỉ nhóm nhiều hoạ tiết đạt. **Gói E tạm hoãn**: ưu tiên giảm số áo xấu đi (B1) và chọn cấu hình tốt hơn (gói A) trước.

Các việc A1–A6 và C1–C3 đang được chạy tự động (27/12/2026). Xem `scores/` trong [repo kết quả](https://huggingface.co/datasets/leevox/flow-vton-results) trước khi nhận việc, tránh chạy lại.

**Điểm yếu cần các gói dưới đây trả lời:** 74 áo được chọn vì có đủ điểm khớp, chưa phải áo bất kỳ; mức giảm ở một áo điển hình chỉ khoảng 1,5%; mới thử một model và một bộ dữ liệu.

## 4. Quy tắc chung (bắt buộc)

1. **Không đụng tập test** của VITON-HD cho tới lần chạy cuối.
2. **Dùng đúng danh sách áo:**

| File trong `results/` | Số lượng | Dùng để |
| --- | --- | --- |
| `garments.json`, mục `dev` | 8 áo | Chỉnh tham số, thử code |
| `eval74.json` | 74 áo có chữ, hoạ tiết | So sánh ablation |
| `paired500.json` | 500 người, đúng áo | Kết quả trên áo ngẫu nhiên |
| `unpaired500.json` | 500 người, đổi áo | Kết quả đổi áo |
| `confirm.json` | 456 áo **chưa ai dùng** | Xác nhận lần cuối, chỉ chạy **một lần** cho cấu hình thắng |

3. **Không chọn cấu hình tốt nhất trên `eval74` rồi báo luôn số đó.** Cấu hình được chọn phải chạy lại trên `confirm.json`.
4. **Luôn chạy cùng nhánh gốc `O0`** trên cùng máy, cùng seed, cùng số bước.
5. **Luôn báo khoảng tin cậy 95%** và số áo tốt hơn. Khoảng chứa 0 thì ghi "chưa chắc chắn".
6. **Báo cả kết quả xấu.** Không bỏ ảnh hỏng, không bỏ nhánh thua.
7. **Flow đáp án chỉ là mức trần.** Không đưa các nhánh `Gh…`, `GAh…`, `G3-…` vào bảng so với phương pháp khác.
8. **Mỗi người ghi vào thư mục riêng:** `results/<mã việc>/`, ví dụ `results/A1/`.

## 5. Cài đặt

**Máy:** 1 × RTX 4090. Batch 12 dùng khoảng 15,5 GB bộ nhớ GPU nên bản 24 GB đủ. Ổ cứng 80 GB. Chọn máy có mạng nhanh, vì phải tải FLUX (7,4 GB) và dữ liệu (4,9 GB).

**Nhận từ trưởng nhóm:**

- Quyền vào repo git này: code và tài liệu.
- `tai-nguyen.tar.gz` (khoảng 160 MB): LoRA R0, mạng warp, điểm khớp, danh sách áo. Trưởng nhóm tạo bằng `bash scripts/pack.sh /đường/dẫn/last.pt`.
- `zalando-hd-resized.zip` (4,9 GB): VITON-HD. Link ở [README](README.md).

```bash
cd /workspace
git clone <link repo> flow-vton      # thư mục phải tên là flow-vton
tar xzf tai-nguyen.tar.gz
bash flow-vton/scripts/setup_cloud.sh /workspace/zalando-hd-resized.zip
```

Thấy `SETUP_DONE` là xong. Lệnh này tự chạy 4 kiểm thử và chỉ giải nén tập train.

**Kiểm tra trước khi làm việc chính.** Mọi người chạy đúng lệnh này và so số:

```bash
cd /workspace/flow-vton
python scripts/s2_oracle.py --arms O0 GPh0.3 --list results/eval74.json \
  --batch 12 --resident 25 --steps 12 --out results/kiemtra
python scripts/s2_score.py results/kiemtra GPh0.3
```

Phải ra LPIPS khoảng **0,2602 so với 0,2694** (−3,4%). Lệch quá 0,001 thì dừng và báo trưởng nhóm.

**Thời gian trên RTX 4090:** khoảng 3 đến 4 giây mỗi ảnh ở 12 bước, tức khoảng **5 phút cho một nhánh trên 74 áo** và 30 phút cho một nhánh trên 500 áo. Train mạng warp mất khoảng 10 phút.

### Cách đặt tên nhánh

Ghép các phần theo thứ tự, ví dụ `GPh0.3r2t0-5@0.5`:

| Phần | Nghĩa |
| --- | --- |
| `O0` | Model gốc |
| `G` / `O` / `L` | Khoanh vùng / thay hẳn attention / khoanh quanh chỗ model tự nhìn |
| `P`, `A`, `2`, `3-16`, `4` ngay sau chữ đầu | Flow đoán được, affine, đếm cứng, lệch 16 px, flow của áo khác. Không ghi: flow đáp án |
| `h0.3` | Chỉ các head có điểm từ 0,3. Không ghi: mọi head |
| `r2` | Nới vùng nhìn 2 patch (mặc định 1) |
| `t0-5` | Chỉ khoanh vùng ở bước 0 đến 5 (mặc định mọi bước) |
| `@0.5` | Độ mạnh `α` = 0,5 (mặc định 1) |
| `:14-20` | Chỉ các block 14 đến 20 |

Tuỳ chọn khác của `s2_oracle.py`: `--seed 7`, `--steps 28`, `--warp weights/ten-khac.pt`. Ảnh đã có thì tự bỏ qua, nên bị ngắt chỉ cần chạy lại lệnh cũ. **Đổi seed, số bước hoặc mạng warp thì phải đổi `--out`.**

### Các lệnh chấm

| Lệnh | Cho ra |
| --- | --- |
| `s2_score.py results/X NHÁNH…` | LPIPS vùng áo và độ đúng của chữ (OCR), dùng cho `eval74` |
| `s4_score.py results/X O0 NHÁNH…` | Số điểm khớp SIFT, độ giống theo DINOv2, FID, KID, và LPIPS nếu đúng áo. Nhánh đầu là mốc |
| `view.py anh.jpg results/X O0,GPh0.3 TÊN…` | Ảnh ghép: áo, ảnh thật, từng nhánh. Chỉ cho đúng áo |

## 6. Bảng phân việc

Các gói A, B, C, D độc lập, làm song song được. Gói E và F chờ quyết định của trưởng nhóm.

| Gói | Nội dung | Cần viết code | Giờ GPU ước tính | Ưu tiên | Người làm |
| --- | --- | --- | --- | --- | --- |
| **A** | Ablation cách khoanh vùng | Không | 2–3 | **Cao** | |
| **B** | Cải thiện mạng warp | Vừa | 3–5 | **Cao** | |
| **C** | Độ tin cậy của kết quả | Ít | 5–7 | **Cao** | |
| **D** | So với phương pháp khác, khảo sát bài báo | Nhiều | Chưa rõ | **Cao** | |
| **E** | Train LoRA cùng khoanh vùng | Nhiều | Đo trước khi chạy | Chờ kết quả 500 cặp | |
| **F** | Mở rộng: model khác, dữ liệu khác, nét chữ | Nhiều | Chưa rõ | Sau A–C | |

Giờ GPU của A, B, C là ước tính từ tốc độ ở mục 5, chưa tính thời gian cài đặt.

## 7. Gói A: ablation cách khoanh vùng

**Câu hỏi chung:** phần nào của phương pháp thật sự cần thiết?

Mọi việc trong gói này dùng `eval74`, chỉ cần đổi tên nhánh:

```bash
python scripts/s2_oracle.py --arms O0 GPh0.1 GPh0.2 GPh0.3 GPh0.4 GP --list results/eval74.json \
  --batch 12 --resident 25 --steps 12 --out results/A1
python scripts/s2_score.py results/A1 GPh0.1 GPh0.2 GPh0.3 GPh0.4 GP
```

| Mã | Câu hỏi | Nhánh cần chạy |
| --- | --- | --- |
| **A1** | Khoanh vùng bao nhiêu head là đủ? | `GPh0.1` (229 head), `GPh0.2` (106), `GPh0.3` (58), `GPh0.4` (25), `GP` (cả 600) |
| **A2** | Vùng nhìn rộng bao nhiêu? | `GPh0.3r0`, `GPh0.3`, `GPh0.3r2`, `GPh0.3r3` |
| **A3** | Độ mạnh bao nhiêu? | `GPh0.3@0.25`, `GPh0.3@0.5`, `GPh0.3@0.75`, `GPh0.3` |
| **A4** | Bước khử nhiễu nào quan trọng? | `GPh0.3t0-3`, `GPh0.3t4-7`, `GPh0.3t8-11`, `GPh0.3` |
| **A5** | Chia mềm có hơn đếm cứng? | `Gh0.3`, `G2h0.3` |
| **A6** | Khoanh vùng có hơn thay hẳn, với cùng flow đoán được? | `GPh0.3`, `OPh0.3`, `OPh0.3@0.5` |

**Dự đoán cần kiểm chứng:**

- A2: `r2` có thể tốt hơn `r1`, vì flow đoán được còn lệch khoảng 1 patch.
- A4: các bước đầu có thể quan trọng nhất, vì bố cục được quyết định sớm. Nếu đúng thì chỉ cần khoanh vùng vài bước đầu, chạy nhanh hơn.

**Nộp:** mỗi mã một bảng số, một biểu đồ, và ảnh của 5 áo cố định cho mọi nhánh: `14387_00 00335_00 05636_00 10663_00 14459_00`. Hai áo đầu tốt lên với cấu hình hiện tại, ba áo sau xấu đi.

## 8. Gói B: cải thiện mạng warp

**Câu hỏi chung:** đoán flow tốt hơn thì ảnh có tốt hơn không, và lấp được bao nhiêu khoảng cách từ −3,4% tới mức trần −4,2%?

```bash
python scripts/s3_train.py --epochs 120 --out weights/B1.pt      # in ra độ lệch px trên áo validation
python scripts/s2_oracle.py --arms O0 GPh0.3 --warp weights/B1.pt --list results/eval74.json \
  --batch 12 --resident 25 --steps 12 --out results/B1
```

Code: `flow_vton/warpnet.py` (mạng), `scripts/s3_train.py` (train).

| Mã | Việc | Cần sửa |
| --- | --- | --- |
| **B1** | **Mạng tự báo độ tin cậy.** Chỗ không chắc thì trả lại attention gốc. Nhắm tới các áo xấu đi như `05636_00` (+44%) | Thêm một đầu ra độ tin cậy, nhân vào `c(i)` |
| **B2** | **Chỉ đoán affine** (6 số) thay cho lưới 16 × 12 điểm | Lớp đầu ra |
| **B3** | **Bỏ từng đầu vào:** DensePose, mặt nạ áo | Cho kênh đó bằng 0, train lại |
| **B4** | **Lượng dữ liệu:** 25%, 50%, 100% số cặp | Tuỳ chọn `--limit` có sẵn |
| **B5** | **Áo trơn:** thêm điểm khớp từ DINOv2 hoặc DINOv3, vì SIFT gần như không khớp được áo trơn | `flow_vton/match.py`, `s3_matches.py` |
| **B6** | **Mạng warp có sẵn** (GP-VTON hoặc D4-VTON) thay cho mạng của mình | Kiểm tra giấy phép và **dữ liệu train** trước |

- Tập train có 10.647 cặp, nhưng chỉ khoảng 3.370 cặp có từ 15 điểm khớp để dạy mạng.
- **Lưu ý B6:** tập validation của mình tách từ tập train của VITON-HD, nên mạng có sẵn có thể đã học đúng các áo đó. Nếu vậy phải ghi rõ là so sánh không công bằng.
- Chạy B1 trước. Báo cả độ lệch px lẫn LPIPS của ảnh, vì hai số này có thể không đi cùng nhau.

**Đạt:** LPIPS tốt hơn `GPh0.3` hiện tại, khoảng tin cậy không chứa 0, hoặc số áo xấu đi quá 5% giảm rõ.

## 9. Gói C: kết quả có đáng tin không

| Mã | Câu hỏi | Cách chạy |
| --- | --- | --- |
| **C1** | Đổi nhiễu ban đầu thì sao? | `O0 GPh0.3` với `--seed 7`, `--seed 77`, mỗi seed một `--out` |
| **C2** | Chạy đủ 28 bước thì sao? | `O0 GPh0.3 --steps 28` trên `eval74` |
| **C3** | Flow sai có hại không, trên đủ 74 áo? | `O0 G4h0.3 G3-24h0.3` |
| **C4** | Vì sao flow lệch 16 px lại tốt hơn flow chuẩn? | Xem mô tả bên dưới |
| **C5** | Người xem có thấy khác không? | Khảo sát mù, xem mô tả bên dưới |
| **C6** | Ảnh lớn 1024 × 768 | Cần sửa `data.py` và `GRID`; đo bộ nhớ trước |

**C4.** Hiện `G3-16` (−5,6%) nhỉnh hơn `Gh0.3` (−4,2%), nhưng chênh lệch chưa chắc chắn. Độ lệch được tạo cố định theo từng áo, nên có thể chỉ là may mắn. Hãy tạo độ lệch với 3 seed khác nhau (trong hàm `flow_for`) và so với `Gh0.3r2`. Nếu vẫn hơn thì tìm lý do.

**C5.** 50 áo đúng áo lấy ngẫu nhiên từ `paired500` và 50 cặp đổi áo từ `unpaired500`. Mỗi câu đưa ảnh áo và hai ảnh kết quả, **đảo thứ tự ngẫu nhiên, giấu tên**. Hỏi: "Ảnh nào giữ hình in và hoạ tiết đúng hơn?", có lựa chọn "như nhau". Cần ít nhất 10 người ngoài nhóm.

**Nộp:** bảng số cho C1–C4 và C6. Với C5: tỉ lệ chọn kèm khoảng tin cậy, tính theo từng áo chứ không gộp mọi câu trả lời.

## 10. Gói D: so sánh và độ mới

### D1. Khảo sát bài báo (làm trước, không cần GPU)

Tìm bài thử đồ hoặc sinh ảnh có dùng flow, warp hoặc điểm khớp để **giới hạn attention khi sinh ảnh**. Bắt đầu từ các bài đã biết:

| Bài | Đã làm gì | Khác mình ở đâu |
| --- | --- | --- |
| [Leffa](https://arxiv.org/abs/2412.08486) | Attention → flow, dùng làm loss lúc train | Ngược chiều |
| [SIFT-VTON](https://arxiv.org/abs/2605.01296) | Đếm điểm khớp theo patch, dạy attention | Chỉ lúc train |
| [FIA-VTON](https://arxiv.org/abs/2412.11435) | Đưa flow vào cross-attention làm đặc trưng | Attention vẫn do model tự tính |
| [CORAL](https://arxiv.org/abs/2602.17636) | Dạy attention bằng điểm khớp | Không can thiệp lúc sinh ảnh |
| [DAFlow](https://arxiv.org/abs/2207.09161) | Lấy đặc trưng áo bằng nhiều flow | Không phải diffusion |
| [QWERTY](https://arxiv.org/abs/2607.01869) | Dùng flow can thiệp attention của DiT, không train | Cho video |

**Nộp:** bảng mỗi bài một dòng, gồm link, phần giống, phần khác, số liệu, có code không. Kết luận rõ: phần "khoanh vùng theo head bằng flow đoán được, không train lại model" đã có ai làm chưa.

**Không được viết** "lần đầu dùng flow điều khiển attention", vì QWERTY đã làm cho video.

### D2. So trên cùng model nền

| Nhánh | Nội dung |
| --- | --- |
| W | Warp ảnh áo bằng cùng flow rồi đưa vào làm điều kiện. Đây là cách quen thuộc nhất, **bắt buộc phải so** |
| Loss kiểu Leffa hoặc CORAL | Dạy attention trên cùng model. Cần train, chờ gói E |

Thử W không train trước: thay ảnh áo bằng ảnh áo đã warp. Model chưa từng thấy đầu vào này nên thua cũng chưa kết luận được. So sánh công bằng cần train ngắn, làm cùng gói E.

### D3. So với phương pháp công bố

CatVTON, IDM-VTON, Leffa, OOTDiffusion, và bài mới hơn nếu có code. Ghi rõ phiên bản trọng số, độ phân giải, số bước.

- Trọng số công bố thường đã train trên tập train của VITON-HD, nên **chỉ so trên tập test**, và chỉ chạy một lần khi cấu hình của mình đã khoá.
- Trước lúc đó chỉ cài đặt và chạy thử vài ảnh cho thông.

## 11. Gói E: train LoRA cùng khoanh vùng (chờ duyệt)

**Chỉ bắt đầu khi** kết quả 500 cặp cho thấy LPIPS phần đúng áo giảm rõ, và phần đổi áo không giữ hoạ tiết kém hơn gốc.

**Câu hỏi:** nếu model được train khi attention đã bị khoanh vùng, lợi ích có tăng không, và chữ có tốt lên không?

| Nhánh | Nội dung |
| --- | --- |
| R0+ | Train tiếp, attention gốc (mốc so sánh) |
| **F** | Train tiếp với khoanh vùng theo flow đoán được |
| W | Train tiếp, thêm ảnh áo đã warp làm điều kiện |
| T | Như F, nhưng **thay hẳn** attention. Để biết cách ban đầu có cứu được bằng train không |

- Mọi nhánh cùng checkpoint, cùng số bước, cùng dữ liệu, cùng seed.
- Mạng warp đóng băng. Code train cũ ở repo `Jepa-VTON`; phần khoanh vùng phải viết thêm cho lúc train.
- Lần trước dùng RTX 4090 **48 GB**. Đo tốc độ và bộ nhớ của 100 bước rồi mới xin duyệt chi phí.

**Đạt:** F hơn R0+ và không kém W trên `paired500`.

## 12. Gói F: mở rộng

| Mã | Câu hỏi | Ghi chú |
| --- | --- | --- |
| **F1** | Có dùng được cho model khác không? | Thử một model thử đồ có sẵn như CatVTON. Phải chấm điểm head lại bằng cách của `s2_probe.py`. Đây là thử nghiệm mở rộng **giá trị nhất** cho bài báo |
| **F2** | Quần, váy (DressCode) thì sao? | Cần xin quyền dữ liệu. Phải train lại mạng warp |
| **F3** | Ảnh đời thường, dáng khó | Đánh giá bằng mắt và SIFT, vì không có ảnh đáp án |
| **F4** | Sửa nét chữ | Khoanh vùng không làm được việc này. Hướng thử: tăng độ phân giải vùng có chữ, hoặc đưa chi tiết ảnh áo mịn hơn một patch vào model |

## 13. Nộp kết quả

Mỗi mã việc một file `docs/ket-qua/<mã>.md`, đưa lên git, theo mẫu:

```markdown
# A2: vùng nhìn rộng bao nhiêu
- Người làm, ngày, máy:
- Lệnh đã chạy (chép nguyên văn):
- Sửa code gì (file, lý do), hoặc "không sửa":
- LPIPS của O0 trên máy này (phải khoảng 0,2694 với eval74, 12 bước, seed mặc định):

| Nhánh | LPIPS vùng áo | So với O0 (95%) | Chữ so với O0 (95%) | Áo tốt hơn |
| --- | --- | --- | --- | --- |

- Kết luận trong 1–2 câu:
- Điều bất ngờ hoặc chưa chắc:
```

`scores.json` và ảnh trong `results/<mã>/` không đưa lên git: gửi link thư mục dùng chung, ghi link vào file trên. **Chép kết quả về trước khi xoá máy thuê.**

### Lỗi dễ gặp

| Hiện tượng | Cách xử lý |
| --- | --- |
| Hết bộ nhớ GPU | Giảm `--batch` xuống 8 hoặc 4 |
| Số của `O0` không khớp | Kiểm tra `--steps`, `--seed`, phiên bản thư viện |
| Kết quả không đổi sau khi sửa code | Ảnh cũ được giữ lại. Đổi `--out` |
| FLUX tải rất chậm | Thử máy thuê khác có mạng nhanh hơn |
| Chỉ dùng được GPU nhỏ | Dùng `--resident 0 --batch 2`: chạy được với 4 GB nhưng mất khoảng 150 giây mỗi ảnh |

## 14. Thứ tự và mốc quyết định

```mermaid
flowchart TD
    K["Kết quả 500 cặp"] --> Q{"Còn lợi ích?"}
    A["Gói A"] --> C["Khoá cấu hình"]
    B["Gói B"] --> C
    D1["D1: khảo sát"] --> V{"Còn mới?"}
    C --> X["Xác nhận một lần trên confirm.json"]
    Q -->|có| E["Gói E: train"]
    Q -->|không| S["Họp lại, xem có dừng"]
    V -->|không| S
    X --> T["Tập test + D3"]
    E --> T
```

1. **Ngay bây giờ:** A1, A2, B1, C1, D1.
2. **Khi có kết quả 500 cặp:** trưởng nhóm quyết định gói E.
3. **Khi A và B xong:** chọn một cấu hình, chạy `confirm.json` đúng một lần.
4. **Cuối cùng:** chạy tập test và so với phương pháp công bố.
