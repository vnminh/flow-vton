# Hướng đi: dùng flow để định hướng attention trong thử đồ

Tài liệu này giải thích **làm gì, vì sao, hoạt động ra sao và bằng chứng đến đâu**. Muốn chạy thử nghiệm thì đọc [bản giao việc](../ke-hoach-flow-attention.md). Số liệu cập nhật ngày 27/12/2026.

## 1. Bài toán

Đầu vào là ảnh một chiếc áo và ảnh một người. Đầu ra là ảnh người đó mặc chiếc áo ấy.

Model hiện nay vẽ người và vải rất thật, nhưng hay sai **chi tiết của áo**:

1. **Sai vị trí:** hình in bị lệch, dải hoạ tiết bị mất hoặc nằm nhầm chỗ.
2. **Sai nét:** chữ nhỏ bị méo, hoa văn mảnh bị nhoè.

Hướng của mình nhắm vào lỗi thứ nhất.

## 2. Hai khái niệm cần biết

### Attention: model đang nhìn vào đâu

Model chia ảnh thành các ô 16 × 16 pixel, gọi là **patch**. Ảnh 512 × 384 có 32 × 24 = 768 patch.

Khi vẽ một patch trên người, model nhìn sang các patch khác để lấy thông tin. **Attention** là bảng điểm cho biết nó nhìn mỗi patch bao nhiêu, tổng bằng 1. Muốn vẽ đúng logo ở ngực thì patch ngực phải nhìn đúng chỗ có logo trên ảnh áo.

Model không có một mà có **600 bảng attention** chạy cùng nhau, gọi là 600 **head** (25 block × 24). Mỗi head làm một việc: có head tìm vị trí tương ứng, có head lo màu, ánh sáng hay hình dáng.

### Flow: điểm này trên người ứng với điểm nào trên áo

**Flow** cho mỗi pixel trên người một toạ độ trên ảnh áo. Ví dụ pixel (200, 180) ở ngực ứng với điểm (190, 140) trên ảnh áo.

Có flow là biết model **nên nhìn vào đâu**.

## 3. Ý tưởng: đi ngược chiều Leffa

[Leffa](https://arxiv.org/abs/2412.08486) lấy attention của model, đổi thành flow, rồi dùng flow đó làm loss khi train. Tức là **attention → flow**, và chỉ tác động lúc train.

Mình đi ngược lại: **flow → attention**. Một mạng riêng đoán flow, rồi flow tác động thẳng lên attention **lúc sinh ảnh**.

| | Leffa | Hướng này |
| --- | --- | --- |
| Chiều | Attention → flow | **Flow → attention** |
| Tác động khi nào | Lúc train | Lúc sinh ảnh |
| Phải train lại model lớn | Có | Không, chỉ train một mạng nhỏ |
| Ai quyết định vị trí | Model lớn, được loss nhắc | Mạng warp riêng |

Lý do thử hướng này: ở thí nghiệm trước, dạy attention bằng loss làm vị trí khớp đúng hơn (74% lên 81%) nhưng ảnh gần như không đổi.

## 4. Cách hoạt động

```mermaid
flowchart TD
    subgraph W["Mạng warp (3,5 triệu tham số)"]
        I["Ảnh áo + mặt nạ áo<br/>Người đã che áo + DensePose"] --> F["Flow"]
    end
    F --> S["Bước 1: đổi flow thành tỉ lệ pixel"]
    S --> N["Bước 2: chọn vùng áo được nhìn"]
    N --> G["Bước 3: khoanh vùng 58 head"]
    subgraph M["FLUX.2 klein 4B + LoRA R0 (đóng băng)"]
        G --> O["Ảnh người mặc áo"]
    end
```

### Bước 1: từ flow ra tỉ lệ pixel

Mỗi patch người có 256 pixel. Flow đưa từng pixel sang ảnh áo, rồi ta đếm xem bao nhiêu phần rơi vào mỗi patch áo.

**Ví dụ:** trong 256 pixel của một patch ngực, 128 pixel rơi vào patch áo X, 64 pixel vào patch Y, 64 pixel không có điểm tương ứng vì bị tóc che.

- Tỉ lệ cho X là 0,5 và cho Y là 0,25.
- **Độ phủ** `c` = 0,5 + 0,25 = 0,75. Đây là phần của patch mà flow có câu trả lời.

Công thức: `A(i, j) = (1/256) · Σ_p w_j(f(p))` và `c(i) = Σ_j A(i, j)`, với `f(p)` là điểm áo ứng với pixel `p`.

Code dùng **chia mềm**: mỗi pixel chia điểm cho 4 patch áo gần nhất theo khoảng cách, thay vì dồn hết vào một patch. Nhờ vậy vị trí nằm giữa hai patch không bị làm tròn.

### Bước 2: chọn vùng được nhìn

Vùng `N(i)` gồm mọi patch áo có tỉ lệ lớn hơn 0, **nới thêm 1 patch** mỗi phía để bù cho sai số của flow.

### Bước 3: khoanh vùng

Với mỗi head được chọn:

1. Giữ điểm của các patch áo trong vùng, xoá điểm của các patch áo ngoài vùng.
2. Nhân phần còn lại lên để **tổng điểm dành cho áo không đổi**.
3. Trộn với attention gốc theo độ phủ `c`. Chỗ flow không có câu trả lời thì model tự nhìn như cũ.

`a_mới(i, j) = a(i, j) + α · c(i) · ( m(i) · k(i, j) / Σ_j k(i, j) − a(i, j) )`

Trong đó `a` là attention gốc, `m(i)` là tổng điểm dành cho áo, `k` là điểm sau khi xoá phần ngoài vùng, `α` là độ mạnh (hiện bằng 1).

**Ví dụ:** một head dành tổng 0,40 cho áo, độ phủ `c` = 0,75.

| Patch áo | Trong vùng? | Gốc | Sau khi xoá và nhân | Kết quả (75% mới + 25% gốc) |
| --- | --- | --- | --- | --- |
| X | Có | 0,10 | 0,133 | 0,125 |
| Y | Có | 0,15 | 0,200 | 0,1875 |
| Z | Có | 0,05 | 0,067 | 0,0625 |
| T | Không | 0,10 | 0 | 0,025 |
| **Tổng** | | **0,40** | **0,40** | **0,40** |

Head vẫn nhìn Y nhiều nhất như trước. Nó chỉ bớt nhìn T, chỗ mà flow cho là sai. Phần nhìn vào người, nền và câu lệnh hoàn toàn không đổi.

### Vì sao chỉ 58 head

Đa số head không làm việc tìm vị trí, nên ép chúng nhìn một chỗ sẽ làm hỏng việc khác.

Ta chấm điểm từng head trên 8 áo chỉnh: bao nhiêu phần attention áo của nó nằm trong 1,5 patch quanh điểm đúng. Có **58/600 head** đạt từ 30% trở lên, chủ yếu ở block 14 đến 20. Chỉ các head này bị khoanh vùng.

## 5. Vì sao khoanh vùng mà không thay hẳn

Ý ban đầu là dùng thẳng bảng tỉ lệ pixel làm attention. Đã thử, và **chữ bị vỡ**: độ đúng của chữ trên áo chỉnh giảm từ 0,565 xuống 0.

Để tìm nguyên nhân, mình cho mọi head nhận attention **trung bình của chính model**, không dùng flow. Chữ vẫn vỡ (0,542 xuống 0,222). Vậy lỗi không nằm ở flow.

**Nguyên nhân:** flow chỉ tạo ra một bảng, nên thay hẳn là bắt mọi head nhìn giống hệt nhau. Sự khác nhau giữa các head trong cùng một vùng chính là thứ model dùng để vẽ nét nhỏ.

Khoanh vùng giữ được sự khác nhau đó: **flow quyết định nhìn ở đâu, model tự quyết định nhìn thế nào.**

Kết luận này chỉ đúng với model **chưa train lại**. Nếu train cùng attention mới thì kết quả có thể khác (nhánh T của gói E).

## 6. Mạng warp

### Lấy đáp án để dạy ở đâu

Tập train có ảnh áo và ảnh người mặc đúng áo đó. Dùng **SIFT**, một thuật toán tìm các điểm giống nhau giữa hai ảnh, ta được các cặp điểm tương ứng. Các cặp không nhất quán với hàng xóm bị loại.

Trong 10.647 cặp train, khoảng 3.370 cặp có từ 15 điểm khớp trở lên và được dùng: 3.035 để train, 337 để chọn checkpoint. Áo trơn hầu như không có điểm khớp nên ít được học.

### Mạng và cách train

| Mục | Nội dung |
| --- | --- |
| Đầu vào | Ảnh áo, mặt nạ áo, ảnh người **đã che áo**, DensePose; thu về 256 × 192 |
| Cấu trúc | Hai bộ mã hoá CNN, một cho người và một cho áo, rồi 4 lớp transformer trộn thông tin |
| Đầu ra | Toạ độ trên áo tại lưới 16 × 12 điểm, nội suy ra từng pixel |
| Loss | Sai số toạ độ tại các điểm khớp (giảm ảnh hưởng của điểm sai xa) + phạt uốn cong |
| Tăng cường dữ liệu | Lật ngang, dịch, xoay, phóng to thu nhỏ áo, đổi màu |
| Thời gian | 120 vòng, khoảng 8 phút trên RTX 4090 |

Mạng **không bao giờ thấy ảnh người mặc áo đáp án** ở đầu vào, nên dùng được khi đổi sang áo bất kỳ.

### Độ chính xác

| Nhóm áo validation | Độ lệch trung vị | Đoán đơn giản từ khung xương |
| --- | --- | --- |
| Có chữ | 13,7 px | khoảng 18–20 px |
| Hoạ tiết | 15,6 px | khoảng 26–29 px |
| Trơn (chỉ 6 áo) | 17,2 px | khoảng 30 px |

Lệch khoảng 1 patch. Mục 7 cho thấy mức này là đủ dùng.

## 7. Bằng chứng

### Mặc lại đúng áo: 74 áo có chữ hoặc hoạ tiết

LPIPS đo độ khác so với ảnh thật trong vùng áo, **càng thấp càng tốt**. "Flow đáp án" được khớp từ ảnh thật nên chỉ là mức trần, không dùng được thực tế.

| Khoanh vùng theo | LPIPS so với gốc (khoảng tin cậy 95%) | Trả lời câu hỏi |
| --- | --- | --- |
| **Flow đoán được** | **−3,4%** (−5,9 đến −1,0) | Phương pháp có ích không: **có** |
| Flow đáp án | −4,2% (−6,3 đến −2,5) | Mức trần là bao nhiêu |
| Chỗ model tự nhìn, không flow | −0,4% (−1,7 đến +1,1) | Có phải chỉ do thu hẹp vùng nhìn: **không** |
| Flow đáp án lệch 16 px | −5,6% (−8,4 đến −3,2) | Sai 1 patch có sao không: **không** |
| Flow đáp án lệch 32 px | −1,2% (−4,2 đến +1,7) | Sai 2 patch: **hết tác dụng rõ** |
| Flow đáp án dạng affine | −4,2% (−6,3 đến −2,4) | Có cần uốn cong không: **chưa thấy cần** |

Flow của áo khác làm LPIPS **xấu đi 13%** (30 áo). Vậy vị trí đúng thật sự quan trọng.

### Đổi áo: 500 người chọn ngẫu nhiên

Không có ảnh đáp án, nên đếm số điểm khớp SIFT giữa ảnh áo và ảnh sinh. **Càng nhiều thì hoạ tiết càng được giữ.**

| Thước đo | So với gốc (khoảng tin cậy 95%) |
| --- | --- |
| Số điểm khớp, cả 500 cặp | **+17,7%** (+8,6 đến +27,4) |
| Số điểm khớp, 61 áo nhiều hoạ tiết | **+15,8%** (+6,6 đến +25,1) |
| Độ giống áo theo DINOv2 | +0,8% (+0,3 đến +1,3) |
| FID (thấp hơn là thật hơn) | 22,65 → 22,75, gần như không đổi |

**Lưu ý:** mạng warp được dạy bằng điểm khớp SIFT, nên thước đo này hơi có lợi cho mình. Cần khảo sát người xem để xác nhận.

### Đúng áo: cùng 500 người ngẫu nhiên

| Thước đo, đúng áo, 500 người | So với gốc (khoảng tin cậy 95%) |
| --- | --- |
| LPIPS vùng áo, tất cả | **−1,0%** (−1,7 đến −0,3), 60% số áo tốt hơn |
| LPIPS vùng áo, 67 áo nhiều hoạ tiết | **−2,6%** (−4,9 đến −0,2), 70% số áo tốt hơn |
| Số điểm khớp SIFT, tất cả | +23,2% (+12,6 đến +35,1) |
| FID | 17,92 → 18,02, gần như không đổi |

LPIPS thay đổi quá 5%: 72 áo tốt lên, 46 áo xấu đi.

Trên áo bất kỳ, lợi ích là thật nhưng **nhỏ**: dưới ngưỡng 2% đặt ra lúc đầu. Nó tập trung ở áo nhiều hoạ tiết.

## 8. Làm được gì và chưa làm được gì

**Làm được:**
- Đưa hình in và mảng hoạ tiết về đúng chỗ.
- Giữ lại chi tiết lớn mà bản gốc bỏ mất, ví dụ dải sọc ở gấu hay cổ chữ V.

**Chưa làm được:**
- **Không sửa nét chữ.** Độ đúng của chữ gần như không đổi (+0,005). Khoanh vùng chỉ chọn patch, không thêm chi tiết nhỏ hơn 16 px.
- **Không giúp áo trơn.** 386/500 áo đổi gần như không có điểm khớp để cải thiện.
- **Mức cải thiện điển hình nhỏ.** Trung vị khoảng 1,5% LPIPS; trung bình được kéo lên bởi một số áo sửa rất nhiều.
- **Có thể làm hỏng khi flow sai.** Ví dụ áo "SHE RUNS THE CITY" chụp nghiêng bị vỡ chữ, trong khi bản gốc đọc được. Vì vậy mạng warp cần biết khi nào mình không chắc (việc B1).

## 9. Điểm mới và cách viết cho đúng

**Có thể nhận là của mình** (sau khi khảo sát D1 xác nhận):
- Dùng flow đoán được để khoanh vùng attention người → áo ngay lúc sinh ảnh, không train lại model lớn.
- Chỉ tác động lên các head tìm vị trí, chọn bằng phép đo.
- Độ phủ `c` có sẵn từ cách đếm pixel, dùng để tự trả lại quyền cho model.
- Phân tích vì sao thay hẳn attention thì hỏng, và flow được phép sai bao nhiêu.

**Không được nói:**
- "Lần đầu dùng flow điều khiển attention". [QWERTY](https://arxiv.org/abs/2607.01869) đã làm cho video.
- "Lần đầu đếm điểm khớp theo patch". [SIFT-VTON](https://arxiv.org/abs/2605.01296) đã làm để dạy attention lúc train.
- "Uốn cong mượt giúp ảnh tốt hơn". Affine đang cho kết quả ngang bằng.
- "Cải thiện chữ". Số liệu chưa ủng hộ.

## 10. Bản đồ code

| File | Nhiệm vụ |
| --- | --- |
| `flow_vton/attention.py` | Bước 1: flow → tỉ lệ pixel và độ phủ |
| `flow_vton/model.py` | Bước 2 và 3: chạy FLUX, can thiệp attention theo từng head |
| `flow_vton/warpnet.py` | Mạng warp |
| `flow_vton/match.py`, `warp.py`, `teacher.py` | Tìm điểm khớp và tạo flow đáp án |
| `flow_vton/data.py` | Đọc dữ liệu, chia train và validation |
| `scripts/s1_*.py` | Tạo điểm khớp cho áo validation, chọn áo đánh giá |
| `scripts/s2_probe.py` | Chấm điểm từng head |
| `scripts/s2_oracle.py` | **Sinh ảnh cho mọi nhánh** |
| `scripts/s2_score.py`, `s4_score.py` | Chấm điểm ảnh |
| `scripts/s3_matches.py`, `s3_train.py` | Tạo dữ liệu và train mạng warp |
| `tests/test_model.py` | So phần can thiệp attention với cách tính trực tiếp |
