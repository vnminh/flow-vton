# Hướng đi: dùng flow để khoanh vùng attention trong thử đồ

Tài liệu này giải thích ý tưởng, cách cài đặt và công thức. Cách chạy: [FromIDM-plan.md](../FromIDM-plan.md). Kết quả bước xác nhận: [confirm-plan.md](../confirm-plan.md).

## 1. Ý tưởng

**Bài toán.** Cho ảnh áo và ảnh người đã che vùng áo, vẽ người đó mặc chiếc áo. Model hiện nay hay đặt hình in và hoạ tiết sai chỗ.

**Attention** cho biết khi vẽ một ô trên người (patch, 16 × 16 pixel), model nhìn vào mỗi ô trên ảnh áo bao nhiêu. **Flow** cho biết mỗi điểm trên người ứng với điểm nào trên ảnh áo.

[Leffa](https://arxiv.org/abs/2412.08486) đổi attention thành flow rồi dùng làm loss khi train. Ta đi ngược lại: một mạng nhỏ đoán flow, rồi flow **giới hạn vùng áo mà attention được nhìn**, ngay lúc sinh ảnh.

| | Leffa | Hướng này |
| --- | --- | --- |
| Chiều | Attention → flow | **Flow → attention** |
| Tác động lúc nào | Lúc train | Lúc sinh ảnh, và lúc train ở bước B4 |
| Cần train lại model lớn | Có | Không bắt buộc |

```mermaid
flowchart LR
    I["Áo + mặt nạ áo<br/>Người đã che áo + DensePose"] --> W["Mạng warp"]
    W -->|"flow f"| S["Tỉ lệ pixel A<br/>độ phủ c"]
    S --> R["Vùng được nhìn w"]
    R --> G["Khoanh vùng các head<br/>đã nhìn đúng chỗ"]
    I --> M["FLUX.2 klein 4B"]
    G --> M
    M --> O["Ảnh kết quả"]
```

## 2. Công thức

Ký hiệu: `i` là patch trên người, `j` là patch trên áo, `a(i, j)` là attention gốc của một head sau softmax.

### Bước 1. Đoán flow

Mạng warp (3,5 triệu tham số) nhận ảnh áo, mặt nạ áo, ảnh người đã che áo và DensePose, đều ở 256 × 192. Nó trả ra lưới 16 × 12 điểm, nội suy thành flow `f(p)`: điểm trên áo ứng với điểm `p` trên người.

Mạng học từ các điểm khớp SIFT `(p, q)` giữa ảnh áo và ảnh người thật:

$$L_{warp} = \frac{1}{16}\,\text{mean}\!\left(\frac{e}{1 + e/32}\right) + 3\,L_{bend}, \qquad e = \lVert f(p) - q \rVert \text{ (pixel ở 512 × 384)}$$

- Dạng phân số làm điểm khớp sai quá xa bớt ảnh hưởng.
- `L_bend` phạt độ cong của lưới để flow trơn.

### Bước 2. Tỉ lệ pixel và độ phủ

Với `P_i` là các điểm trong patch người `i`:

$$A(i,j) = \frac{1}{|P_i|}\sum_{p \in P_i} v(p)\; b_j\big(f(p)\big), \qquad c(i) = \sum_j A(i,j)$$

- `v(p)` = 1 nếu `p` nằm trong vùng cần vẽ và `f(p)` rơi lên áo, ngược lại bằng 0.
- `b_j` là **chia mềm**: một điểm chia trọng số cho 4 patch áo gần nhất.
- `c(i)` là **độ phủ**: phần của patch mà flow có câu trả lời. Độ phủ cao không có nghĩa là flow đúng.

Ví dụ: một nửa patch rơi vào ô X, một phần tư vào ô Y, phần còn lại bị tóc che. Khi đó `A` = 0,5 và 0,25, còn `c` = 0,75.

### Bước 3. Vùng được nhìn

| Dùng ở | Công thức | Ghi chú |
| --- | --- | --- |
| B3, B5, B6 | `w(i, j) = 1` nếu `A(i, j) > 0`, ngược lại 0 | Vùng cứng. Có thể nới thêm `r` patch, hiện `r = 0` |
| B4 | `w(i, j) = (A + ε) / (A + τ)`, với `ε = 0,001`, `τ = 0,05` | Vùng mềm, để đạo hàm đi ngược về mạng warp |

### Bước 4. Khoanh vùng

$$m(i) = \sum_{j \in \text{áo}} a(i,j), \qquad a_{vùng}(i,j) = m(i)\,\frac{a(i,j)\,w(i,j)}{\sum_{j'} a(i,j')\,w(i,j')}$$

$$a_{mới}(i,j) = c(i)\;a_{vùng}(i,j) + \big(1 - c(i)\big)\,a(i,j)$$

- Trong vùng, head **vẫn giữ cách nhìn riêng**. Flow chỉ quyết định ô nào được giữ, không quyết định điểm số.
- Tổng phần dành cho áo `m(i)` không đổi. Phần nhìn vào người, nền, câu lệnh cũng không đổi.
- Chỗ flow không có câu trả lời (`c` = 0) thì attention giữ nguyên.

**Ví dụ** với `m` = 0,40 và `c` = 0,75:

| Patch áo | Trong vùng? | Gốc | Sau khi khoanh | Kết quả |
| --- | --- | --- | --- | --- |
| X | Có | 0,10 | 0,133 | 0,125 |
| Y | Có | 0,15 | 0,200 | 0,1875 |
| Z | Có | 0,05 | 0,067 | 0,0625 |
| T | Không | 0,10 | 0 | 0,025 |
| **Tổng** | | **0,40** | **0,40** | **0,40** |

### Bước 5. Chọn head

FLUX có 25 block × 24 = 600 head, phần lớn không làm việc tìm vị trí. Với mỗi head, đo phần attention áo nằm trong 24 pixel (ở cỡ 512 × 384) quanh điểm khớp `q`:

$$\text{điểm}(h) = \text{trung bình}_i\; \frac{\sum_{j:\,\lVert j - q_i\rVert \le 24} a_h(i,j)}{\sum_{j \in \text{áo}} a_h(i,j)}$$

Chỉ khoanh các head có điểm từ **0,3**. Bước này dùng 16 cặp train mà mạng warp chưa học.

### Bước 6. Loss khi train

Với ảnh thật `x_0`, nhiễu `n`, thời điểm `t`, điều kiện `y`:

$$L_{gen} = \big\lVert\, v_\theta\big((1-t)\,x_0 + t\,n,\; t,\; y\big) - (n - x_0) \big\rVert^2$$

$$\text{B1: } L = L_{gen} \qquad\qquad \text{B4: } L = L_{gen} + 0{,}1\,L_{warp}$$

Ở B4, `L_gen` đi qua `w` để dạy cả mạng warp. `L_warp` giữ cho flow không trôi khỏi điểm khớp thật.

## 3. Cài đặt

**Thứ tự token:** `[câu lệnh 64 | người đang vẽ | người đã che áo | DensePose | áo]`. Ở 1024 × 768 mỗi ảnh có 64 × 48 = 3.072 token.

**Base chỉ train attention** (1,13 tỉ tham số: Q, K, V và lớp ra). Các block đơn của FLUX gộp Q, K, V với MLP trong một ma trận, nên code tách ma trận đó làm hai và đóng băng phần MLP.

**Tính khoanh vùng không cần lưu bảng attention.** Nhân `w` rồi chuẩn hoá lại tương đương với cộng `log w` vào điểm trước softmax, chỉ tính trên token áo. Vì vậy mỗi head được khoanh chỉ cần thêm 3 lần gọi attention chuẩn:

```text
own  = attention(q, k, v chỉ giữ phần áo)      phần áo đang đóng góp
mass = attention(q, k, 1 ở token áo)           m(i)
near = attention(q, k_áo, v_áo, mask = log w)  attention trong vùng
out  = out + c · (mass · near − own)
```

**Guidance:** khi train, 10% số mẫu bị bỏ ảnh áo. Khi sinh ảnh, kết quả = không áo + `cfg` × (có áo − không áo). Chỉ khoanh vùng ở nửa có áo.

| File | Nhiệm vụ |
| --- | --- |
| `flow_vton/data.py` | Chia dữ liệu, đọc ảnh, tăng cường dữ liệu |
| `flow_vton/match.py` | Điểm khớp SIFT |
| `flow_vton/warpnet.py` | Mạng warp và loss (bước 1) |
| `flow_vton/flow.py` | Flow → `A`, `c`, `w` (bước 2, 3) |
| `flow_vton/gate.py` | Khoanh vùng, chấm điểm head (bước 4, 5). Dùng chung cho mọi model |
| `flow_vton/flux.py` | FLUX: tách ma trận, nạp và lưu trọng số, sinh ảnh |
| `flow_vton/cli.py` | Phần chung của các lệnh sinh ảnh |
| `steps/*.py` | Từng việc: `prepare`, `train`, `matches`, `train_warp`, `probe`, `generate`, `baselines`, `evaluate`, `view` |
| `run/*.sh` | Từng bước B0–B6 của kế hoạch |
| `tests/` | So khoanh vùng với cách tính trực tiếp, nạp lại trọng số, đường đi của đạo hàm |

## 4. Cách viết cho đúng trong bài báo

**Có thể nhận:** dùng flow đoán được để khoanh vùng attention người → áo khi thử đồ; chỉ tác động lên các head tìm vị trí, chọn bằng phép đo; dùng độ phủ để trả quyền lại cho model.

**Không được nói:**
- "Lần đầu dùng flow điều khiển attention": [QWERTY](https://arxiv.org/abs/2607.01869) đã làm cho video.
- "Lần đầu đếm điểm khớp theo patch": [SIFT-VTON](https://arxiv.org/abs/2605.01296) đã làm để dạy attention lúc train.
- "Uốn cong mượt giúp ảnh tốt hơn": ở bước xác nhận, flow affine cho kết quả ngang bằng.
