> Nhật ký: kế hoạch ban đầu và mọi kết quả đến 27/12/2026. Bản giao việc hiện tại: [ke-hoach-flow-attention.md](../ke-hoach-flow-attention.md).

# Kế hoạch: dùng trường warping để tạo attention cho thử đồ

- **Ngày lập:** 26/12/2026
- **Trạng thái:** Bước 0 và 1 đạt; Bước 2: **thay thẳng attention không đạt** trên R0 chưa train; **khoanh vùng đạt ngưỡng trên 74 áo**, flow sai làm hỏng ảnh, flow lệch 16 px vẫn có ích; **Bước 3 đạt: flow đoán được giảm LPIPS 3,4%**; chờ quyết định Bước 4
- **Câu hỏi:** nếu trường warping quyết định người nhìn vào đâu trên áo, thay cho attention của model, ảnh có giữ chữ và hoạ tiết tốt hơn không?

Số nào ghi (đề xuất) là lựa chọn ban đầu, chưa được kiểm chứng.

## 1. Phương án đã chốt

| Mục | Quyết định |
| --- | --- |
| Chiều | **Flow → attention**, ngược với Leffa (attention → flow) |
| Quy tắc | Điểm attention = phần trăm pixel của patch người rơi vào từng patch áo |
| Cách đếm | **Chia mềm** cho 4 patch áo gần nhất. Đếm cứng chỉ là nhánh so sánh |
| Pixel không có điểm tương ứng | Trả phần đó về cho attention gốc |
| Trường warping | B-spline. Không dùng ODE, vì lần thử trước không hơn (1,36 so với 1,31 px) |
| Flow mịn đưa thẳng vào token | **Chưa làm** |
| Model nền | FLUX.2 klein base 4B + LoRA R0 đã có, ảnh 512 × 384, patch 16 px |

## 2. Kiến trúc

```mermaid
flowchart LR
    G["Ảnh áo"] --> W["Mạng warp"]
    P["Người che áo + DensePose"] --> W
    W --> F["Flow mức pixel + vùng hợp lệ"]
    F --> S["Đếm phần trăm, chia mềm"]
    S --> A["Attention người → áo"]
    A --> D["FLUX: chỉ thay phần người → áo"]
    G --> D
    P --> D
    D --> O["Ảnh kết quả"]
```

Ở Bước 2 chưa có mạng warp. Flow khi đó được khớp sẵn từ ảnh người thật.

### Công thức

Pixel `p` thuộc patch người `i`, flow đưa nó tới điểm `f(p)` trên áo:

- `A(i, j) = (1/256) · Σ_p w_j(f(p))`, với `w_j` là trọng số song tuyến của patch áo `j`
- `c(i) = Σ_j A(i, j)`: phần pixel có điểm tương ứng, tự nó là độ tin cậy

FLUX tính softmax chung trên mọi token. Gọi `a` là attention gốc, `m(i)` là tổng attention gốc của patch `i` dành cho áo:

`a_mới(i, j) = m(i) · α · A(i, j) + (1 − α · c(i)) · a(i, j)`, chỉ với `j` thuộc áo

- Tổng attention dành cho áo giữ nguyên bằng `m(i)`. Phần nhìn vào người, nền và câu lệnh không đổi.
- `α = 0` là model gốc, `α = 1` là thay hoàn toàn ở chỗ có flow.

### Code lõi

```python
import torch


def flow_to_attention(coords, valid, garment_size, patch=16, soft=True):
    """Share of each person patch's pixels that land in each garment patch.

    coords: (H, W, 2) x, y on the garment image in pixels, pixel centres at integer + 0.5.
    valid:  (H, W) bool, False where the pixel has no counterpart.
    Returns attention (person patches, garment patches) and confidence (person patches,).
    """
    h, w = valid.shape
    gh, gw = garment_size[0] // patch, garment_size[1] // patch
    x, y = coords[..., 0], coords[..., 1]
    valid = valid & (x >= 0) & (y >= 0) & (x < garment_size[1]) & (y < garment_size[0])
    rows = torch.arange(h, device=x.device)[:, None] // patch
    cols = torch.arange(w, device=x.device)[None] // patch
    person = (rows * (w // patch) + cols)[valid]
    x, y = x[valid] / patch, y[valid] / patch
    att = torch.zeros((h // patch) * (w // patch), gh * gw, dtype=coords.dtype, device=x.device)

    def add(cx, cy, weight):
        cx, cy = cx.long().clamp(0, gw - 1), cy.long().clamp(0, gh - 1)
        return att.index_put((person, cy * gw + cx), weight, accumulate=True)

    if soft:
        x, y = x - .5, y - .5
        x0, y0 = x.detach().floor(), y.detach().floor()
        fx, fy = x - x0, y - y0
        for dx, wx in ((0, 1 - fx), (1, fx)):
            for dy, wy in ((0, 1 - fy), (1, fy)):
                att = add(x0 + dx, y0 + dy, wx * wy)
    else:
        att = add(x.floor(), y.floor(), torch.ones_like(x))
    att = att / patch ** 2
    return att, att.sum(1)


def replace_garment_block(attn, flow_attn, conf, garment, alpha=1.0):
    """attn: (..., person patches, all tokens) after softmax; garment: slice of the garment tokens."""
    own = attn[..., garment]
    mass = own.sum(-1, keepdim=True)
    out = attn.clone()
    out[..., garment] = mass * alpha * flow_attn + (1 - alpha * conf)[:, None] * own
    return out
```

Chỉ cần tính attention tường minh cho 768 dòng của người. Các dòng khác vẫn dùng hàm attention nhanh có sẵn.

## 3. Các bước

```mermaid
flowchart TD
    B0["Bước 0: gắn vào FLUX, kiểm tra đúng"] --> B1["Bước 1: tạo flow từ ảnh người thật"]
    B1 --> B2["Bước 2: thử mức trần, không train"]
    B2 -->|đạt| B3["Bước 3: mạng warp đoán flow"]
    B2 -->|không đạt| X["Dừng hoặc xem lại ý tưởng"]
    B3 -->|đủ chính xác| B4["Bước 4: train ở 512 × 384"]
    B3 -->|chưa đủ| X
    B4 -->|đạt| B5["Bước 5: 1024 × 768 và tập test"]
    B4 -->|không đạt| X
```

Bước 0 đến 3 dự định làm trên máy cá nhân (GPU 4 GB). Bước 4 và 5 mới thuê máy.

### Bước 0: gắn vào FLUX

Máy hiện chưa có trọng số FLUX nên phải tải. Model không vừa 4 GB, nên nạp lần lượt từng block từ RAM lên GPU.

Kiểm tra bắt buộc:
1. `α = 0` cho ra ảnh trùng model gốc (sai khác chỉ do làm tròn số).
2. Ảnh R0 sinh lại giống ảnh R0 đã lưu với cùng seed.
3. Tổng mỗi dòng attention bằng 1 trước và sau khi thay.
4. Đo thời gian và bộ nhớ của **một ảnh**, rồi mới quyết định số ảnh cho Bước 2.

Nếu máy quá chậm: giảm số bước khử nhiễu ở mọi nhánh như nhau, hoặc thuê GPU ngắn hạn cho Bước 2.

### Bước 1: tạo flow đáp án từ ảnh người thật

1. Khớp điểm giữa áo và người thật: SIFT cho vùng có hoạ tiết, đặc trưng DINOv3 hoặc V-JEPA cho vùng trơn.
2. Bỏ các điểm khớp không nhất quán hai chiều.
3. Khớp B-spline với loss chống nhiễu và phạt uốn cong.
4. Đánh dấu không hợp lệ: ngoài vùng áo, bị tay hoặc tóc che, ở xa mọi điểm khớp.

**Kiểm tra:** giấu 20% điểm SIFT rồi đo sai số của flow tại đó, tính riêng áo trơn, áo hoạ tiết lặp, áo có chữ.

**Đạt:** sai số trung vị ≤ 4 px, tức 1/4 patch (đề xuất). Áo không đạt bị loại **trước** khi xem ảnh sinh, và phải báo tỉ lệ bị loại.

**Kết quả (26/12/2026): đạt.** Sai số trung vị trên các ô 32 px bị giấu:

| Nhóm | Đủ điểm khớp (≥ 30) | Sai số ≤ 4 px | Sai số trung vị |
| --- | --- | --- | --- |
| Có chữ | 67/115 | 60, trong đó 52 có chữ đọc được | 1,2 px |
| Hoạ tiết | 43/77 | 30 | 2,8 px |
| Trơn | 9/175 | 9 | 1,4 px |

- Đáp án bị giấu cũng là điểm khớp SIFT, và độ cứng B-spline được chọn trên một phần các áo này, nên số có thể hơi lạc quan.
- V-JEPA dùng một mình lệch 10–16 px, nên chỉ có trọng số nhỏ để mở rộng vùng có flow.
- Áo trơn phần lớn thiếu điểm khớp: chỉ có 9 áo, ít hơn 20 áo dự kiến.
- Danh sách khoá trước khi sinh ảnh (`results/garments.json`): 8 áo để chỉnh, 47 áo có chữ, 27 áo hoạ tiết, 9 áo trơn.

### Bước 2: thử mức trần, không train (cổng quan trọng nhất)

Dùng R0 đóng băng, cùng nhiễu ban đầu cho mọi nhánh.

| Nhánh | Attention người → áo | Để trả lời |
| --- | --- | --- |
| O0 | Gốc | Mốc so sánh |
| **O1** | Flow, chia mềm | Ý tưởng có giúp không |
| O2 | Flow, đếm cứng | Chia mềm có hơn không |
| O3 | Như O1, flow bị làm lệch mượt 4, 8, 16, 32 px | Flow được phép sai tới đâu |
| O4 | Flow của một cặp khác | Cải thiện có thật do flow đúng không |

- **Ảnh:** 8 ảnh để chọn `α` và các block được thay (tất cả, hoặc chỉ các block khớp tốt nhất), sau đó khoá lại. Đánh giá trên ít nhất 60 áo **khác** có chữ hoặc hoạ tiết, và 20 áo trơn. O3 và O4 chạy sau, chỉ khi O1 có dấu hiệu tốt.
- **Dữ liệu:** 1.000 cặp validation tách từ tập train. Không đụng tập test.
- **Thước đo chính:** độ đúng của chữ đọc bằng OCR, và LPIPS trong vùng áo.
- **Kiểm tra bằng mắt:** xáo thứ tự và giấu tên nhánh.

| Kết quả O1 so với O0 | Quyết định |
| --- | --- |
| OCR tăng ≥ 0,05 **hoặc** LPIPS vùng áo giảm ≥ 2%, khoảng tin cậy 95% không chứa 0, thước đo còn lại không xấu đi rõ rệt, và hơn O4 | Sang Bước 3 |
| Có xu hướng tốt nhưng khoảng tin cậy chứa 0 | Train LoRA ngắn đúng một lần với flow đáp án, rồi đo lại |
| Không tốt hơn hoặc ảnh vỡ | Dừng, xem lại ý tưởng |

**Phải nhớ:** flow này lấy từ ảnh đáp án, nên kết quả là **mức trần**, không phải kết quả thử đồ thật. Không được đưa vào bảng so với phương pháp khác. Ngược lại, không đạt cũng chưa bác bỏ hẳn ý tưởng, vì R0 chưa được train với attention mới.

**Kết quả trên các áo chỉnh (26/12/2026), 12 bước khử nhiễu, cùng nhiễu ban đầu:**

| Cách làm | Chữ, 5 áo | LPIPS vùng áo, 8 áo |
| --- | --- | --- |
| Gốc | 0,565 | 0,247 |
| Flow, 50%, 58 head tìm vị trí | 0,233 | 0,286 |
| Flow, 100%, 25 head khớp nhất | 0,033 | 0,312 |
| Flow, 100%, 58 head tìm vị trí | 0,000 | 0,313 |

Kiểm tra nguyên nhân trên 4 áo (3 áo có chữ):

| Cách làm | Chữ | LPIPS |
| --- | --- | --- |
| Gốc | 0,542 | 0,197 |
| **Không dùng flow**, mỗi head nhận attention trung bình của chính model | 0,222 | 0,271 |
| Khoanh vùng: giữ attention riêng từng head, chỉ bỏ phần xa điểm flow chỉ (58 head) | 0,597 | 0,194 |
| Khoanh vùng ở mọi head | 0,458 | 0,201 |

- Chỉ khoảng 58/600 head thật sự tìm vị trí tương ứng (≥ 30% attention áo nằm trong 1,5 patch quanh điểm đúng), chủ yếu ở block 14 đến 20.
- Cho mọi head cùng một bảng attention là đủ làm vỡ chữ, dù không dùng flow. Vậy quy tắc phần trăm pixel hỏng ở chỗ này trên model chưa train, chứ không phải vì flow sai.

**Kết quả đánh giá bản khoanh vùng (27/12/2026), 58 head, 12 bước, 74 áo đã khoá:**

| Thước đo | Gốc | Khoanh vùng | Thay đổi (95%) |
| --- | --- | --- | --- |
| LPIPS, tất cả (74) | 0,2692 | 0,2580 | −4,2% (−6,2 đến −2,4) |
| LPIPS, có chữ (47) | 0,2498 | 0,2408 | −3,6% (−5,9 đến −1,9) |
| LPIPS, hoạ tiết (27) | 0,3030 | 0,2880 | −4,9% (−8,8 đến −1,5) |
| Chữ (47) | 0,558 | 0,582 | +0,025 (−0,022 đến +0,070) |

- 61/74 áo tốt hơn; mức giảm trung vị 1,6%, vì một số ít áo cải thiện rất nhiều. Bỏ 3 áo tốt nhất vẫn giảm 2,8%.
- Đạt ngưỡng LPIPS, nhưng khoanh vùng là thay đổi so với phương án O1 ban đầu, và flow vẫn lấy từ ảnh đáp án.
- Còn phải hơn nhánh flow sai (G4), và đo độ lệch cho phép (G3-8, G3-16) trên 40 áo: 27 hoạ tiết và 13 áo có chữ đầu danh sách.

**Đối chứng (27/12/2026), 30 áo có đủ mọi nhánh (dự định 40, bị ngắt vì hết giờ):**

| Flow dùng để khoanh vùng | LPIPS so với gốc (95%) | Áo tốt hơn gốc |
| --- | --- | --- |
| Chuẩn | −2,9% (−4,5 đến −1,4) | 24/30 |
| Lệch 8 px | −4,3% (−6,7 đến −2,3) | 25/30 |
| Lệch 16 px | −6,0% (−10,3 đến −2,7) | 25/30 |
| Của áo khác | **+13,3%** (+5,2 đến +22,5) | 9/30 |

- Vị trí phải đúng ở mức thô, còn độ chính xác dưới 1 patch không mang lại lợi ích ở đây. Chưa biết vì sao lệch lại nhỉnh hơn; phần chênh dồn vào vài áo. Chưa thử lệch hơn 16 px.
- Affine khớp trên đáp án chỉ sai 2,7 px (trung vị), nên chưa có bằng chứng cần đến B-spline cho mục đích này.
- Đoán warp bằng hồi quy từ khung xương và mặt nạ áo (`s3_simple.py`, 104 áo) sai 18–20 px với áo có chữ, 26–29 px với hoạ tiết: chưa đủ, cần mạng học. Mục tiêu: trung vị ≤ 16 px.

### Bước 3: mạng warp

- **Đầu vào:** ảnh áo, mặt nạ áo, ảnh người đã che áo, DensePose. Không có ảnh đáp án.
- **Đầu ra:** các điểm điều khiển B-spline và vùng hợp lệ, đoán từ thô đến mịn.
- **Loss:** sai số toạ độ so với flow của Bước 1, sai số vùng hợp lệ, phạt uốn cong.
- **Mốc so sánh:** một mạng warp có sẵn, ví dụ của GP-VTON hoặc D4-VTON, sau khi kiểm tra giấy phép và trọng số. Nếu nó đủ tốt thì dùng luôn, không cần tự train.

**Đạt:** trên các áo validation chưa thấy lúc train, sai số trung vị thấp hơn mức mà O3 còn hơn O0. Với cặp không có đáp án (đổi áo), kiểm tra tỉ lệ flow bị gấp và xem bằng mắt.

Chạy lại O1 với flow **đoán được**. Khoảng cách tới flow đáp án cho biết phần mất do mạng warp.

**Kết quả Bước 3 (27/12/2026, RTX 4090 thuê, `results/cloud/`):** mạng 3,5 triệu tham số, 3.035 cặp train. Sai số trung vị trên áo validation: chữ 13,7 px, hoạ tiết 15,6 px, trơn 17,2 px; 51–65% số áo ≤ 16 px.

Sinh ảnh lại toàn bộ trên cùng máy, 74 áo, khoanh vùng 58 head:

| Khoanh vùng theo | LPIPS so với gốc (95%) | Chữ so với gốc | Áo tốt hơn gốc |
| --- | --- | --- | --- |
| Flow đáp án, B-spline | −4,2% (−6,3 đến −2,5) | +0,027 (chứa 0) | 61/74 |
| Flow đáp án, **affine** | −4,2% (−6,3 đến −2,4) | +0,025 (chứa 0) | 61/74 |
| **Flow đoán được** | **−3,4% (−5,9 đến −1,0)** | +0,005 (chứa 0) | 51/74 |
| Đỉnh attention của chính model, không flow | −0,4% (−1,7 đến +1,1) | +0,005 | 47/74 |
| Flow đáp án lệch 16 px | −5,6% (−8,4 đến −3,2) | +0,012 | 60/74 |
| Flow đáp án lệch 32 px | −1,2% (−4,2 đến +1,7) | −0,004 | 37/74 |

- Flow đoán được hơn bản không flow 3,0% (1,3 đến 4,8): lợi ích là do vị trí từ flow, không phải do thu hẹp vùng nhìn.
- Affine ngang B-spline (chênh 0,0%, từ −0,1 đến +0,2): chưa thấy lợi ích của uốn cong.
- Mức cho phép nằm giữa 16 và 32 px. Có áo hỏng hẳn khi mạng warp đoán sai (05636_00: +44%).
- Giới hạn: 74 áo được chọn vì có đủ điểm khớp; chỉ mới thử mặc lại đúng áo; 12 bước; mức giảm trung vị chỉ 1,5%.

### Bước 4: train ở 512 × 384

Mọi nhánh bắt đầu từ cùng checkpoint, cùng số bước, cùng dữ liệu và seed.

| Nhánh | Nội dung | Vì sao cần |
| --- | --- | --- |
| R0 | Train tiếp, attention gốc | Mốc so sánh |
| **F** | Flow đoán được → attention, chia mềm | Phương pháp chính |
| F-g | Như F, thêm gradient từ loss ảnh về mạng warp | Tinh chỉnh chung có ích không |
| W | Đưa ảnh áo đã warp vào làm điều kiện, cùng flow | Có hơn cách warp ảnh quen thuộc không |
| C | Loss toạ độ kiểu CORAL, cùng điểm khớp | Thay attention có hơn dạy attention không |

Chạy R0, F và W trước. Chỉ chạy F-g và C khi F hơn R0.

- **F:** mạng warp đóng băng, chỉ train LoRA.
- **F-g:** learning rate của mạng warp nhỏ hơn, và giữ loss toạ độ để flow không trôi. Chia mềm chỉ cho gradient quanh 4 patch, nên không tự sửa được flow sai xa.

**Đạt:** F hơn R0 theo ngưỡng của Bước 2, và không kém W.

### Bước 5: 1024 × 768

Chỉ giữ R0, F và nhánh so sánh mạnh nhất, thêm seed, rồi mới dùng tập test. Báo cả kết quả đổi áo (FID, KID) lẫn kết quả có đáp án.

**Chi phí:** lần chạy đầu ở 512 × 384 (một base và bốn nhánh) hết khoảng 20 giờ trên RTX 4090 48 GB. Tính attention tường minh sẽ chậm hơn, nên phải đo tốc độ trước khi thuê.

## 4. Số liệu làm mốc

Lấy từ các phép thử trước ở 512 × 384. Dữ liệu gốc của ba dòng đầu nằm trong thư mục `ODE-VTON` đã xoá.

| Phép đo | Kết quả |
| --- | --- |
| Độ đúng của chữ, 30 áo | Ảnh thật 0,746; qua VAE của FLUX 0,669; **R0 0,506** |
| Sai số khớp warp giả lập, 35 áo | **B-spline 1,31 px**; ODE 1,36; TPS 1,39 |
| Sai số vị trí khi áo phóng to 2 lần | Đếm cứng 3,54 px; chia mềm 0 px |
| Khớp đúng vị trí, R0 → D | 74 → 81%, nhưng LPIPS gần như không đổi (−0,1%) |

VAE đặt mức trần khoảng 0,67 cho chữ, nên chỗ còn cải thiện được là khoảng 0,16.

## 5. Rủi ro

| Rủi ro | Dấu hiệu | Cách xử lý |
| --- | --- | --- |
| Attention đúng hơn nhưng ảnh không đẹp hơn, như nhánh D | O1 ≈ O0 | Dừng ở Bước 2, chưa tốn tiền thuê |
| Chia mềm trộn nhiều patch, gây nhoè | O2 hơn O1 ở chữ | Chọn theo số đo, không theo cảm tính |
| Thay mọi head làm hỏng việc khác của attention | Mất bóng, nếp gấp | Giảm `α` hoặc chỉ thay một số block |
| Chữ nhỏ hơn 16 px vẫn sai | OCR tăng ở chữ lớn, không tăng ở chữ nhỏ | Khi đó mới xét flow mịn |
| Mạng warp sai ở tay áo, áo khoác mở | Flow đáp án tốt, flow đoán kém | Giảm độ tin cậy để model tự nhìn |
| Hình mặt nạ che áo làm lộ dáng áo cũ | Có đáp án thì tốt, đổi áo thì kém | Dùng mặt nạ rộng, luôn đo cả hai trường hợp |

## 6. Độ mới

Tôi chưa tìm thấy bài thử đồ nào thay phần attention người → áo trong DiT bằng tỉ lệ pixel từ flow. Mới chỉ tìm kiếm nhanh, nên phải rà lại kỹ trước khi viết bài.

| Bài | Đã làm | Khác ở đâu |
| --- | --- | --- |
| [Leffa](https://arxiv.org/abs/2412.08486) | Attention → flow, làm loss lúc train | Ngược chiều |
| [SIFT-VTON](https://arxiv.org/abs/2605.01296) | **Cũng đếm điểm khớp theo patch** | Điểm thưa, chỉ làm đáp án lúc train |
| [FIA-VTON](https://arxiv.org/abs/2412.11435) | Đưa flow vào cross-attention | Flow là đặc trưng, attention do model tự tính |
| [DAFlow](https://arxiv.org/abs/2207.09161) | Lấy đặc trưng áo bằng nhiều flow có trọng số | Không phải diffusion |
| [CORAL](https://arxiv.org/abs/2602.17636) | Dạy attention bằng điểm khớp | Không thay attention khi sinh ảnh |
| [QWERTY](https://arxiv.org/abs/2607.01869) | **Dùng flow can thiệp vào attention của DiT, không train** | Cho video, warp query thay vì tạo trọng số |

Vì vậy không nên nói "lần đầu dùng flow điều khiển attention". Phần có thể nhận là của mình: quy tắc tỉ lệ pixel dày đặc, độ tin cậy có sẵn từ quy tắc đó, và thay thẳng attention người → áo cho thử đồ.

FIA-VTON báo rằng dùng flow trực tiếp gây mất chi tiết và lệch ở vai, tay áo. Nhánh W và phần trả về attention gốc là để kiểm tra đúng điểm này.

## 7. Việc làm ngay

- [ ] Viết lại `flow_to_attention` và kiểm thử trong `flow-vton`
- [ ] Viết lại phần khớp B-spline (code cũ đã xoá cùng `ODE-VTON`)
- [ ] Tải FLUX.2 klein, chạy một ảnh, đo thời gian và bộ nhớ
- [ ] Chạy Bước 1 trên 8 áo và xem flow bằng mắt
- [ ] Chạy O0 và O1 trên 8 áo đó
