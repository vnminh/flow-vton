# Kế hoạch: train base mạnh, khoanh vùng attention bằng flow, so với các model hiện có

- **Trạng thái:** tạm để sau. Đang làm trước: [FromIDM-plan.md](FromIDM-plan.md)
- **Cập nhật:** 27/12/2026
- **Cỡ ảnh mặc định:** 1024 × 768, máy 1 GPU **48 GB**
- **Vì sao làm hướng này:** [confirm-plan.md](confirm-plan.md). **Công thức:** [docs/OurMethod.md](docs/OurMethod.md)

## 1. Toàn cảnh

```mermaid
flowchart LR
    R0["R0.pt"] --> B1["B1: train base"]
    D["VITON-HD"] --> B1
    D --> B2["B2: train mạng warp"]
    B1 -->|"b1/weights.pt + cfg"| B3["B3: base so với<br/>base + khoanh vùng"]
    B2 -->|"b2/warp.pt<br/>b2/holdout.json"| B3
    B3 -->|"b3/heads.pt"| B4["B4: train kết hợp"]
    B1 --> B4
    B2 --> B4
    B3 -->|ảnh| B5["B5: so với CatVTON,<br/>Leffa, IDM-VTON"]
    B4 -->|ảnh| B5
    B2 --> B6["B6: cắm vào model khác,<br/>không train"]
    B5 -->|ảnh| B6
```

| Bước | Làm gì | Cần file nào | Ra file nào | Trả lời câu hỏi |
| --- | --- | --- | --- | --- |
| **B0** | Cài đặt | File zip VITON-HD | `weights/flux2/`, `weights/prompt.pt` | Máy đã sẵn sàng chưa |
| **B1** | Train base, chỉ lớp attention | `weights/R0.pt` | `runs/b1/weights.pt`, `runs/b1/guidance.md` | Base có đủ mạnh không |
| **B2** | Train mạng warp | Không cần gì từ B1 | `runs/b2/warp.pt`, `runs/b2/holdout.json` | Đoán flow lệch bao nhiêu |
| **B3** | Base so với base + khoanh vùng | B1, B2 | `runs/b3/heads.pt`, bảng, ảnh | Phương pháp có ích khi **không train** không |
| **B4** | Train nhẹ cả hai mạng cùng nhau | B1, B2, B3 | `runs/b4/joint/weights.pt`, bảng | **Train cùng nhau** có ích thêm không |
| **B5** | So với model hiện có | Ảnh của B3, B4 | `runs/b5/*.md`, ảnh của từng model | Ta đứng ở đâu |
| **B6** | Cắm vào model khác, không train (nếu còn tài nguyên) | B2, ảnh của B5 | `runs/b6/*.md` | Có dùng được ngoài FLUX không |

**Thứ tự nên chạy:** B0, rồi **B2 và phần model có sẵn của B5 trước** vì chúng không cần base, song song với B1. Có số của CatVTON và IDM-VTON sớm thì mới biết B1 cần đạt mức nào.

Không cần ablation riêng: B3 cho biết khoanh vùng có ích không, B4 cho biết train kết hợp có ích không.

## 2. Tải trước

| File | Lấy ở đâu | Đặt vào |
| --- | --- | --- |
| `zalando-hd-resized.zip` (4,9 GB) | [VITON-HD](https://github.com/shadow2496/VITON-HD) | Chỗ nào cũng được, truyền qua `--zip` |
| `R0.pt` (450 MB) | [Hugging Face](https://huggingface.co/leevox/jepa-vton-runs), file `runs/R0_s1/last.pt`, **riêng tư, xin quyền trưởng nhóm** | `weights/R0.pt` |
| FLUX.2 klein base 4B | B0 tự tải | `weights/flux2/` |
| Code và trọng số CatVTON, Leffa, IDM-VTON (khoảng 40 GB) | B5 và B6 tự tải | `third_party/`, `weights/` |

```bash
cd /workspace && git clone <link repo> flow-vton && cd flow-vton
hf auth login
hf download leevox/jepa-vton-runs runs/R0_s1/last.pt --local-dir /tmp/r0
mkdir -p weights && mv /tmp/r0/runs/R0_s1/last.pt weights/R0.pt
```

**Máy thuê:** 1 GPU 48 GB, image PyTorch + CUDA 12, ổ cứng **200 GB**, mạng nhanh.

## 3. Quy ước chung

- Mọi script nằm trong `run/`, gọi bằng `bash run/<tên>.sh --tham-số giá-trị`. Thêm `--help` để xem đủ tham số.
- **Đường dẫn tính từ thư mục `flow-vton/`.** Bỏ qua tham số thì dùng giá trị mặc định ghi trong bảng.
- **Bị ngắt thì chạy lại đúng lệnh cũ:** train tiếp từ lần lưu gần nhất, ảnh đã có thì bỏ qua.
- **Đổi trọng số hoặc tham số thì đổi `--out`.** Script tự dừng nếu thư mục đang chứa ảnh làm bằng cấu hình khác.
- Thiếu file đầu vào thì script báo `MISSING: <file> <- <bước tạo ra nó>`.
- Có nhiều GPU thì script tự dùng hết. Với B1 và B4 phải giảm `--accum` để `batch × accum × số GPU = 16`.
- Chạy trong `tmux` để mất mạng không mất lượt chạy.

### Thước đo

| Tên trong bảng | Nghĩa | Tốt khi |
| --- | --- | --- |
| `fid`, `kid` | Độ giống của cả tập ảnh với ảnh thật | Thấp |
| `ssim` | Giống ảnh thật từng điểm | Cao |
| `lpips` | Khác ảnh thật theo cảm nhận, toàn ảnh | Thấp |
| `lpips_sq` | Như trên, đúng loại mạng trong code chấm của CatVTON | Thấp |
| `lpips_garment` | **Chỉ vùng áo, thước đo chính của ta** | Thấp |
| `sift` | Số điểm khớp giữa ảnh áo và ảnh kết quả: giữ hoạ tiết | Cao |
| `dino` | Áo trong kết quả giống ảnh áo | Cao |

`paired` là mặc lại đúng áo, có ảnh đáp án. `unpaired` là đổi áo, không có đáp án nên không có `ssim` và `lpips`. Bảng thứ hai trong mỗi file `.md` cho thay đổi so với dòng đầu, kèm khoảng tin cậy 95%. **Khoảng chứa 0 thì ghi "chưa chắc chắn".**

## 4. Từng bước

### B0. Cài đặt

```bash
bash run/b0_setup.sh --zip /workspace/zalando-hd-resized.zip
```

**Xong khi** thấy `10 passed` và `B0 DONE`. Dữ liệu được giải nén cạnh thư mục `flow-vton/`. Nếu đã giải nén ở chỗ khác: `export VTON_DATA=/đường/dẫn` rồi bỏ `--zip`.

### B1. Train base

**Bước 1: đo tốc độ trước khi trả tiền.** Lệnh này chạy 50 bước rồi dừng, in `sec_per_step` và `vram_gb`:

```bash
bash run/b1_train_base.sh --weight weights/R0.pt --test-speed 1
```

Thời gian train = `sec_per_step` × số bước / 3600 giờ.

**Bước 2: train.**

```bash
bash run/b1_train_base.sh --weight weights/R0.pt --out runs/b1 --steps 20000
```

| Ra | Dùng để |
| --- | --- |
| `runs/b1/weights.pt` (khoảng 2,7 GB) | **Truyền vào `--weight` của B3 và B4** |
| `runs/b1/guidance.md` | Chọn `cfg`: dòng có `lpips_garment` thấp nhất. **Truyền vào `--cfg` của B3 và B4** |
| `runs/b1/weights_5000.pt`, … | Bản lưu giữa chừng, dùng được như `weights.pt` |
| `runs/b1/log.jsonl` | Loss. Dòng có `val` là trên validation |
| `runs/b1/state.pt` (khoảng 18 GB) | Chỉ để train tiếp. Xoá được khi đã xong |

**Vì sao chọn tham số như vậy.** Mục tiêu là base đủ mạnh để so với model lớn, nên tham số bám theo các bài đã công bố:

| Bài | Cỡ ảnh | Lượt ảnh đã học | Batch | Learning rate |
| --- | --- | --- | --- | --- |
| [CatVTON](https://arxiv.org/abs/2407.15886), bản VITON-HD | 512 × 384 | 2,05 triệu | 128 | 1e-5 |
| [IDM-VTON](https://arxiv.org/abs/2403.05139) | 1024 × 768 | 1,5 triệu (130 vòng) | 24 | 1e-5 |
| [Leffa](https://arxiv.org/abs/2412.08486) | 512 rồi 1024 | 4,9 triệu, chưa tính bước thêm loss | 256 rồi 64 | 1e-5 |
| [FitDiT](https://arxiv.org/abs/2411.10499) | 1024 × 768 và lớn hơn | Chưa tra được | 32 | 3e-5 |
| R0 của ta | 512 × 384 | 0,05 triệu | 8 | 1e-4, rồi 1e-5 |
| **B1** | **1024 × 768** | **0,32 triệu (30 vòng)** | **16** | **1e-5** |

| Tham số | Giá trị | Lý do |
| --- | --- | --- |
| Phần được train | **Toàn bộ attention, không LoRA** | [Voost](https://arxiv.org/abs/2508.04825) đo trên VITON-HD: chỉ train attention LPIPS 0,056; train hết 0,081; LoRA rank 128 là **0,108** |
| Xuất phát | R0 | R0 đã học việc thử đồ ở 512, đỡ tốn các bước đầu |
| Learning rate | 1e-5, giảm dần theo cosine còn 1e-6 | Bằng IDM-VTON, bài gần cấu hình của ta nhất. Giảm dần vì R0 cho thấy loss giảm tiếp khi hạ learning rate |
| Batch | 2 × 8 = 16 | Vừa 48 GB |
| Bỏ ảnh áo | 10% | Như CatVTON. Nhờ đó dùng được guidance, thứ mà R0 không có |
| Tăng cường dữ liệu | Lật ngang 50%; dời và phóng người tới 20%, xác suất 50% | Như IDM-VTON |
| Lấy trung bình trọng số | 0,999 | Giảm dao động do batch nhỏ |
| Dời lịch thời điểm `t` | 2 | Ảnh lớn cần học nhiều hơn ở mức nhiễu cao. Suy từ `căn(3072 / 768)`, **lựa chọn của ta, chưa thử giá trị khác** |

**Nói thẳng về mức chi:** 20.000 bước mới bằng khoảng 1/5 số lượt ảnh của IDM-VTON. Ta dựa vào FLUX mạnh hơn SDXL và điểm xuất phát R0 để bù. Chưa có gì bảo đảm là đủ, nên có điểm kiểm tra dưới đây.

**Điểm kiểm tra trước khi sang B4.** So dòng `base` của B3 với dòng CatVTON của B5 (cùng thước đo, cùng tập test):

| `lpips` của base | Làm gì |
| --- | --- |
| Bằng hoặc thấp hơn CatVTON | Sang B4 |
| Cao hơn, và `val` trong log còn giảm | Train thêm: `--weight runs/b1/weights.pt --out runs/b1_them --steps 20000` |
| Cao hơn, và `val` đã đứng yên | Dừng lại bàn. Train thêm khó giúp; xem lại dữ liệu hoặc base |

### B2. Train mạng warp

```bash
bash run/b2_train_warp.sh --out runs/b2
```

Tìm điểm khớp cho 10.647 cặp train bằng CPU, rồi train khoảng 10 phút trên GPU. Dùng `--workers` bằng số nhân CPU.

| Ra | Dùng để |
| --- | --- |
| `runs/b2/warp.pt` (14 MB) | **Truyền vào `--warp` của B3, B4, B6** |
| `runs/b2/holdout.json` | 337 cặp để dành, dùng chọn head ở B3 và B6 |
| `cache/matches/` | Điểm khớp, B3, B4 và B6 dùng lại |
| `runs/b2/log.txt` | Độ lệch trên cặp để dành |

**Đạt khi** log ghi khoảng `3035 training pairs, 337 held out` và độ lệch quanh **16 px** trở xuống. Bước xác nhận cho thấy lệch 16 px vẫn tốt, 32 px thì mất gần hết lợi ích.

### B3. Base so với base + khoanh vùng

```bash
bash run/b3_compare_gate.sh --weight runs/b1/weights.pt --warp runs/b2/warp.pt --cfg 2 --limit 500
```

Thay `2` bằng `cfg` chọn được ở B1. `--limit 500` chạy 500 cặp cho nhanh; muốn đủ 2.032 cặp thì chạy lại với `--limit 0`, ảnh đã có được giữ lại.

| Ra | Dùng để |
| --- | --- |
| `runs/b3/heads.pt` | Các head được khoanh vùng. **Truyền vào `--heads` của B4** |
| `runs/b3/paired.md`, `unpaired.md` | Bảng so sánh |
| `runs/b3/base/`, `runs/b3/gate/` | Ảnh, dùng lại ở B4 và B5 |
| `runs/b3/view.jpg` | Ảnh ghép để xem bằng mắt |

**Đạt khi** `lpips_garment` giảm và khoảng tin cậy không chứa 0, còn `fid` không xấu đi rõ. **Không đạt vẫn nên chạy B4**, vì train cùng nhau có thể đổi kết quả, nhưng phải báo nhóm trước.

### B4. Train nhẹ kết hợp hai mạng

```bash
bash run/b4_train_joint.sh --weight runs/b1/weights.pt --warp runs/b2/warp.pt --heads runs/b3/heads.pt \
  --cfg 2 --limit 500 --train-steps 3000 --out runs/b4
```

Script train **hai bản** từ cùng điểm xuất phát, cùng dữ liệu, cùng nhiễu, cùng số bước:

| Bản | Khoanh vùng | Mạng warp | Vai trò |
| --- | --- | --- | --- |
| `joint` | Có, loại vùng mềm | Train cùng | Phương pháp của ta |
| `control` | Không | Không dùng | **Mốc công bằng**: tách phần lợi do train thêm 3.000 bước |

| Tham số | Giá trị | Lý do |
| --- | --- | --- |
| `--lr` | 5e-6 | Một nửa B1: chỉ thích nghi, không học lại |
| `--warp-lr` | 1e-5 | Nhỏ hơn 40 lần so với B2, để mạng warp không quên điểm khớp |
| `--train-steps` | 3000 | 48.000 lượt ảnh, khoảng 4,5 vòng |

| Ra | Dùng để |
| --- | --- |
| `runs/b4/joint/weights.pt` | **Kết quả cuối.** Chứa cả base lẫn mạng warp |
| `runs/b4/control/weights.pt` | Mốc so sánh |
| `runs/b4/paired.md`, `unpaired.md` | Bảng 4 dòng: `control`, `base`, `base + gate`, `joint` |

**Đọc bảng:** `joint` so với `control` là câu trả lời chính. `joint` hơn `base` mà không hơn `control` thì lợi ích chỉ do train thêm.

Muốn sinh ảnh riêng bằng kết quả cuối, truyền cùng một file cho cả hai:

```bash
python steps/generate.py --weight runs/b4/joint/weights.pt --warp runs/b4/joint/weights.pt \
  --heads runs/b3/heads.pt --cfg 2 --setting unpaired --limit 20 --out runs/thu
```

### B5. So với các model hiện có

Chạy sớm phần model có sẵn, chưa cần base:

```bash
bash run/b5_compare_models.sh --limit 500
```

Khi có B3 và B4, chạy lại để thêm dòng của ta. Ảnh của các model kia được dùng lại:

```bash
bash run/b5_compare_models.sh --limit 500 --ours "base=runs/b3/base" --ours2 "ours=runs/b4/joint"
```

| Model | Trọng số | Số bước, guidance (mặc định của tác giả) |
| --- | --- | --- |
| [CatVTON](https://huggingface.co/zhengchong/CatVTON) | `mix-48k-1024` | 50, 2,5 |
| [Leffa](https://github.com/franciszzj/Leffa) | `virtual_tryon.pth` | 50, 2,5 |
| [IDM-VTON](https://github.com/yisol/IDM-VTON) | Bản VITON-HD | 30, 2,0 |

| Ra | Dùng để |
| --- | --- |
| `runs/b5/paired.md`, `unpaired.md` | **Bảng chính của bài báo** |
| `runs/b5/<model>/` | Ảnh, dùng lại ở B6 |

- Mọi model nhận cùng cặp ảnh, cùng mặt nạ, cùng cỡ, và **không dán lại nền gốc**. Vì vậy số sẽ khác số trong bài gốc.
- **Không trộn số chép từ bài báo vào bảng này.** Cùng CatVTON trên VITON-HD, bài Leffa và bài Voost báo LPIPS lần lượt 0,057 và 0,097.
- Bản `mix` của CatVTON học thêm DressCode và DeepFashion, cần ghi rõ trong bài.
- Bảng cuối cùng phải dùng `--limit 0` ở B3, B4 và B5. FID trên ít hơn 1.000 ảnh bị lệch.

### B6. Cắm vào model khác, không train (nếu còn tài nguyên)

```bash
bash run/b6_plug_in.sh --warp runs/b2/warp.pt --limit 500                       # cả ba model
bash run/b6_plug_in.sh --warp runs/b2/warp.pt --limit 500 --models "catvton"    # chỉ một
```

Script chọn head cho từng model rồi sinh ảnh có và không khoanh vùng. Dùng `--limit` giống B5 để tận dụng ảnh.

| Ra | Dùng để |
| --- | --- |
| `runs/b6/<model>/heads.pt` | Head được chọn của model đó |
| `runs/b6/<model>_paired.md`, `_unpaired.md` | Model so với chính nó khi có khoanh vùng |

- Cách này chỉ dùng được khi model đưa token áo vào self-attention. Cả ba model trên đều vậy.
- Leffa đã được dạy attention đúng chỗ, nên dự đoán lợi ích ở Leffa **nhỏ nhất**.

**Đã thử sớm trên CatVTON, chưa thấy lợi ích** (27/12/2026; 40 người validation, đúng áo, 512 × 384, 20 bước, khoanh 14/128 head):

| Thước đo | CatVTON | + khoanh vùng | Thay đổi (95%) |
| --- | --- | --- | --- |
| `lpips_garment` | 0,4070 | 0,4073 | +0,1% (−2,2 đến +2,4), không đổi |
| `lpips_sq` | 0,1066 | 0,1083 | **+1,6%** (+0,2 đến +3,0), hơi xấu đi |
| `sift` | 5,2 | 7,3 | +39% (−10 đến +91), chưa chắc chắn |

- Chữ "ESPRIT" trên một áo bị vỡ thêm khi khoanh vùng.
- Chưa phải kết luận: ít người, cỡ nhỏ, và các ảnh này nằm trong tập train của CatVTON.
- Trước khi chạy B6 đầy đủ, thử `--radius 1` và `--radius 2` trên `--split val --limit 100`. Nếu vẫn không lợi thì **bỏ B6**, dồn máy cho B1 và B4.

## 5. Thời gian và tài nguyên

RTX 4090 48 GB, 1024 × 768. Chỉ tốc độ sinh ảnh là **đo được**; phần còn lại là ước tính.

| Việc | Thời gian | Nguồn |
| --- | --- | --- |
| Sinh 1 ảnh, 28 bước, `cfg` = 1 | **31 giây**, 16,7 GB khi batch 4 | Đo 27/12/2026, 8 ảnh |
| Sinh 1 ảnh, `cfg` khác 1 | Khoảng 62 giây | Gấp đôi, vì chạy model 2 lần |
| B1, 20.000 bước | **Khoảng 150 giờ** | Suy từ tốc độ train ở 512. **Phải đo bằng `--test-speed 1`** |
| B1, chọn guidance (4 giá trị × 100 ảnh) | Khoảng 6 giờ | Giảm bằng `--check 40` |
| B2 | Khoảng 10 phút GPU, thêm phần CPU tìm điểm khớp | Lần chạy trước |
| B3 với `--limit 500` | 17 giờ, hoặc 35 giờ nếu `cfg` khác 1 | 2.000 ảnh |
| B4, train 2 × 3.000 bước | Khoảng 45 giờ, cộng phần sinh ảnh như B3 | Suy từ B1 |

**Cách giảm chi phí:**

- **Sinh ảnh:** `--limit 200 --steps 12` khi thử, chỉ dùng 28 bước cho bảng cuối. Đổi `--steps` thì đổi `--out`.
- **Train theo hai giai đoạn như Leffa:** học phần lớn ở 512 × 384 (nhanh hơn khoảng 4 lần), rồi tinh chỉnh ở 1024 × 768.

  ```bash
  bash run/b1_train_base.sh --weight weights/R0.pt --size 512x384 --steps 20000 --out runs/b1_512       # khoảng 40 giờ
  bash run/b1_train_base.sh --weight runs/b1_512/weights.pt --size 1024x768 --steps 5000 --out runs/b1  # khoảng 40 giờ
  ```

- **Chưa kiểm chứng trên máy thật:** bộ nhớ của B1 ở batch 2, chạy tiếp sau khi ngắt, và chạy Leffa, IDM-VTON. Máy thuê hết giờ trước khi tới các phần này.

## 6. Quy tắc

1. **Chỉ chọn tham số trên validation** (`--split val`). Tập test chỉ để báo số, không quay lại chỉnh theo test.
2. **Cùng `--limit`, `--steps`, `--cfg` ở B3 và B4**, cùng `--limit` ở B5 và B6.
3. **Báo cả kết quả xấu**, luôn kèm khoảng tin cậy.
4. **Chép kết quả về trước khi xoá máy thuê:** `runs/*/*.md`, `*.json`, `view.jpg`, `heads.pt`, `warp.pt` và các `weights.pt`.

   ```bash
   hf upload <tên>/<repo riêng tư> runs runs --repo-type dataset --exclude "*/state.pt"
   ```

## 7. Lỗi dễ gặp

| Hiện tượng | Cách xử lý |
| --- | --- |
| Hết bộ nhớ khi train | `--batch 1 --accum 16`: cùng batch 16, chậm hơn |
| Hết bộ nhớ khi sinh ảnh | `--batch 2` hoặc `1` (B4: `--gen-batch`) |
| `images made with other settings` | Đổi `--out`, hoặc xoá thư mục ảnh cũ |
| `no head reaches --share` ở B6 | Model đó không có head nhìn đúng chỗ, script tự bỏ qua. Ghi lại, đó cũng là kết quả |
| `10 non-finite gradients` | Giảm `--lr` một nửa, chạy tiếp từ bản lưu gần nhất với `--out` mới |
| Ảnh vỡ khi `cfg` lớn | Chỉ dùng `cfg` khác 1 với base của B1. R0 không học bỏ ảnh áo |
