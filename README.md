# flow-vton

Thử đồ ảo: một mạng nhỏ đoán mỗi điểm trên người ứng với điểm nào trên áo, rồi kết quả đó giới hạn vùng áo mà attention của FLUX được nhìn. Model lớn không cần train lại.

- **Hiểu hướng đi:** [docs/huong-di.md](docs/huong-di.md)
- **Bản giao việc cho nhóm:** [ke-hoach-flow-attention.md](ke-hoach-flow-attention.md)
- **Nhật ký kết quả:** [docs/nhat-ky-ket-qua.md](docs/nhat-ky-ket-qua.md)

Repo chỉ chứa code và tài liệu. Trọng số, dữ liệu, ảnh kết quả tải riêng theo bảng dưới.

## Trọng số và dữ liệu

| Thứ cần có | Lấy ở đâu | Đặt vào |
| --- | --- | --- |
| FLUX.2 klein base 4B (7,4 GB) | [Hugging Face](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B), script cài đặt tự tải | `weights/flux2/` |
| VITON-HD, `zalando-hd-resized.zip` (4,9 GB) | [Trang của tác giả](https://github.com/shadow2496/VITON-HD) | script cài đặt tự giải nén |
| LoRA R0 | [Hugging Face](https://huggingface.co/leevox/jepa-vton-runs/blob/main/runs/R0_s1/last.pt), **repo riêng tư, cần được cấp quyền** | đã có trong `tai-nguyen.tar.gz` |
| `tai-nguyen.tar.gz` (161 MB): LoRA R0, mạng warp, điểm khớp, danh sách áo | [Hugging Face](https://huggingface.co/datasets/leevox/flow-vton-results/blob/main/tai-nguyen.tar.gz), **riêng tư, cần được cấp quyền** | giải nén cạnh thư mục `flow-vton/` |
| Ảnh và điểm số các lần chạy | [Hugging Face](https://huggingface.co/datasets/leevox/flow-vton-results), cùng repo trên: `images/`, `scores/` | `results/` |

## Cài đặt trên máy thuê

Thư mục phải tên là `flow-vton`. Image: PyTorch, CUDA 12.x.

```bash
cd /workspace                      # đã clone repo này vào flow-vton/
tar xzf tai-nguyen.tar.gz
bash flow-vton/scripts/setup_cloud.sh /workspace/zalando-hd-resized.zip
```

## Chạy thử

```bash
cd flow-vton
python scripts/s2_oracle.py --arms O0 GPh0.3 --list results/eval74.json \
  --batch 12 --resident 25 --steps 12 --out results/kiemtra
python scripts/s2_score.py results/kiemtra GPh0.3      # LPIPS khoảng 0,2602 so với 0,2694
```
