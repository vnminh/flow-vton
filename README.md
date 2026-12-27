# flow-vton

Thử đồ ảo: một mạng nhỏ đoán mỗi điểm trên người ứng với điểm nào trên áo, rồi kết quả đó giới hạn vùng áo mà attention của model được nhìn.

| Tài liệu | Nội dung |
| --- | --- |
| [PLAN.md](PLAN.md) | **Kế hoạch và cách chạy** từng bước B0–B6 |
| [docs/huong-di.md](docs/huong-di.md) | Ý tưởng, công thức, cách cài đặt |
| [confirm-plan.md](confirm-plan.md) | Kết quả bước xác nhận |

```bash
bash run/b0_setup.sh --zip /workspace/zalando-hd-resized.zip   # cài đặt
bash run/b1_train_base.sh --help                               # mọi script đều có --help
```

Repo chỉ chứa code và tài liệu. Dữ liệu và trọng số: xem mục "Tải trước" trong PLAN.md.
