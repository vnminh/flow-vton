# flow-vton

Thử đồ ảo: một mạng nhỏ đoán mỗi điểm trên người ứng với điểm nào trên áo, rồi kết quả đó giới hạn vùng áo mà attention của model được nhìn.

| Tài liệu | Nội dung |
| --- | --- |
| [FromIDM-plan.md](FromIDM-plan.md) | **Kế hoạch đang làm:** gắn khoanh vùng vào IDM-VTON, so với Leffa |
| [FromBase-plan.md](FromBase-plan.md) | Để sau: train base FLUX riêng, các bước B0–B6 |
| [docs/OurMethod.md](docs/OurMethod.md) | Ý tưởng, công thức, cách cài đặt |
| [confirm-plan.md](confirm-plan.md) | Kết quả bước xác nhận |

```bash
bash run/idm_all.sh --zip /workspace/zalando-hd-resized.zip   # toàn bộ kế hoạch đang làm
bash run/idm_all.sh --help                                    # mọi script đều có --help
```

Repo chỉ chứa code và tài liệu. Dữ liệu và trọng số: xem mục "Tải trước" trong từng kế hoạch.
