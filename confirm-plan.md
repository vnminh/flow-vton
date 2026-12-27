# Bước xác nhận: khoanh vùng attention bằng flow có đáng làm không

- **Trạng thái:** xong phần chính, ngày 27/12/2026. Bước tiếp theo: [FromIDM-plan.md](FromIDM-plan.md)
- **Phương pháp và công thức:** [docs/OurMethod.md](docs/OurMethod.md)
- **Code của bước này:** `git checkout confirm-v1` (đã thay bằng code mới gọn hơn). Bản giao việc cũ cũng nằm ở đó.
- **Ảnh và điểm số gốc:** [Hugging Face](https://huggingface.co/datasets/leevox/flow-vton-results), riêng tư

## Kết luận

**Đáng làm tiếp.** Không train lại model, chỉ khoanh vùng attention:

- **Ở 1024 × 768, chữ đúng hơn rõ:** 0,780 → **0,840** (+0,060, khoảng tin cậy 95%: 0,019 đến 0,105).
- **Ở 512 × 384, LPIPS vùng áo giảm 3,4%** (1,0 đến 5,9%) trên áo có chữ hoặc hoạ tiết.
- **Ở 1024 × 768, người ngẫu nhiên:** áo nhiều hoạ tiết giảm LPIPS **9,0%** (2,4 đến 16,0%), số điểm khớp hoạ tiết gấp đôi.
- **Áo bất kỳ thì lợi ích nhỏ hơn:** LPIPS giảm 1,0% ở 512 (0,3 đến 1,7%); ở 1024 giảm 2,5% nhưng chưa chắc chắn.

Bước này dùng LoRA R0 làm base cho nhẹ. R0 chưa đủ mạnh để so với các model công bố, nên có hai kế hoạch: đi từ IDM-VTON có sẵn (FromIDM-plan.md, làm trước) và train base riêng (FromBase-plan.md).

## Cấu hình đã khoá

| Mục | Giá trị |
| --- | --- |
| Base | FLUX.2 klein base 4B + LoRA R0 (rank 32, train ở 512 × 384, khoảng 54.400 lượt ảnh) |
| Head | Điểm từ 0,3 trở lên: 58/600 head |
| Vùng nhìn | `A > 0`, không nới (`r = 0`), chọn trên 8 áo chỉnh |
| Sinh ảnh | 12 bước, mọi bước đều khoanh vùng |

## Kết quả ở 1024 × 768

74 áo có chữ hoặc hoạ tiết, cùng nhiễu ban đầu, so với R0 không khoanh vùng:

| Thước đo | R0 | Khoanh vùng | Thay đổi (95%) |
| --- | --- | --- | --- |
| Độ đúng của chữ, 47 áo | 0,780 | **0,840** | **+0,060** (0,019 đến 0,105) |
| LPIPS vùng áo, 74 áo | 0,3502 | 0,3427 | −2,1% (−5,8 đến +1,5), chưa chắc chắn |
| LPIPS, áo có chữ (47) | 0,3162 | 0,3066 | −3,1% (−7,6 đến +1,7), chưa chắc chắn |
| LPIPS, áo hoạ tiết (27) | 0,4092 | 0,4057 | −0,9% (−7,1 đến +4,7), chưa chắc chắn |

49/74 áo tốt hơn theo LPIPS.

**111 người ngẫu nhiên, không chọn áo:**

| Thước đo | Đúng áo | Đổi áo |
| --- | --- | --- |
| LPIPS vùng áo, tất cả | −2,5% (−6,0 đến +0,9), chưa chắc chắn | Không đo được |
| **LPIPS vùng áo, 26 áo nhiều hoạ tiết** | **−9,0%** (−16,0 đến −2,4) | Không đo được |
| Số điểm khớp SIFT | 13,5 → 27,4, **gấp đôi** (+40% đến +190%) | 13,9 → 28,2, **gấp đôi** (+43% đến +181%) |
| DINO, áo giống ảnh gốc | +3,6% (2,1 đến 5,2) | +2,2% (0,6 đến 3,6) |
| FID | 47,8 → 47,6 | 50,9 → 51,2 |

- Trong 26 áo nhiều hoạ tiết: 15 áo tốt lên quá 5%, 5 áo xấu đi quá 5%. Tính cả 111 áo: 37 tốt lên, 22 xấu đi.
- **Lưu ý khi đọc:** R0 chỉ học ở 512 × 384 nên ở 1024 nó hay mất hẳn hình in. Một phần lợi ích là do khoanh vùng bù cho điểm yếu này. Base train thẳng ở 1024 (B1) có thể được lợi ít hơn.
- SIFT cũng là thứ dùng để dạy mạng warp, nên thước đo này hơi có lợi cho ta.

## Kết quả ở 512 × 384

**74 áo có chữ hoặc hoạ tiết, LPIPS vùng áo so với R0** (nới 1 patch, trừ dòng ghi khác):

| Cách làm | Thay đổi (95%) |
| --- | --- |
| **Khoanh vùng, flow đoán được** | **−3,4%** (−5,9 đến −1,0) |
| Như trên, không nới (`r = 0`) | −3,8% (−7,4 đến −0,1) |
| Như trên, nới 2 patch / 3 patch | −2,2% / −0,8% |
| Khoanh vùng, flow đáp án | −4,2% (−6,3 đến −2,5) |
| Khoanh vùng, flow đáp án dạng affine | −4,2% (−6,3 đến −2,4) |
| Flow đáp án bị lệch 16 px / 32 px | −5,6% / −1,2% |
| Khoanh quanh chỗ model tự nhìn, không flow | −0,4% (−1,7 đến +1,1) |
| Flow của áo khác (30 áo) | **+13%**, xấu đi |

**500 người ngẫu nhiên:**

| Thước đo | Đúng áo | Đổi áo |
| --- | --- | --- |
| LPIPS vùng áo | −1,0% (−1,7 đến −0,3) | Không đo được |
| LPIPS, 67 áo nhiều hoạ tiết | −2,6% (−4,9 đến −0,2) | Không đo được |
| Số điểm khớp SIFT với ảnh áo | +23,2% (12,6 đến 35,1) | +17,7% (8,6 đến 27,4) |
| FID | 17,92 → 18,02 | 22,65 → 22,75 |

## Điều rút ra

- **Lợi ích là do flow.** Bản không flow gần như không giúp, flow của áo khác thì làm hỏng.
- **Thay hẳn attention bằng tỉ lệ pixel thì vỡ chữ** (0,565 → 0 trên áo chỉnh), nên phải khoanh vùng thay vì thay thế.
- **Vùng càng hẹp càng tốt.** Flow chỉ cần đúng ở mức thô: lệch 16 px vẫn tốt, 32 px thì mất gần hết lợi ích.
- **Áo trơn không được lợi.** 386/500 áo đổi gần như không có hoạ tiết để cải thiện.
- **Có ca xấu đi.** Trong 500 người đúng áo, LPIPS tốt lên quá 5% ở 72 áo nhưng xấu đi quá 5% ở 46 áo. Áo chụp nghiêng `02969_00` bị vỡ chữ.

## Chưa kiểm chứng

- **Số head** (A1): dừng ở 21 áo mỗi nhánh để dồn máy cho 1024 × 768. **Độ mạnh, bước khử nhiễu, seed khác, 28 bước** (A3–A6, C1–C3): chưa chạy.
- Các số trên lấy từ validation tách ra từ tập train. Tập test chưa được dùng.
- Mới thử trên một base là R0. FromIDM-plan.md trả lời phần này trên IDM-VTON.
