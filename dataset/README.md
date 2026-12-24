# Dataset — Normalized Brodatz Texture Dataset

Thư mục này dành cho bộ dữ liệu **Normalized Brodatz Texture Dataset** được sử dụng trong **Giai đoạn 8 (Cell 8)** để tái tạo **Hình 5** của bài báo *Mapping images into ordinal networks* (Pessa & Ribeiro, 2020).

## Thông tin bộ dữ liệu

- **Tên:** Normalized Brodatz Texture Dataset
- **Số lượng:** 112 ảnh kết cấu tự nhiên (*normalized Brodatz textures*) đã được chuẩn hóa về phân bố mức xám đồng đều.
- **Mục đích sử dụng:** Tính toán các độ đo mạng thứ tự (*Ordinal Network*) trên ảnh kết cấu thực tế và tái tạo biểu đồ phân bố/gallery ở Hình 5.
- **Lưu ý:** Bộ dữ liệu thuộc về tác giả gốc và được sử dụng cho mục đích học tập, nghiên cứu. Vui lòng đặt các ảnh của bộ dữ liệu vào thư mục này khi chạy lại thí nghiệm Giai đoạn 8.

## Một số mẫu (Samples)

Bảng dưới đây trích dẫn 5 mẫu đầu tiên từ kết quả đo lường đầy đủ trong [`outputs/tables/brodatz_112_metrics.csv`](../outputs/tables/brodatz_112_metrics.csv):

| Index | Tên ảnh | Gini ($G$) | Entropy ($H_{\mathrm{GN}}$) | ASP ($\langle l \rangle$) | $H_{\mathrm{GN}}^{\mathrm{horz}}$ | $H_{\mathrm{GN}}^{\mathrm{vert}}$ | $\Delta H_{\mathrm{GN}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `D1` | 0.4909 | 3.6860 | 0.00116 | 3.2316 | 3.2163 | 0.0152 |
| 2 | `D2` | 0.4603 | 3.7745 | 0.00134 | 3.3110 | 3.2641 | 0.0469 |
| 3 | `D3` | 0.5298 | 3.6213 | 0.00102 | 3.1644 | 3.1484 | 0.0160 |
| 4 | `D4` | 0.5410 | 3.6330 | 0.00084 | 3.1285 | 3.1110 | 0.0176 |
| 5 | `D5` | 0.5687 | 3.5152 | 0.00094 | 3.1190 | 3.0965 | 0.0225 |

Hình ảnh minh họa các mẫu kết cấu tiêu biểu (từ Hình 5b, 5d):

![Brodatz texture samples](../outputs/figures/fig5bd_gallery.png)
