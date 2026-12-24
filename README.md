# Mapping Images into Ordinal Networks — Replication Study (ET4700)

Tái tạo và khảo sát thực nghiệm nghiên cứu **"Mapping images into ordinal networks"** của Arthur A. B. Pessa và Haroldo V. Ribeiro (*Physical Review E* **102**, 052312, 2020).

## Cấu trúc thư mục

```text
.
├── src/                          # Mã nguồn thực thi (dùng file .py hoặc .ipynb cho Google Colab)
│   ├── ordinal_networks_full.py      # Script chính (dạng cell # %%) tái tạo toàn bộ bài báo
│   └── ordinal_networks_full.ipynb   # Phiên bản Jupyter Notebook (phù hợp chạy trên Google Colab)
├── dataset/                      # Thư mục dữ liệu (chứa hướng dẫn về Normalized Brodatz Texture Dataset)
│   └── README.md
├── GiuaKy/                       # Báo cáo, mã nguồn và dữ liệu giữa kỳ
│   ├── BaoCaoGiuaKy_BuiDuyKhanh.docx
│   ├── SlideGiuaKi.pdf
│   ├── Code.py
│   ├── Code.ipynb
│   ├── Weather_VietNam_2025.csv
│   └── README.md
├── slide/                        # Slide báo cáo cuối kỳ
│   ├── SlideCuoiKy.pptx              # Bản PowerPoint
│   └── SlideCuoiKy.pdf               # Bản PDF
├── .gitignore                    # Danh sách file/thư mục bỏ qua khi commit Git
├── README.md                     # Tài liệu hướng dẫn dự án
└── outputs/                      # Thư mục đầu ra (tự tạo khi chạy code)
    ├── figures/                  # Toàn bộ ảnh/biểu đồ được in ra từ code
    ├── tables/                   # Bảng số liệu xuất ra (CSV)
    ├── logs/                     # Manifest và log thí nghiệm (JSON)
    └── reports/                  # Báo cáo tổng hợp (nếu có)
```

> **Lưu ý khi chạy code:** Trong thư mục `src/`, cả hai file `ordinal_networks_full.py` và `ordinal_networks_full.ipynb` đều có thể chạy **cục bộ (local)**; ngoài ra, file `.ipynb` cũng tiện để mở trực tiếp trên **Google Colab**. Toàn bộ hình ảnh sinh ra từ code sẽ được lưu trong thư mục `outputs/figures/`.

## Nội dung triển khai trong `src/ordinal_networks_full.py`

1. **Giai đoạn 0 (Cell 0–1):** Cấu hình thí nghiệm (`CONFIG`), quản lý seed, khởi tạo thư mục đầu ra và lưu manifest (`save_manifest`).
2. **Giai đoạn 1 & 2 (Cell 2, 2B):**
   - Thuật toán ánh xạ ảnh 2D sang *Ordinal Network* (bản tham chiếu `NetworkX` và bản vector hóa tốc độ cao dùng mã hóa Lehmer `fast_ordinal_matrix`).
   - Quy ước làm phẳng theo hàng (*row-major*) và xử lý giá trị bằng nhau (*tie handling*) bằng `mergesort` ổn định.
   - Các độ đo cốt lõi: Gini index ($G$), Global Node Entropy ($H_{\mathrm{GN}}$), Average Weighted Shortest Path ($\langle l \rangle$), cùng các độ đo mở rộng (strength variance, strength kurtosis, weighted transitivity).
   - 10 unit tests kiểm chứng tính đúng đắn với ví dụ Hình 1 của bài báo.
3. **Giai đoạn 3 (Cell 3, 3B):** Phân tích ràng buộc liên kết (*Connectivity Constraints*) cho cửa sổ $2\times 2$ (24 đỉnh, 416/576 cạnh hợp lệ) và $3\times 2$ (720 đỉnh, 104,184 cạnh).
4. **Giai đoạn 4 (Cell 4):** Tính giải tích chính xác mạng thứ tự ngẫu nhiên (*Analytic Random Ordinal Network* $W_{\mathrm{rand}}$) và kiểm chứng hội tụ thực nghiệm.
5. **Giai đoạn 5 (Cell 5):** Thí nghiệm họa tiết tuần hoàn bị ngẫu nhiên hóa (*Noisy-Periodic Ornaments*, Hình 2).
6. **Giai đoạn 6 (Cell 6):** Bề mặt chuyển động Brown phân số 2D (*Fractional Brownian Landscapes*, Hình 3).
7. **Giai đoạn 7 (Cell 7):** Mô hình Ising 2D và chuyển pha tại $T_r = 1$ (*Ising Surfaces*, Hình 4).
8. **Giai đoạn 8 (Cell 8):** Phân tích 112 ảnh kết cấu *Normalized Brodatz* (Hình 5).
9. **Giai đoạn 9 (Cell 9):** So sánh *Ordinal Network* với *GLCM*, phân loại ảnh (kNN, Logistic Regression, Random Forest) và đánh giá độ bền vững trước nhiễu muối tiêu (*salt-and-pepper noise*, Hình 6).

## Dữ liệu sử dụng

- **Normalized Brodatz Texture Dataset:** Bộ dữ liệu gồm 112 ảnh kết cấu tự nhiên (*normalized Brodatz textures*, được chuẩn hóa về phân bố mức xám đồng đều), sử dụng trong Giai đoạn 8 để tái tạo Hình 5 của bài báo gốc. Dữ liệu này thuộc về tác giả của bộ dữ liệu và được sử dụng cho mục đích nghiên cứu/học tập. Xem thêm chi tiết tại [dataset/README.md](dataset/README.md).

## Tài liệu tham khảo

- **Bài báo gốc:** *Mapping images into ordinal networks*
  - **Tác giả:** Arthur A. B. Pessa & Haroldo V. Ribeiro
  - **Tạp chí:** *Physical Review E* **102**, 052312 (2020)
  - **DOI:** [10.1103/PhysRevE.102.052312](https://doi.org/10.1103/PhysRevE.102.052312)


