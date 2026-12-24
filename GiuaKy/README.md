# Báo cáo Giữa kỳ — ET4700 (Complex Networks)

Thư mục này chứa báo cáo, mã nguồn và dữ liệu cho bài tập/báo cáo giữa kỳ môn **Mạng phức hợp (ET4700)**.

## Cấu trúc thư mục

```text
GiuaKy/
├── BaoCaoGiuaKy_BuiDuyKhanh.docx   # Báo cáo giữa kỳ (bản Word)
├── SlideGiuaKi.pdf                 # Slide báo cáo giữa kỳ (bản PDF)
├── Code.py                         # Mã nguồn Python chạy cục bộ (local)
├── Code.ipynb                      # Jupyter Notebook phân tích & trực quan hóa (chạy local hoặc Google Colab)
├── Weather_VietNam_2025.csv        # Dữ liệu thời tiết Việt Nam năm 2025
└── README.md                       # Hướng dẫn thư mục
```

## Mô tả dữ liệu (`Weather_VietNam_2025.csv`)

- **Số dòng:** ~5,007 bản ghi theo ngày từ các trạm quan trắc tại Việt Nam trong năm 2025.
- **Các cột chính:**
  - `STATION`, `NAME`: Mã và tên trạm quan trắc (ví dụ: `VMM00048808` — `CAO BANG, VM`).
  - `LATITUDE`, `LONGITUDE`, `ELEVATION`: Vĩ độ, kinh độ và độ cao của trạm.
  - `DATE`: Ngày ghi nhận (`DD/MM/YYYY`).
  - `TAVG`, `TMAX`, `TMIN`: Nhiệt độ trung bình, cao nhất và thấp nhất.

### Nguồn dữ liệu (Reference)

- **Đơn vị cung cấp:** NOAA — National Centers for Environmental Information (NCEI), bộ dữ liệu **Global Historical Climatology Network - Daily (GHCN-Daily)** (định dạng mã trạm `VMM000xxxxx` và các trường `STATION`, `NAME`, `LATITUDE`, `LONGITUDE`, `ELEVATION`, `DATE`, `TAVG`, `TMAX`, `TMIN`).
- **Trang thông tin:** [https://www.ncei.noaa.gov/products/land-based-station/global-historical-climatology-network-daily]

## Cách chạy mã nguồn

Cả hai file `Code.py` và `Code.ipynb` đều có thể chạy **cục bộ (local)**; ngoài ra, `Code.ipynb` cũng tiện để tải lên **Google Colab**.

1. Đảm bảo file `Weather_VietNam_2025.csv` nằm cùng thư mục (hoặc tải lên Colab trước khi chạy).
2. Cài đặt các thư viện cần thiết (trong `Code.ipynb` đã có sẵn lệnh `!pip install` ở cell đầu tiên):
   ```bash
   pip install networkx pandas numpy matplotlib seaborn
   ```
3. Chạy file:
   - Với `Code.py`:
     ```bash
     python Code.py
     ```
   - Với `Code.ipynb`: mở bằng Jupyter Notebook / VS Code hoặc Google Colab và chạy lần lượt các cell để xem kết quả phân tích và biểu đồ.
