# Khử Phản Xạ Kính Từ Ảnh Đơn (Single Image Reflection Removal – SIRR)

Chuyên đề Xử lý ảnh: triển khai, so sánh và cải tiến bài toán tách lớp khử phản xạ qua kính ($I = T + R$) từ phương pháp cổ điển đến học sâu, kèm pipeline hậu xử lý **không cần train lại (training-free)**.

![Lưới so sánh trực quan](figures/comparison_grid_good.png)

---

## 1. Các phương pháp trong repo

| Phương pháp | Nhóm | Ghi chú |
| :--- | :--- | :--- |
| **Relative Smoothness** (CVPR 2014) | Cổ điển (CPU) | Tối ưu 2D-FFT Half-Quadratic Splitting |
| **DSRNet** (ICCV 2023) | Deep Learning | Dual-Stream + thành phần residual học được |
| **DSIT** (NeurIPS 2024) | Deep Learning | Interactive Dual-Stream Transformer |
| **RDNet** (CVPR 2025) | Deep Learning | Reversible Encoder (vô địch NTIRE 2025) |
| **Adaptive Pipeline (Ours)** | Xử lý ảnh + DL | Overlapping 2D-Hann Tiling + TTA + Guided-Filter Soft Mask |

---

## 2. Kết quả thực nghiệm (494 cặp ảnh chuẩn)

Chạy trên **RTX 5060 Ti 16 GB** (GPU) và **Core i5-14400F** (CPU 1 luồng cho baseline cổ điển):

| Phương pháp | Thiết bị | PSNR (dB) $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | Thời gian / ảnh |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Relative Smoothness | CPU (1T) | 20.96 | 0.8099 | 0.2125 | 1,693.5 ms |
| DSRNet | GPU | 25.60 | 0.9083 | 0.0901 | 755.6 ms |
| RDNet | GPU | 26.17 | 0.9121 | 0.0813 | **338.3 ms** |
| DSIT | GPU | 26.46 | 0.9173 | 0.0821 | 584.8 ms |
| **Adaptive Pipeline (Ours)** | GPU + Post | **26.54** | **0.9178** | **0.0809** | 1,161.2 ms |

> Xem báo cáo chi tiết 4 chương & cấu trúc 15 slide tại [docs/report_vi.md](docs/report_vi.md).

---

## 3. Hướng dẫn cài đặt và chạy nhanh

### Bước 1: Clone repo & tạo môi trường Python 3.12
```powershell
git clone https://github.com/lotusify/single-image-reflection-removal.git
cd single-image-reflection-removal

# Khuyến nghị dùng uv (hoặc python -m venv .venv)
uv venv --python 3.12 .venv
.\.venv\Scripts\activate
```

### Bước 2: Cài đặt thư viện & XReflection
```powershell
# 1. Cài PyTorch bản CUDA phù hợp GPU (ví dụ CUDA 12.8)
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2. Cài các thư viện phụ thuộc
uv pip install -r requirements.txt

# 3. Clone và cài XReflection (bỏ qua bước biên dịch C++ Linux)
git clone --depth 1 https://github.com/hainuo-wang/XReflection.git third_party/XReflection
$env:COMPILE = "0"
uv pip install --no-build-isolation --no-deps -e third_party/XReflection
```

### Bước 3: Tải checkpoint & dữ liệu test chuẩn (~10.4 GB)
```powershell
python scripts/download_assets.py
```
Lệnh trên sẽ tự động tải 3 checkpoint (`DSRNet`, `DSIT`, `RDNet`) vào `checkpoints/` và giải nén bộ test (`Real20`, `SIR2`, `Nature`) vào `data/sirs/test/`.

---

## 4. Cách sử dụng

### Mở Demo trực quan (GlareOff · React + shadcn/ui + FastAPI)
```powershell
# Cài frontend & build lần đầu (yêu cầu Node.js >= 20)
npm --prefix web install
npm --prefix web run build

# Khởi chạy FastAPI + giao diện web
python app.py
```
Mở trình duyệt tại `http://127.0.0.1:7860` để kéo thanh trượt Trước/Sau, xem lớp $T$, lớp $R$, mặt nạ mềm $M$, so sánh 5 phương pháp và tra cứu bảng thực nghiệm.

### Chạy trên ảnh tự chụp qua kính
1. Chép 5–10 ảnh tự chụp (`.jpg`, `.png`, `.webp`) vào `data/custom/`.
2. Chạy:
```powershell
python scripts/run_custom.py
```
Kết quả $T$, $R$, mặt nạ $M$ và ảnh ghép so sánh sẽ được lưu trong `outputs/custom/`.

### Chạy lại toàn bộ Benchmark & vẽ lại biểu đồ
```powershell
python scripts/run_benchmark.py
python scripts/generate_report_assets.py
```
