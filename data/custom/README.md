# Thư mục ảnh tự chụp qua kính (Đánh giá định tính)

Đặt 5–10 ảnh tự chụp qua kính (`.jpg`, `.jpeg`, `.png`, `.webp`) vào thư mục này (`data/custom/`).

Sau đó chạy lệnh:
```powershell
.\.venv\Scripts\python.exe scripts\run_custom.py
```

Kết quả sẽ được lưu vào `outputs/custom/` gồm:
- Lớp truyền qua `T` và lớp phản xạ `R` cho từng phương pháp (`Relative Smoothness`, `DSRNet`, `DSIT`, `RDNet`, `Adaptive Pipeline`)
- Mặt nạ mềm `mask_M` của `Adaptive Pipeline`
- Ảnh ghép so sánh trực quan `compare_<tên_ảnh>.png`
