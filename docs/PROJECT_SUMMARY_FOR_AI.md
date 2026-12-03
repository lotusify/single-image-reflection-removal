# TỔNG HỢP DỰ ÁN CHUYÊN ĐỀ XỬ LÝ ẢNH (HANDOFF BRIEF FOR AI)
## Đề tài: Khử Phản Xạ Kính Từ Ảnh Đơn (Single Image Reflection Removal – SIRR)

> **Lưu ý nhanh:** Repo đã có sẵn một bản báo cáo 4 chương hoàn chỉnh kèm dàn ý 15 slide tại `docs/report_vi.md`. File `docs/PROJECT_SUMMARY_FOR_AI.md` này tổng hợp **toàn bộ dữ liệu gốc, công thức toán học, số liệu thực nghiệm chính xác, danh mục biểu đồ, ứng dụng web mới (GlareOff) và các thử nghiệm ảnh thực tế gần nhất** để bạn đưa trực tiếp cho một AI khác (ChatGPT, Claude, Gemini, NotebookLM, Gamma...) mở rộng thành báo cáo Word/LaTeX hoặc tạo slide thuyết trình mà không bị sai lệch số liệu.

---

## 1. Hướng dẫn & Quy tắc Bắt buộc cho AI nhận tài liệu (Grounding Rules)

Khi sử dụng tài liệu này để viết báo cáo học thuật hoặc soạn slide bằng tiếng Việt, AI **BẮT BUỘC** tuân thủ các nguyên tắc trung thực khoa học sau:

1. **Không huấn luyện mạng học sâu từ đầu (No training from scratch):** Dự án triển khai thuật toán cổ điển (`Relative Smoothness`), sử dụng các checkpoint SOTA đã huấn luyện sẵn từ toolbox `XReflection` (`DSRNet`, `DSIT`, `RDNet`), và đề xuất pipeline hậu xử lý **training-free** (`Adaptive Pipeline`). Không được viết là "nhóm đã train mô hình AI".
2. **Giữ đúng phạm vi Kính (Glass), loại trừ Gương (Mirror Segmentation):** Bài toán tập trung vào khử phản xạ qua bề mặt kính bán phản xạ ($I = T + R$). Phải phân biệt rõ và loại trừ bài toán phát hiện/phân đoạn vùng gương (`MirrorNet`, `GDNet`).
3. **Không đánh giá sai `Relative Smoothness`:** Không viết "Relative Smoothness chạy chậm" — trên 1 luồng CPU thuật toán chỉ tốn trung bình **1,693.5 ms/ảnh (~1.69 giây)**. Điểm yếu thực sự của nó là **giả định lớp phản xạ $R$ luôn mượt bậc 2 hơn lớp nền $T$**, nên phương pháp hỏng nặng khi phản xạ sắc nét (in-focus).
4. **So sánh thời gian công bằng (CPU vs GPU):** Luôn ghi rõ `Relative Smoothness` chạy trên **CPU (đo chuẩn hóa 1 luồng)**, còn các mô hình học sâu chạy trên **GPU (RTX 5060 Ti 16 GB)**, và **tách riêng thời gian nạp model** khỏi thời gian suy luận.
5. **Không khẳng định cảm tính "RDNet là tốt nhất trên mọi tập":** Để số liệu quyết định — `DSIT` dẫn đầu điểm trung bình toàn cục 494 ảnh (`26.46 dB / 0.9173 SSIM`) nhờ thắng trên 2 tập studio lớn (`SIR2-Objects`, `SIR2-PostCard`), trong khi `RDNet` thắng thuyết phục trên **mọi tập cảnh thực ngoài trời** (`Real20`, `SIR2-Wild`, `Nature`), đạt LPIPS tốt nhất trong 3 model gốc (`0.0813`), **nhanh nhất (`338.3 ms`)** và **tốn ít VRAM nhất (`1,737 MB`)**.
6. **Ảnh tự chụp thực tế không có Ground Truth:** Tuyệt đối **không tự bịa PSNR/SSIM** cho ảnh chụp thực tế bằng điện thoại; chỉ đánh giá định tính (độ sạch bóng phản chiếu, giữ nét vật thể, màu sắc, phân tích ca thất bại).
7. **Vai trò của `GenSIRR` (CVPR 2026):** Là hướng phát triển tạo sinh (Diffusion trên nền `FLUX.1-Kontext-dev`), được tích hợp trong ứng dụng dưới dạng **tùy chọn tắt mặc định** (hỗ trợ gọi HF Space API hoặc chạy local lượng tử hóa INT4/FP8), không nằm trong bảng benchmark 494 cặp ảnh chính.

---

## 2. Tổng quan Đề tài, Cơ sở Vật lý & Cấu trúc Dự án

- **Tên đề tài:** Khử Phản Xạ Kính Từ Ảnh Đơn (Single Image Reflection Removal – SIRR): So Sánh Phương Pháp Tối Ưu Độ Mượt, Học Sâu Và Pipeline Hậu Xử Lý Thích Nghi.
- **Mã nguồn GitHub:** `https://github.com/lotusify/single-image-reflection-removal` (thư mục cục bộ: `d:\University\Mirror`).

### 2.1. Mô hình Vật lý & Tính Ill-Posed
- **Mô hình cộng tuyến tính cơ bản:**
  $$I = T + R$$
  trong đó $I \in \mathbb{R}^{H \times W \times 3}$ là ảnh quan sát được qua kính, $T$ là lớp truyền qua (**Transmission layer** — cảnh cần giữ lại), và $R$ là lớp phản xạ (**Reflection layer** — cần loại bỏ).
- **Dạng tổng quát hệ số trộn:**
  $$I = \alpha T + \beta R$$
- **Mở rộng ở các mô hình học sâu đời mới:**
  - **DSRNet (ICCV 2023):** Thêm thành phần residual học được $R_r$ để mô hình hóa hiệu ứng phi tuyến (suy giảm ánh sáng, bão hòa điểm ảnh, tán xạ trên kính): $I = T + R + R_r$.
  - **GenSIRR (CVPR 2026):** Trộn với trọng số $\alpha$ trong không gian tiềm ẩn (latent space) qua *Reflection-Equivariant VAE* trên nền `FLUX.1-Kontext-dev`.
- **Tính Ill-Posed:** Tại mỗi điểm ảnh chỉ có **1 phương trình (3 kênh màu RGB)** nhưng phải tìm **2 ẩn vector ($T, R$)** (số ẩn gấp đôi số phương trình). Do đó bắt buộc phải dùng tiên nghiệm thống kê (priors) hoặc học sâu từ dữ liệu.

### 2.2. Cấu trúc Thư mục Dự án
- `src/methods/relative_smoothness.py`: Cài đặt thuật toán Li & Brown (CVPR 2014) dùng 2D-FFT HQS + hàm cân bằng độ sáng `match_luminance_to_input`.
- `src/methods/xreflection_wrapper.py`: Wrapper suy luận ảnh đơn thống nhất cho `DSRNet`, `DSIT`, `RDNet`.
- `src/methods/adaptive_pipeline.py`: Pipeline hậu xử lý **training-free** đề xuất (Overlapping 2D-Hann Tiling + TTA + Multi-Pass + Guided-Filter Soft Mask).
- `src/methods/gensirr_backend.py`: Backend tùy chọn cho `GenSIRR` (HF Space `gradio_client` + Local Quantized INT4/FP8).
- `src/eval/metrics.py` & `src/eval/visualize.py`: Tính PSNR/SSIM (chuẩn XReflection), LPIPS (AlexNet GPU), sinh biểu đồ & lưới ảnh báo cáo.
- `src/api/server.py` & `app.py`: Backend FastAPI ("GlareOff API", cổng `7860`) phục vụ ứng dụng web SPA.
- `web/`: Giao diện web hiện đại `React 19 + TypeScript + Tailwind CSS v4 + shadcn/ui + Vite`.
- `scripts/`: `download_assets.py`, `download_gensirr.py`, `smoke_test.py`, `run_benchmark.py`, `generate_report_assets.py`, `run_custom.py`.
- `docs/report_vi.md`: Bản báo cáo 4 chương hoàn chỉnh + gợi ý 15 slide có sẵn.
- `figures/`: 7 biểu đồ & lưới ảnh minh họa chất lượng cao (`.png`).
- `outputs/`: Toàn bộ bảng số liệu gốc dạng `.csv` và `.json`.

---

## 3. Chi tiết Kỹ thuật các Phương pháp & Đóng góp Đề xuất

### 3.1. Phương pháp Cổ điển: Relative Smoothness (Li & Brown, CVPR 2014)
- **File:** `src/methods/relative_smoothness.py`
- **Giả định vật lý:** Camera lấy nét vào cảnh $T$ sau kính nên $T$ có cạnh sắc nét (gradient bậc 1 thưa, phân bố *long-tail*), còn lớp phản xạ $R = I - T$ nằm ngoài vùng lấy nét nên mờ (gradient bậc 2 nhỏ).
- **Hàm mục tiêu tối ưu:**
  $$\min_{L_1} \sum_p \rho(\nabla L_1(p)) + \lambda \|\nabla^2 (I - L_1)\|_2^2 \quad \text{với } 0 \le L_1 \le I$$
- **Kỹ thuật cài đặt & sửa lỗi số học:**
  - Giải bằng **Half-Quadratic Splitting (HQS)** kết hợp **2D-FFT** (độ phức tạp $O(N \log N)$ mỗi vòng lặp).
  - Bổ sung biến phụ hộp $w_{\text{box}} = \operatorname{clip}(L_1, 0, I)$ với trọng số $\gamma = 2.0$ để khắc phục lỗi suy giảm thành phần DC (tần số 0) khi giải trong miền Fourier.
  - Bổ sung tùy chọn hậu xử lý `match_luminance_to_input` để khắc phục hiện tượng tối ảnh toàn cục do ràng buộc $0 \le L_1 \le I$.

### 3.2. Các Mô hình Học sâu (Toolbox `XReflection`)
1. **DSRNet (Hu & Guo, ICCV 2023)** — checkpoint `dsr-25.8915.ckpt` (1.54 GB):
   - Kiến trúc hai luồng (**Dual-Stream**) tương tác qua khối `MuGIBlock` (Mutual Gated Interaction), kết hợp đặc trưng đa tỷ lệ từ `VGG19` và module ước lượng phần dư học được `LRM`.
2. **DSIT (NeurIPS 2024)** — checkpoint `dsit-26.6959.ckpt` (2.30 GB):
   - **Dual-Stream Interactive Transformer**, kết hợp 2 nhánh tiên nghiệm: `Swin-Large-384` (ngữ cảnh toàn cục) và `LocalFeatureExtractor` tích chập (chi tiết cục bộ), tương tác qua `DualAttentionInteractiveBlock` (`window_size=12`).
3. **RDNet (CVPR 2025 — đội X-Reflection giành giải Nhất NTIRE 2025 với RDNet+)** — checkpoint `rdnet-26.4849.ckpt` (3.22 GB):
   - **Reversible Decoupling Network** giải quyết bài toán nút thắt thông tin (*Information Bottleneck*) bằng bộ mã hóa khả nghịch nhiều cột (`SubNet` dùng `ReverseFunction` giúp tiết kiệm mạnh VRAM), kết hợp `FocalNet` và bộ sinh prompt nhận biết tỷ lệ truyền qua (`PretrainedConvNext` $\rightarrow$ `prompt_alpha`).

### 3.3. Wrapper Suy luận Ảnh Đơn (`src/methods/xreflection_wrapper.py`)
Toolbox `XReflection` gốc chưa hoàn thiện script inference cho 1 ảnh (docs ghi `TODO`). Dự án đã tự xây dựng wrapper nạp trực tiếp `.ckpt` (`strict=True`, `weights_only=False`), tự động `reflect-pad` kích thước ảnh lên bội số `32` rồi cắt trả lại kích thước gốc, đồng thời xử lý các lỗi kỹ thuật nội bộ của thư viện gốc (lỗi `RDNet.__init__` đảo ngược danh sách `channels` tại chỗ, lỗi `DSIT.train()` thiếu `return self` khiến `.eval()` trả về `None`, và lỗi `swin_large_384_det(None)`).

### 3.4. Đóng góp Đề xuất: Training-Free Adaptive Pipeline (Ours)
- **File:** `src/methods/adaptive_pipeline.py`
- **Động lực:** Khắc phục 2 điểm yếu của mạng DL có sẵn mà **không cần huấn luyện lại**: (i) vùng nền sạch không có phản xạ vẫn bị làm mịn nhẹ/lệch màu; (ii) ảnh độ phân giải lớn (4K) nếu thu nhỏ sẽ mờ chi tiết, còn chạy thẳng dễ tràn VRAM.
- **4 thành phần chính:**
  1. **Reflect-Padding & Overlapping 2D-Hann Tile Blending:** Với ảnh lớn vượt ngưỡng `tile_size`, chia lưới chồng lấn (`overlap=64`) và trộn mượt bằng cửa sổ Hann 2D tách biến để triệt tiêu đường ghép nối:
     $$W(y, x) = w_y(y) \cdot w_x(x), \quad T_{\text{tile\_out}} = \frac{\sum_k W_k \odot \hat{T}_k}{\sum_k W_k + \epsilon}$$
  2. **Test-Time Augmentation (TTA):** Trung bình hóa dự đoán qua các phép biến đổi đối xứng `hflip` (2×) hoặc `dihedral4` (4×).
  3. **Iterative Multi-Pass Refinement (`passes: 1..3`):** Hỗ trợ chạy lặp 2 lượt (mặc định trong app thực tế) để làm sạch sâu hơn các vệt phản xạ mạnh trên ảnh chụp điện thoại.
  4. **Edge-Preserving Guided-Filter Soft Mask Blending (He et al., 2010/2013):** Cài đặt thuần OpenCV (`cv2.boxFilter`, độ phức tạp $O(N)$, `radius=16, eps=1e-3`, lấy ảnh xám $I$ làm ảnh dẫn hướng):
     $$S_{\text{raw}} = 0.5 \max_c |\hat{R}_c| + 0.5 \max_c |I_c - \hat{T}_c|$$
     $$M = \operatorname{clip}\left(\frac{S_{\text{guided}} - \tau_{\text{low}}}{\tau_{\text{high}} - \tau_{\text{low}}},\ 0,\ 1\right), \quad T_{\text{final}} = M \odot \hat{T} + (1 - M) \odot I$$
     Giúp vùng sạch phản xạ ($M \approx 0$) giữ nguyên 100% độ nét gốc, còn vùng phản xạ ($M \approx 1$) nhận kết quả khử từ mô hình DL.

### 3.5. Tích hợp Tùy chọn Hướng phát triển: GenSIRR (CVPR 2026)
- **File:** `src/methods/gensirr_backend.py`, `scripts/download_gensirr.py`
- **Trạng thái:** **Tùy chọn tắt mặc định** (toggle trong ứng dụng), hỗ trợ 2 chế độ:
  1. `hf_space`: Gọi trực tiếp Hugging Face Space chính thức `lime-j/GenSIRR` qua `gradio_client` (không tốn ổ cứng, hỗ trợ lưu `HF_TOKEN` quyền Read vào file `.env` được gitignore).
  2. `local_quantized`: Chạy cục bộ trên RTX 5060 Ti 16 GB bằng `diffusers` + `optimum-quanto` (**INT4 ~6.5 GB VRAM** hoặc **FP8 ~12 GB VRAM**), nạp `GenSIRR.pt` (22.6 GB) và các `prompt_embeds` tính sẵn (không cần nạp text encoder T5-XXL/CLIP).

---

## 4. Môi trường Thực nghiệm, Dữ liệu & Giao thức Đo

- **Phần cứng cục bộ:** GPU **NVIDIA GeForce RTX 5060 Ti (16 GB VRAM, kiến trúc Blackwell `sm_120`)**, CPU **Intel Core i5-14400F (10 nhân / 16 luồng)**, RAM **31.8 GB**, hệ điều hành Windows.
- **Phần mềm:** Python `3.12.14` (venv cách ly bằng `uv`), PyTorch `2.9.1+cu128`, Torchvision `0.24.1+cu128`, `XReflection 0.0.1a0`, OpenCV, `scikit-image`, `lpips` (AlexNet).
- **Dữ liệu kiểm thử (trích xuất từ `sirs.zip` chuẩn của XReflection):**
  - **494 cặp ảnh có ground truth** gồm 5 tập: `Real20` (`real20_420`, 20 cặp), `SIR2-Objects` (200 cặp), `SIR2-PostCard` (199 cặp), `SIR2-Wild` (55 cặp), `Nature` (20 cặp).
  - **Tập độ phân giải cao:** `real20` gốc (20 cặp, kích thước lên tới $3456 \times 2304$ px).
  - **Ảnh chụp thực tế bằng điện thoại:** Đánh giá định tính (không có ground truth).
- **Độ đo:**
  - **PSNR (dB) $\uparrow$** và **SSIM $\uparrow$** (Bandwise SSIM trên RGB `uint8` `[0, 255]`, khớp 100% mã nguồn `XReflection`).
  - **LPIPS (AlexNet v0.1) $\downarrow$**: Khoảng cách cảm nhận thị giác (càng thấp càng giống thật).
- **Giao thức đo thời gian:**
  - Tách riêng thời gian nạp model vào GPU: `DSRNet` **2.82 s**, `DSIT` **4.25 s**, `RDNet` **3.38 s**.
  - Chạy 3 lần *warm-up* và đồng bộ `torch.cuda.synchronize()` trước khi bấm giờ GPU.
  - `Relative Smoothness` đo chuẩn hóa **CPU đơn luồng (1-thread)** trên tập con 20 ảnh (`10 Real20 + 10 SIR2-Wild`) đạt **1,693.5 ms/ảnh** (khi chạy song song 12 worker trên 494 ảnh để tăng tổng thông lượng, thời gian trung bình mỗi ảnh bị chia tải CPU là `6,559.7 ms`).

---

## 5. Toàn bộ Bảng Số liệu Thực nghiệm (Chính xác từ `outputs/`)

### Bảng 1: Kết quả Định lượng Tổng thể trên 494 cặp ảnh (`outputs/benchmark_summary.json`)

| Phương pháp | Thiết bị | Real20 (20) PSNR / SSIM | SIR2-Objects (200) PSNR / SSIM | SIR2-PostCard (199) PSNR / SSIM | SIR2-Wild (55) PSNR / SSIM | Nature (20) PSNR / SSIM | **Overall (494) PSNR $\uparrow$** | **Overall SSIM $\uparrow$** | **Overall LPIPS $\downarrow$** | Thời gian / ảnh | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Relative Smoothness** | CPU (1T) | 19.17 / 0.6918 | 21.13 / 0.8235 | 20.79 / 0.8103 | 22.19 / 0.8366 | 19.42 / 0.7147 | **20.96** | **0.8099** | **0.2125** | 1,693.5 ms | — |
| **DSRNet** (ICCV 2023) | GPU | 23.46 / 0.8111 | 26.52 / 0.9212 | 24.75 / 0.9134 | 26.47 / 0.9102 | 24.48 / 0.8207 | **25.60** | **0.9083** | **0.0901** | 755.6 ms | 3,020 MB |
| **RDNet** (CVPR 2025) | GPU | **24.28 / 0.8275** | 26.52 / 0.9208 | 25.67 / 0.9199 | **27.42 / 0.9117** | **26.10 / 0.8314** | **26.17** | **0.9121** | **0.0813** | **338.3 ms** | **1,737 MB** |
| **DSIT** (NeurIPS 2024) | GPU | 23.64 / 0.8138 | **27.28 / 0.9264** | 25.94 / 0.9285 | 26.60 / **0.9137** | 25.89 / 0.8284 | **26.46** | **0.9173** | **0.0821** | 584.8 ms | 3,959 MB |
| **Adaptive Pipeline (Ours)** | GPU+Post | 23.89 / 0.8142 | 27.16 / 0.9259 | **26.14 / 0.9305** | 26.92 / 0.9134 | 25.96 / 0.8254 | **26.54** | **0.9178** | **0.0809** | 1,161.2 ms | ~4,049 MB |

*(Cấu hình `Adaptive Pipeline (Ours)` trong bảng chính: nền `DSIT` + `TTA hflip` + `Guided Soft Mask` với $\tau_{\text{low}}=0.01, \tau_{\text{high}}=0.06$.)*

### Bảng 2: Nghiên cứu Cắt bỏ (Ablation Study) trên nền `DSIT` — 494 cặp ảnh (`outputs/ablation_summary.json`)

| Biến thể | Real20 PSNR | SIR2-Objects PSNR | SIR2-PostCard PSNR | SIR2-Wild PSNR | Nature PSNR | **Overall PSNR $\uparrow$** | **Overall SSIM $\uparrow$** | **Overall LPIPS $\downarrow$** | Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1. Base (DSIT)` | 23.64 | 27.28 | 25.94 | 26.60 | 25.89 | **26.46** | **0.9173** | **0.0821** | 550.9 |
| `2. + TTA (hflip)` | 24.04 | 27.40 | 26.09 | 26.72 | 26.02 | **26.60** (+0.14) | **0.9190** | **0.0812** | 1,126.9 |
| `3. + TTA (dihedral4)` | **24.18** | **27.45** | **26.29** | 26.70 | **26.13** | **26.71** (+0.25) | **0.9206** | **0.0797** | 2,244.4 |
| `4. + Guided Soft Mask` | 23.51 | 27.03 | 25.99 | 26.81 | 25.85 | **26.40** (-0.06) | **0.9163** | **0.0819** | 582.0 |
| `5. Full Adaptive (Ours)` | 23.89 | 27.16 | 26.14 | **26.92** | 25.96 | **26.54** (+0.08) | **0.9178** | **0.0809** | 1,161.2 |

### Bảng 3: Kiểm thử Ảnh Độ phân giải cao `real20` gốc (20 ảnh, lên tới $3456 \times 2304$ px) (`outputs/tiling_stress.csv`)

| Chiến lược suy luận (Backbone `DSIT`) | PSNR (dB) $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | Thời gian (ms) | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Naive Downscale-Upscale (max 512px)` | **24.20** | 0.7879 | 0.2414 | 499 | 4,055 |
| `Non-Overlapping Tiling (512px, ov=0)` | 22.97 | 0.7998 | 0.1791 | 5,736 | **4,049** |
| `Overlapping Hann Tiling (512px, ov=64)` | 22.93 | **0.8007** | **0.1788** | 6,815 | **4,049** |

### Bảng 4: Độ nhạy Tham số $\lambda$ & Hiệu chỉnh Độ sáng của `Relative Smoothness` trên `SIR2-Wild` (55 ảnh) (`outputs/rs_sensitivity.csv`)

| Cấu hình | PSNR (dB) $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | Sai lệch độ sáng trung bình ($\bar{T} - \bar{GT}$) |
| :--- | :---: | :---: | :---: | :---: |
| `lam=10` | 21.48 | 0.8127 | 0.2260 | -0.0274 |
| `lam=50 (mặc định)` | 22.19 | 0.8366 | 0.1960 | -0.0207 |
| `lam=200` | **22.91** | **0.8596** | **0.1651** | -0.0145 |
| `lam=50 + LumMatch` | **22.91** | 0.8370 | 0.1952 | **+0.0096** (+0.72 dB so với mặc định) |

---

## 6. Phân tích Chuyên sâu & Failure Cases

### 6.1. Ba Phát hiện Khoa học Nổi bật từ Số liệu
1. **Đánh đổi giữa `DSIT` và `RDNet`:** `DSIT` tối ưu hơn trên ảnh studio (`SIR2-Objects`, `PostCard`), còn `RDNet` vượt trội rõ rệt trên ảnh thực tế (`Real20`, `SIR2-Wild`, `Nature`), chạy nhanh gấp ~1.73× `DSIT` và tốn chưa bằng một nửa VRAM (`1,737 MB` vs `3,959 MB`).
2. **Vai trò hai mặt của `Guided-Filter Soft Mask`:** Rất hiệu quả khi phản xạ mang tính cục bộ trên nền sạch (giúp `SIR2-Wild` tăng `26.60 -> 26.81 dB`, kết hợp TTA đạt `26.92 dB`; giảm LPIPS trên `Nature` từ `0.1231 -> 0.1168`). Ngược lại, trên ảnh studio bị phủ lớp sương mờ nhẹ đồng đều toàn khung (`SIR2-Objects`), mặt nạ giữ lại phần ảnh gốc dưới ngưỡng $\tau_{\text{low}}$ nên giảm nhẹ PSNR (`27.28 -> 27.03 dB`).
3. **Nghịch lý PSNR vs LPIPS trên ảnh 4K (`real20`):** Thu nhỏ xuống 512px rồi phóng to lại cho PSNR cao hơn (`24.20 dB`) vì bộ lọc nội suy làm mượt nhiễu, nhưng **phá hủy hoàn toàn chi tiết tần số cao (LPIPS xấu: `0.2414`)**. `Overlapping Hann Tiling` giữ nguyên độ sắc nét ảnh gốc (**SSIM `0.8007`**, **LPIPS `0.1788`**, Peak VRAM chỉ `4,049 MB`), nhưng mất ngữ cảnh ánh sáng toàn cục giữa các ô nên PSNR trung bình thấp hơn (`22.93 dB`).

### 6.2. Bốn Failure Cases trên Tập Benchmark Chuẩn (`figures/failure_cases_zoom.png`)
1. **`SIR2-Wild / 028.jpg` (Phản xạ sắc nét):** `Relative Smoothness` chỉ đạt `21.10 dB` (SSIM `0.847`) vì vi phạm giả định $R$ mượt hơn $T$, trong khi DL đạt `34.42–35.45 dB` và `Adaptive (Ours)` đạt **`37.27 dB`** (SSIM `0.982`).
2. **`Real20 / 110.jpg` (Đèn lóa bão hòa / Saturation):** Cả 5 phương pháp đều thấp (`DSRNet 19.32 dB`, `RDNet 16.33 dB`, `DSIT 14.61 dB`, `Ours 14.56 dB`). Pixel bị cắt ngọn tại `255` làm mất hoàn toàn thông tin vật lý của $T$ nên mạng *discriminative* không thể khôi phục.
3. **`SIR2-PostCard / 159.png` (Phản xạ tần số cao trùng pha kết cấu nền):** `DSIT` (`19.01 dB`) và `Ours` (`20.68 dB`) tụt điểm so với `RDNet` (`25.73 dB`) do nhầm lẫn giữa nét vẽ bưu thiếp và nét phản xạ.
4. **`Nature / 1_2.jpg` (Phản xạ bầu trời diện rộng & lệch cân bằng trắng):** Tất cả dừng quanh `20.43–21.99 dB` (SSIM `~0.48–0.52`).

### 6.3. Thử nghiệm Định tính trên Ảnh Chụp Thực tế bằng Điện thoại (Case Study Thực tiễn)
- **Case 1 — Tủ kính trưng bày cây cảnh (`1024×576` & `1024×768`):**
  - `RDNet` vượt trội hẳn `DSIT` trên ảnh điện thoại thực tế. Cấu hình mặc định mới của ứng dụng (**Gói 1**: `RDNet` full-res `tile_size=1280` + `2-pass` + `TTA hflip` + tắt Guided Mask, Peak VRAM ~2.4 GB) xóa sạch lớp sương phản chiếu trên lá cây và vệt chói trên giỏ bạc mà không làm bệt màu.
  - **Hạn chế còn sót:** Bóng ô tô đỗ ngoài đường phản chiếu trong **hốc tối phía trên cùng** vẫn còn sót lại. Nguyên nhân vật lý: tại vùng nền tối gần như đen ($T \approx 0 \implies I \approx R$), mô hình phân biệt (*discriminative*) không thể tự quyết định xóa hẳn vật thể phản chiếu để điền màu đen.
- **Case 2 — Tủ kính bảo tàng lịch sử (`1024×768`):**
  - Xóa tốt lớp sương mờ phía bên trái tủ kính, nhưng **không xóa được bản đồ Việt Nam và ảnh chân dung phản chiếu sắc nét** nằm trên bức tường xám phía sau.
  - **Ý nghĩa học thuật:** Đây là minh chứng trực quan rõ nhất cho giới hạn căn bản của nhóm mạng *discriminative* khi phản xạ nằm đúng tiêu cự, sắc nét và có ngữ nghĩa giống vật thể thật — mở ra hướng nghiên cứu tiếp theo bằng mô hình tạo sinh có hiểu biết ngữ nghĩa (**GenSIRR / VLM-Diffusion**) hoặc **mặt nạ tương tác + Inpainting (LaMa / Gemini Image)**.
- *(Ghi chú kỹ thuật: Chiến lược `Scale512 Residual Transfer` — trừ phần dư độ phân giải thấp $I - \text{Upsample}(I_s - T_s)$ — đã được thử nghiệm và loại bỏ vì không xóa được cạnh phản xạ sắc nét tần số cao.)*

---

## 7. Ứng dụng Demo Web "GlareOff" (Kiến trúc SPA mới thay thế Gradio)

Ứng dụng demo đã được viết lại hoàn toàn từ Gradio sang kiến trúc web hiện đại:
- **Frontend (`web/`):** `React 19`, `TypeScript`, `Tailwind CSS v4`, `shadcn/ui`, `Vite`.
- **Backend (`src/api/server.py`, khởi chạy bằng `python app.py`, cổng `7860`):** `FastAPI` phục vụ API + build tĩnh `web/dist`.
- **Các tính năng chính:**
  - **Single Studio:** Kéo thanh trượt Trước/Sau, xem đồng thời lớp $T$, lớp $R$, mặt nạ Guided $M$, hỗ trợ dán ảnh trực tiếp từ clipboard (`Ctrl+V`) và chọn ảnh mẫu.
  - **Compare Studio:** So sánh song song nhiều phương pháp trên cùng một ảnh.
  - **Benchmark View:** Tra cứu trực tiếp số liệu thực nghiệm 494 cặp ảnh.
- **Tối ưu kỹ thuật & Quản lý VRAM:**
  - **Single-GPU-Resident Eviction (`_evict_xreflection_models` + `unload_local_gensirr`):** Chỉ giữ tối đa 1 mô hình DL trên GPU tại một thời điểm, giải phóng VRAM ngay khi đổi model — khắc phục hoàn toàn tình trạng tràn bộ nhớ chia sẻ (15.3 GB) trên RTX 5060 Ti 16 GB, giữ Peak VRAM ổn định ở `~2.4–4.0 GB`.
  - **Gói 1 (Mặc định cho ảnh thực tế):** `RDNet` + `passes=2` + `TTA hflip` + `tile_size=1280` + `use_guided_mask=False`.
  - **Gói 2 (Tùy chọn tắt mặc định):** Công tắc bật `GenSIRR (Diffusion)` chọn giữa `HF Space API` và `Local Quantized (INT4/FP8)`, kèm form nhập & lưu `HF_TOKEN` an toàn vào `.env`.
- **Danh sách API Endpoints:** `GET /api/health`, `GET /api/examples`, `GET /api/examples/{example_id}/image`, `GET /api/benchmark`, `GET /api/gensirr/status`, `POST /api/gensirr/token`, `POST /api/separate`, `POST /api/compare`, `POST /api/clipboard-image`.

---

## 8. Danh mục Hình ảnh Biểu đồ & Tài nguyên sẵn có trong Repo

| Đường dẫn file | Nội dung hiển thị | Chương báo cáo / Slide nên chèn |
| :--- | :--- | :--- |
| `figures/benchmark_psnr_ssim_by_dataset.png` | Biểu đồ cột PSNR & SSIM của 5 phương pháp trên 5 tập dữ liệu + Overall | Chương 3.2 / Slide 8 |
| `figures/benchmark_lpips_and_speed.png` | Biểu đồ so sánh LPIPS (cảm nhận) và tốc độ xử lý (ms/ảnh) | Chương 3.2 / Slide 9 |
| `figures/ablation_study.png` | Biểu đồ Ablation Study (5 biến thể Adaptive Pipeline) & High-Res Tiling | Chương 3.3 / Slide 10 |
| `figures/rs_lambda_and_brightness.png` | Độ nhạy tham số $\lambda$ và hiệu chỉnh độ sáng của Relative Smoothness | Chương 2.1 & 3.3 / Slide 4 |
| `figures/decomposition_and_mask.png` | Minh họa trực quan tách lớp $I \rightarrow (T, R)$ và bản đồ mặt nạ Guided Filter $M$ | Chương 2.3 & 3.4 / Slide 6 |
| `figures/comparison_grid_good.png` | Lưới so sánh trực quan 5 phương pháp trên các mẫu khử tốt | Chương 3.4 / Slide 11 |
| `figures/failure_cases_zoom.png` | 4 ca thất bại tiêu biểu kèm khung đỏ phóng đại ROI | Chương 3.4 / Slide 12 |
| `docs/report_vi.md` | **Bản báo cáo 4 chương hoàn chỉnh sẵn có** (kèm dàn ý 15 slide) | Dùng làm bản nháp gốc để định dạng Word/LaTeX |
| `docs/reflection-refs.bib` | **11 trích dẫn BibTeX đã xác minh** (có DOI, số trang chuẩn) | Đưa trực tiếp vào Overleaf/LaTeX hoặc đối chiếu IEEE |

---

## 9. Kịch bản 16 Slide & Prompt Mẫu để đưa cho AI khác

### 9.1. Gợi ý Kịch bản 16 Slide Thuyết trình (~15 phút)
1. **Trang bìa:** Tên đề tài SIRR, thông tin sinh viên & GVHD.
2. **Đặt vấn đề & Phạm vi:** Phản xạ qua kính trong thực tế; phân biệt Kính ($I = T + R$) vs Gương (Segmentation).
3. **Mô hình Vật lý & Tính Ill-Posed:** $I = T + R$, mở rộng $\alpha T + \beta R$, residual $R_r$ (DSRNet), latent mixing (GenSIRR).
4. **Phương pháp Cổ điển — Relative Smoothness:** Giả định gradient bậc 1 vs bậc 2, bộ giải 2D-FFT HQS, chèn `rs_lambda_and_brightness.png`.
5. **Các Mô hình Học sâu:** So sánh kiến trúc `DSRNet` (Dual-Stream + Residual), `DSIT` (Interactive Transformer), `RDNet` (Reversible Encoder).
6. **Đóng góp Đề xuất — Adaptive Pipeline (Training-Free):** Overlapping 2D-Hann Tiling + TTA + Multi-Pass + Guided-Filter Soft Mask (`decomposition_and_mask.png`).
7. **Thiết lập Thực nghiệm & Giao thức Đo:** RTX 5060 Ti vs i5-14400F, 494 cặp test chuẩn + `real20` 4K, tách thời gian nạp model & CPU 1-thread.
8. **Kết quả Định lượng (PSNR / SSIM):** Bảng 1 + `benchmark_psnr_ssim_by_dataset.png`.
9. **Chất lượng Cảm nhận (LPIPS), Tốc độ & VRAM:** `benchmark_lpips_and_speed.png` + phân tích đánh đổi `DSIT` vs `RDNet`.
10. **Ablation Study & Nghịch lý ảnh 4K:** Bảng 2 & Bảng 3 + `ablation_study.png` (giải thích PSNR vs LPIPS).
11. **Đánh giá Trực quan (Mẫu tốt):** `comparison_grid_good.png`.
12. **Phân tích Failure Cases (Benchmark chuẩn):** `failure_cases_zoom.png` (phản xạ nét làm hỏng RS; đèn lóa bão hòa làm hỏng DL).
13. **Case Study Ảnh Chụp Thực tế bằng Điện thoại:** Tủ kính cây cảnh (sót ô tô vùng tối $T \approx 0$) & tủ kính bảo tàng (phản xạ bản đồ sắc nét) — giới hạn của mạng *discriminative*.
14. **Demo Trực tiếp — Ứng dụng Web GlareOff:** Kiến trúc `React + FastAPI`, thanh kéo Trước/Sau, Single-GPU Eviction, Gói 1 (`RDNet 2-pass`) & Gói 2 (`GenSIRR` tùy chọn).
15. **Kết luận & Hướng phát triển:** Bảng tổng kết ưu/nhược + hướng tạo sinh `GenSIRR (CVPR 2026)` và Inpainting có mặt nạ tương tác.
16. **Cảm ơn & Hỏi đáp (Q&A).**

### 9.2. Prompt Mẫu A — Nhờ AI khác hoàn thiện Báo cáo Word / LaTeX
> "Hãy đóng vai một sinh viên/nghiên cứu viên ngành Khoa học Máy tính – Xử lý ảnh. Dựa **tuyệt đối trung thực** vào file `PROJECT_SUMMARY_FOR_AI.md` (và tham khảo thêm `report_vi.md` nếu có), hãy viết hoàn chỉnh bản báo cáo chuyên đề học thuật bằng tiếng Việt gồm 4 chương (Tổng quan, Cơ sở lý thuyết, Thực nghiệm & Đánh giá, Kết luận & Hướng phát triển). Tuân thủ nghiêm ngặt Mục 1 (Grounding Rules): không bịa thêm số liệu, giữ nguyên toàn bộ 4 bảng số liệu và công thức LaTeX, chú thích đúng vị trí chèn 7 hình trong thư mục `figures/`, và viết văn phong khoa học súc tích, mạch lạc."

### 9.3. Prompt Mẫu B — Nhờ AI khác tạo Nội dung Slide + Speaker Notes
> "Dựa trên file `PROJECT_SUMMARY_FOR_AI.md`, hãy soạn nội dung chi tiết cho 16 slide thuyết trình (theo đúng kịch bản ở Mục 9.1) bằng tiếng Việt. Với mỗi slide, hãy trình bày: (1) Tiêu đề ngắn gọn, (2) 3–5 gạch đầu dòng súc tích tối đa 15 từ/dòng để đưa lên slide, (3) Hình/Bảng cần chèn từ thư mục `figures/` hoặc Mục 5, và (4) Phần lời thuyết trình (Speaker Notes) tự nhiên khoảng 45–60 giây/slide. Tuyệt đối giữ đúng mọi con số và quy tắc trung thực khoa học ở Mục 1."
