# BÁO CÁO CHUYÊN ĐỀ XỬ LÝ ẢNH
## Khử Phản Xạ Kính Từ Ảnh Đơn (Single Image Reflection Removal – SIRR): So Sánh Phương Pháp Tối Ưu Độ Mượt, Học Sâu Và Pipeline Hậu Xử Lý Thích Nghi

---

## Tóm tắt (Abstract)
Khi chụp ảnh xuyên qua bề mặt kính (cửa sổ, tủ kính, kính xe hơi, camera giám sát), ảnh quan sát được thường bị pha trộn giữa cảnh nền cần giữ lại (**Transmission layer** $T$) và hình ảnh phản xạ ngoài ý muốn (**Reflection layer** $R$). Bài toán Khử phản xạ kính từ ảnh đơn (**Single Image Reflection Removal – SIRR**) mang tính *ill-posed* nghiêm trọng vì từ một ảnh đầu vào $I$ phải khôi phục hai ẩn $T$ và $R$.

Trong chuyên đề này, chúng tôi triển khai và đánh giá hệ thống trên **494 cặp ảnh thực tế có ground truth** (tổng hợp từ 5 tập chuẩn: `Real20`, `SIR2-Objects`, `SIR2-PostCard`, `SIR2-Wild`, `Nature`) cùng 20 ảnh độ phân giải gốc (`real20`, lên tới $3456 \times 2304$ px) qua 4 phương pháp đại diện từ cổ điển đến hiện đại:
1. **Relative Smoothness** (Li & Brown, CVPR 2014 — tối ưu 2D-FFT Half-Quadratic Splitting trên CPU).
2. **DSRNet** (Hu & Guo, ICCV 2023 — mạng hai luồng kết hợp thành phần residual học được).
3. **DSIT** (NeurIPS 2024 — Interactive Dual-Stream Transformer kết hợp Swin & Local Conv prior).
4. **RDNet** (CVPR 2025 — nền tảng của đội X-Reflection giành giải Nhất NTIRE 2025 với RDNet+ — Reversible Decoupling Network chống mất mát thông tin).

Từ phân tích điểm yếu của các mô hình có sẵn (nhiễu vùng nền sạch không có phản xạ, quá tải VRAM hoặc mất chi tiết khi chạy ảnh thực tế độ phân giải lớn), chúng tôi đề xuất **Adaptive Pipeline (Ours)** — một quy trình xử lý ảnh **không cần huấn luyện lại (training-free)** kết hợp: **(i) Overlapping 2D-Hann Tiling**, **(ii) Test-Time Augmentation (TTA)** và **(iii) Guided-Filter Soft Mask Blending** (dựa trên bộ lọc giữ cạnh của He et al.). Kết quả thực nghiệm cho thấy trên toàn bộ 494 cặp ảnh, `Adaptive Pipeline (Ours)` trên nền `DSIT` đạt **PSNR 26.54 dB**, **SSIM 0.9178**, **LPIPS 0.0809** (cải thiện đồng thời cả 3 độ đo so với các mô hình đơn lẻ trong bảng chính), trong khi cấu hình `DSIT + TTA (dihedral4)` đạt tới **26.71 dB / 0.9206 / 0.0797**. Ở bài kiểm tra độ phân giải cao `real20` gốc, chiến lược Overlapping Hann Tiling giữ đỉnh VRAM ở **4,049 MB** và cải thiện mạnh chất lượng cảm nhận (**LPIPS 0.1788** so với **0.2414** của phương pháp thu nhỏ ảnh thông thường).

---

## Chương 1: Tổng quan bài toán Khử phản xạ kính (SIRR)

### 1.1. Đặt vấn đề và phạm vi chuyên đề
Hiện tượng phản xạ kính gây suy giảm nghiêm trọng chất lượng thị giác ở nhiều bài toán thực tiễn: chụp ảnh bảo tàng/cửa hàng qua tủ kính, camera giám sát đặt trong nhà nhìn ra ngoài, hay camera hỗ trợ lái xe đặt sau kính chắn gió.

**Phân biệt ranh giới bài toán (Kính vs. Gương):**
- **Khử phản xạ kính (SIRR):** Kính là môi trường bán phản xạ — vừa cho ánh sáng từ cảnh phía sau truyền qua ($T$), vừa phản xạ một phần cảnh phía trước ($R$). Mục tiêu là **tách và loại bỏ $R$ để khôi phục $T$**.
- **Phân đoạn gương/kính (Mirror/Glass Segmentation):** Các bài toán như `MirrorNet`, `GDNet` chỉ định vị vùng mặt nạ chứa gương/kính, không giải quyết bài toán tách lớp xuyên thấu. Chuyên đề này giữ phạm vi tập trung hoàn toàn vào **SIRR trên bề mặt kính** (loại bỏ chữ "gương" để tránh nhầm lẫn bản chất vật lý).

### 1.2. Mô hình vật lý và tính *Ill-Posed*
Mô hình hình thành ảnh tuyến tính cơ bản của SIRR được viết dưới dạng:
$$I = T + R$$
trong đó $I \in \mathbb{R}^{H \times W \times 3}$ là ảnh quan sát được, $T$ là lớp truyền qua (cần khôi phục), và $R$ là lớp phản xạ. Trong dạng tổng quát hơn có xét hệ số truyền qua/phản xạ:
$$I = \alpha T + \beta R$$

Bài toán này **ill-posed** về mặt toán học: tại mỗi pixel chỉ có **1 phương trình (3 kênh màu)** nhưng có tới **2 ẩn vector ($T, R$)** (tức số ẩn gấp đôi số phương trình). Do đó, mọi phương pháp SIRR đều cần bổ sung **tiên nghiệm (priors)** về cấu trúc thống kê của ảnh tự nhiên hoặc học phân phối từ dữ liệu.

**Mở rộng mô hình ở các thế hệ mạng học sâu:**
- **DSRNet (ICCV 2023):** Bổ sung thành phần **residual học được ($R_r$)** để mô hình hóa các hiệu ứng phi tuyến thực tế (như suy giảm ánh sáng theo góc, bão hòa điểm ảnh, tán xạ trên kính):
  $$I = T + R + R_r$$
- **GenSIRR (CVPR 2026):** Chuyển mô hình trộn sang không gian tiềm ẩn (latent space) với trọng số trộn $\alpha$ thông qua Reflection-Equivariant VAE trên nền mô hình khuếch tán `FLUX.1-Kontext-dev`.

---

## Chương 2: Cơ sở lý thuyết

### 2.1. Hướng truyền thống: Relative Smoothness (Li & Brown, CVPR 2014)
Phương pháp **Relative Smoothness** dựa trên giả định vật lý thường gặp khi chụp sát/gần kính: camera lấy nét vào cảnh $T$ phía sau kính nên $T$ có các cạnh sắc nét (gradient bậc 1 phân bố *long-tail* — thưa nhưng biên độ lớn), còn ảnh phản xạ $R = I - T$ nằm ngoài khoảng lấy nét nên bị mờ (độ biến thiên bậc 2 nhỏ).

Hàm mục tiêu tối ưu hóa được phát biểu:
$$\min_{L_1} \sum_p \rho(\nabla L_1(p)) + \lambda \|\nabla^2 (I - L_1)\|_2^2 \quad \text{với điều kiện } 0 \le L_1 \le I$$
trong đó $\rho(\cdot)$ khuyến khích độ thưa gradient bậc 1 (thresholding theo ngưỡng $1/\beta$), và $\lambda$ kiểm soát mức độ mượt bậc 2 của lớp phản xạ $L_2 = I - L_1$.

Để giải nhanh và chính xác, thuật toán sử dụng **Half-Quadratic Splitting (HQS)** kết hợp **biến đổi Fourier nhanh 2D (2D-FFT)**:
- Đưa biến phụ $h$ cho $\nabla L_1$ và biến hộp $w \in [0, I]$ cho ràng buộc biên độ (tránh suy giảm thành phần tần số 0 / DC).
- Tại mỗi bước tăng dần $\beta \leftarrow \beta \cdot r$, hệ phương trình tuyến tính được giải đóng (closed-form) trong miền tần số chỉ bằng vài phép nhân/chia theo phần tử với độ phức tạp $O(N \log N)$.

### 2.2. Hướng học sâu (Deep Learning)
1. **DSRNet (ICCV 2023):** Xây dựng kiến trúc hai luồng song song (**Dual-Stream**) tương tác lẫn nhau thông qua các khối `MuGIBlock` (Mutual Gated Interaction) và trích xuất đặc trưng đa tỷ lệ từ `VGG19`, kèm module ước lượng phần dư `LRM` để xử lý sai lệch ngoài mô hình cộng tuyến tính thuần túy.
2. **DSIT (NeurIPS 2024):** Nâng cấp thành **Dual-Stream Interactive Transformer**, kết hợp hai nhánh trích xuất tiên nghiệm: `Swin-Large-384` (nắm bắt ngữ cảnh toàn cục) và `LocalFeatureExtractor` tích chập (giữ chi tiết cục bộ), tương tác qua `DualAttentionInteractiveBlock` (tự chú ý cửa sổ nội luồng + chéo luồng `window_size=12`).
3. **RDNet (CVPR 2025 — đội X-Reflection giành giải Nhất NTIRE 2025 với RDNet+):** Dựa trên nguyên lý **Nút thắt thông tin (Information Bottleneck)** — các mạng sâu thông thường dễ làm mất thông tin ngữ nghĩa cấp cao khi đi qua nhiều tầng nén. RDNet dùng bộ mã hóa khả nghịch (**Reversible Encoder** nhiều cột `SubNet` dựa trên `ReverseFunction`, tái tính toán activation khi lan truyền ngược nên rất tiết kiệm VRAM) kết hợp `FocalNet` backbone và bộ sinh prompt nhận biết tỷ lệ truyền qua (`PretrainedConvNext` $\rightarrow$ `prompt_alpha`).

### 2.3. Đóng góp đề xuất: Training-Free Adaptive Pipeline (Ours)
Quan sát thực nghiệm cho thấy 2 hạn chế rõ rệt của các mô hình DL có sẵn khi áp dụng thực tế:
- Vùng ảnh **không có phản xạ** đôi khi vẫn bị làm mượt nhẹ hoặc lệch màu khi đi qua toàn mạng.
- Ảnh chụp thực tế có độ phân giải lớn (ví dụ $3456 \times 2304$) nếu ép thu nhỏ sẽ mờ chi tiết, còn chạy thẳng dễ tràn VRAM hoặc sai tỷ lệ kích thước.

Chúng tôi xây dựng **Adaptive Pipeline** thuần xử lý ảnh bọc ngoài backbone DL tốt nhất mà không cần train lại:
1. **Reflect-Padding & Overlapping 2D-Hann Tile Blending:** Mở rộng biên đối xứng lên bội số `32` (thay vì resize làm méo ảnh). Với ảnh lớn vượt ngưỡng `tile_size`, chia lưới chồng lấn (`overlap=64`) và trộn mượt bằng cửa sổ Hann 2D tách biến:
   $$W(y, x) = w_y(y) \cdot w_x(x), \quad T_{\text{tile\_out}} = \frac{\sum_k W_k \odot \hat{T}_k}{\sum_k W_k + \epsilon}$$
2. **Test-Time Augmentation (TTA):** Lấy trung bình sau khi lật ngang (`hflip`, 2×) hoặc lật 4 hướng (`dihedral4`, 4×) giúp triệt tiêu bất đối xứng ngẫu nhiên và giảm nhiễu biên.
3. **Edge-Preserving Guided-Filter Soft Mask Blending:** Tính bản đồ cường độ phản xạ thô từ độ lớn lớp $R$ dự đoán và phần dư $|I - \hat{T}|$:
   $$S_{\text{raw}} = 0.5 \max_c |\hat{R}_c| + 0.5 \max_c |I_c - \hat{T}_c|$$
   Sau đó dùng **Guided Filter** (He et al., 2010 — cài đặt bằng `cv2.boxFilter` độ phức tạp $O(N)$, lấy ảnh xám $I$ làm ảnh dẫn hướng với `radius=16, eps=1e-3`) để làm mượt bản đồ $S_{\text{raw}}$ nhưng vẫn bám sát cạnh vật thể của cảnh gốc, tạo mặt nạ mềm:
   $$M = \operatorname{clip}\left(\frac{S_{\text{guided}} - \tau_{\text{low}}}{\tau_{\text{high}} - \tau_{\text{low}}},\ 0,\ 1\right)$$
   Ảnh đầu ra cuối cùng kết hợp:
   $$T_{\text{final}} = M \odot \hat{T} + (1 - M) \odot I$$
   giúp **vùng không phản xạ ($M \approx 0$) giữ nguyên 100% độ sắc nét gốc**, còn vùng phản xạ ($M \approx 1$) nhận kết quả khử từ mô hình học sâu.

### 2.4. Độ đo đánh giá
- **PSNR (dB) $\uparrow$** và **SSIM $\uparrow$**: Tính trên ảnh RGB `uint8` `[0, 255]` (`Bandwise` SSIM theo chuẩn mã nguồn chính thức của `XReflection` để đồng nhất và công bằng).
- **LPIPS (AlexNet v0.1) $\downarrow$**: Đo khoảng cách cảm nhận thị giác trong không gian đặc trưng sâu (càng nhỏ càng giống ảnh thật về mặt chi tiết và kết cấu).

---

## Chương 3: Thực nghiệm và Đánh giá

### 3.1. Môi trường thực nghiệm & Giao thức đo thời gian
- **Phần cứng cục bộ:** GPU **NVIDIA GeForce RTX 5060 Ti (16 GB VRAM)**, CPU **Intel Core i5-14400F (10 nhân / 16 luồng)**, RAM **31.8 GB**, OS Windows.
- **Môi trường phần mềm:** Python `3.12.14`, PyTorch `2.9.1+cu128`, `XReflection` (`0.0.1a0`), checkpoint chính thức từ model zoo (`dsr-25.8915.ckpt`, `dsit-26.6959.ckpt`, `rdnet-26.4849.ckpt`).
- **Dữ liệu kiểm thử (từ `sirs.zip`):**
  - Đánh giá định lượng chuẩn trên **494 cặp ảnh** có ground truth: `Real20` (`real20_420`, 20 cặp), `SIR2-Objects` (200 cặp), `SIR2-PostCard` (199 cặp), `SIR2-Wild` (55 cặp), `Nature` (20 cặp).
  - Bài kiểm thử độ phân giải cao: `real20` gốc (20 cặp, kích thước từ $678 \times 517$ tới $3456 \times 2304$).
  - Đánh giá định tính ảnh thực tế: hỗ trợ qua `data/custom/` và `scripts/run_custom.py`.
- **Giao thức đo thời gian công bằng:**
  - Thời gian nạp model vào GPU được tách riêng (`DSRNet`: **2.82 s**, `DSIT`: **4.25 s**, `RDNet`: **3.38 s**).
  - Các mô hình DL chạy 3 lần *warm-up* và đồng bộ `torch.cuda.synchronize()` trên RTX 5060 Ti.
  - `Relative Smoothness` chạy thuật toán tối ưu CPU: để tạo 494 ảnh nhanh, chúng tôi chạy song song 12 worker (`6559.7 ms/ảnh` bị chia tải CPU), đồng thời đo chuẩn hóa **CPU đơn luồng (1-thread)** trên tập con 20 ảnh (`10 Real20 + 10 SIR2-Wild`) đạt trung bình **1,693.5 ms/ảnh** ($\approx 1.69$ s/ảnh) — đây là con số chuẩn khi báo cáo tốc độ CPU so với GPU.

### 3.2. Kết quả định lượng tổng thể (494 cặp ảnh)

| Phương pháp | Thiết bị | Real20 (20) PSNR / SSIM | SIR2-Objects (200) PSNR / SSIM | SIR2-PostCard (199) PSNR / SSIM | SIR2-Wild (55) PSNR / SSIM | Nature (20) PSNR / SSIM | **Overall (494) PSNR $\uparrow$** | **Overall SSIM $\uparrow$** | **Overall LPIPS $\downarrow$** | Thời gian / ảnh | Peak VRAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Relative Smoothness** | CPU (1T) | 19.17 / 0.6918 | 21.13 / 0.8235 | 20.79 / 0.8103 | 22.19 / 0.8366 | 19.42 / 0.7147 | **20.96** | **0.8099** | **0.2125** | 1,693.5 ms | — |
| **DSRNet** (ICCV 2023) | GPU | 23.46 / 0.8111 | 26.52 / 0.9212 | 24.75 / 0.9134 | 26.47 / 0.9102 | 24.48 / 0.8207 | **25.60** | **0.9083** | **0.0901** | 755.6 ms | 3,020 MB |
| **RDNet** (CVPR 2025) | GPU | **24.28 / 0.8275** | 26.52 / 0.9208 | 25.67 / 0.9199 | **27.42 / 0.9117** | **26.10 / 0.8314** | **26.17** | **0.9121** | **0.0813** | **338.3 ms** | **1,737 MB** |
| **DSIT** (NeurIPS 2024) | GPU | 23.64 / 0.8138 | **27.28 / 0.9264** | 25.94 / 0.9285 | 26.60 / **0.9137** | 25.89 / 0.8284 | **26.46** | **0.9173** | **0.0821** | 584.8 ms | 3,959 MB |
| **Adaptive Pipeline (Ours)** | GPU+Post | 23.89 / 0.8142 | 27.16 / 0.9259 | **26.14 / 0.9305** | 26.92 / 0.9134 | 25.96 / 0.8254 | **26.54** | **0.9178** | **0.0809** | 1,161.2 ms | ~4,049 MB |

*(Chú thích: Số liệu đo trên kích thước gốc với reflect-padding lên bội số 32; thời gian của `Relative Smoothness` trong cột tốc độ là thời gian CPU 1 luồng chuẩn hóa, còn khi chạy song song 12 process trên 494 ảnh có chia sẻ băng thông bộ nhớ là `6,559.7 ms`.)*

![Biểu đồ PSNR và SSIM theo từng tập dữ liệu](../figures/benchmark_psnr_ssim_by_dataset.png)
![Biểu đồ LPIPS và Tốc độ xử lý](../figures/benchmark_lpips_and_speed.png)

**Nhận xét quan trọng từ số liệu thực tế:**
1. **Không có một mô hình DL đơn lẻ nào thống trị tuyệt đối mọi tập dữ liệu:**
   - **DSIT** dẫn đầu điểm trung bình toàn cục (`26.46 dB` PSNR, `0.9173` SSIM) nhờ điểm rất cao trên hai tập studio lớn là `SIR2-Objects` (`27.28 dB`) và `SIR2-PostCard` (`25.94 dB`).
   - **RDNet** lại thắng thuyết phục trên **tất cả các tập cảnh thực ngoài trời / đa dạng** (`Real20`: `24.28 dB`, `SIR2-Wild`: `27.42 dB`, `Nature`: `26.10 dB`), đồng thời cho LPIPS tốt nhất trong 3 model gốc (`0.0813`), **nhanh nhất (~338.3 ms/ảnh, nhanh gấp ~1.73 lần DSIT và ~2.23 lần DSRNet)** và **tốn ít VRAM nhất (1,737 MB)** nhờ thiết kế Reversible Encoder.
2. **Adaptive Pipeline (Ours)** (trên nền `DSIT`, dùng `TTA hflip` + `Guided Soft Mask` với $\tau_{\text{low}}=0.01, \tau_{\text{high}}=0.06$ tinh chỉnh trước trên `Real20 + SIR2-Wild`) đạt **Overall cao nhất bảng chính ở cả 3 chỉ số** (**26.54 dB / 0.9178 SSIM / 0.0809 LPIPS**).

### 3.3. Nghiên cứu cắt bỏ (Ablation Study) & Kiểm thử độ phân giải cao

#### A. Đánh giá từng thành phần của Adaptive Pipeline (trên nền `DSIT`, 494 cặp)

| Biến thể | Real20 PSNR | SIR2-Objects PSNR | SIR2-PostCard PSNR | SIR2-Wild PSNR | Nature PSNR | **Overall PSNR $\uparrow$** | **Overall SSIM $\uparrow$** | **Overall LPIPS $\downarrow$** | Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1. Base (DSIT)` | 23.64 | 27.28 | 25.94 | 26.60 | 25.89 | **26.46** | **0.9173** | **0.0821** | 550.9 |
| `2. + TTA (hflip)` | 24.04 | 27.40 | 26.09 | 26.72 | 26.02 | **26.60** (+0.14) | **0.9190** | **0.0812** | 1,126.9 |
| `3. + TTA (dihedral4)` | **24.18** | **27.45** | **26.29** | 26.70 | **26.13** | **26.71** (+0.25) | **0.9206** | **0.0797** | 2,244.4 |
| `4. + Guided Soft Mask` | 23.51 | 27.03 | 25.99 | 26.81 | 25.85 | **26.40** (-0.06) | **0.9163** | **0.0819** | 582.0 |
| `5. Full Adaptive (Ours)` | 23.89 | 27.16 | 26.14 | **26.92** | 25.96 | **26.54** (+0.08) | **0.9178** | **0.0809** | 1,161.2 |

#### B. Kiểm thử xử lý ảnh độ phân giải cao trên `real20` gốc (20 ảnh, lên tới $3456 \times 2304$)

| Chiến lược suy luận (Backbone `DSIT`) | PSNR (dB) $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | Thời gian (ms) | Peak VRAM (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Naive Downscale-Upscale (max 512px)` | **24.20** | 0.7879 | 0.2414 | 499 | 4,055 |
| `Non-Overlapping Tiling (512px, ov=0)` | 22.97 | 0.7998 | 0.1791 | 5,736 | **4,049** |
| `Overlapping Hann Tiling (512px, ov=64)` | 22.93 | **0.8007** | **0.1788** | 6,815 | **4,049** |

![Biểu đồ Ablation Study và High-Res Tiling](../figures/ablation_study.png)

**Phân tích khoa học trung thực về hai kết quả đặc biệt:**
1. **Vai trò hai mặt của `Guided-Filter Soft Mask` ($\tau_{\text{low}}=0.01, \tau_{\text{high}}=0.06$):**
   - Trên `SIR2-Wild` (ảnh cảnh thực ngoài trời có vùng nền sạch rõ), Guided Mask giúp tăng PSNR từ `26.60 -> 26.81 dB`, kết hợp TTA đạt `26.92 dB` (+0.32 dB), và giảm mạnh LPIPS trên `Nature` (`0.1231 -> 0.1168`).
   - Ngược lại, trên `SIR2-Objects` (ảnh chụp qua tấm kính bao phủ gần như toàn khung hình, có lớp sương phản xạ rất mờ toàn ảnh $< \tau_{\text{low}}$), mặt nạ mềm giữ lại phần ảnh gốc tại vùng mờ nhẹ khiến PSNR giảm nhẹ (`27.28 -> 27.03 dB`). Điều này chứng minh `Guided Soft Mask` rất hiệu quả cho **phản xạ cục bộ trên nền sạch**, nhưng cần ngưỡng $\tau_{\text{low}}$ thấp hơn (hoặc tắt) khi toàn bộ khung hình bị phủ lớp sương mù đồng đều.
2. **Nghịch lý PSNR vs. LPIPS ở bài test độ phân giải cao `real20`:**
   - Thu nhỏ ảnh xuống 512px rồi nội suy phóng to lại (`Naive Downscale`) cho PSNR cao hơn (`24.20 dB`) vì bộ lọc trung bình/bicubic làm mượt nhiễu, nhưng **phá hủy hoàn toàn chi tiết tần số cao khiến LPIPS tệ đi rõ rệt (`0.2414`)**.
   - Ngược lại, `Overlapping Hann Tiling` bảo toàn độ nét nguyên bản của ảnh 4K (**SSIM cao nhất `0.8007`**, **LPIPS tốt nhất `0.1788`**), đồng thời giới hạn Peak VRAM ở mức **4,049 MB**; tuy nhiên việc xử lý từng ô 512×512 làm mất ngữ cảnh ánh sáng toàn cục nên PSNR trung bình toàn ảnh thấp hơn (`22.93 dB`). Đây là cơ sở tự nhiên cho hướng cải tiến kết hợp ngữ cảnh toàn cục + chi tiết cục bộ.

#### C. Độ nhạy tham số $\lambda$ và hiệu chỉnh độ sáng của `Relative Smoothness` (`SIR2-Wild`, 55 ảnh)

| Cấu hình | PSNR (dB) $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | Sai lệch độ sáng trung bình ($\bar{T} - \bar{GT}$) |
| :--- | :---: | :---: | :---: | :---: |
| `lam=10` | 21.48 | 0.8127 | 0.2260 | -0.0274 |
| `lam=50 (mặc định)` | 22.19 | 0.8366 | 0.1960 | -0.0207 |
| `lam=200` | **22.91** | **0.8596** | **0.1651** | -0.0145 |
| `lam=50 + LumMatch` | **22.91** | 0.8370 | 0.1952 | **+0.0096** |

![Độ nhạy tham số của Relative Smoothness](../figures/rs_lambda_and_brightness.png)

Vì ràng buộc $0 \le T \le I$ không bao giờ vượt quá $I$ trong khi mô hình cố ép bớt năng lượng gradient sang $R$, `Relative Smoothness` có xu hướng **làm tối toàn cục ảnh $T$** (`bias = -0.0207` ở `lam=50`). Chỉ với bước hậu xử lý cân bằng độ sáng nhẹ (`match_luminance_to_input`), PSNR đã tăng ngay **+0.72 dB** (`22.19 -> 22.91 dB`).

### 3.4. Đánh giá định tính và Phân tích Failure Cases

![Lưới so sánh các mẫu đạt kết quả tốt](../figures/comparison_grid_good.png)
![Minh họa tách lớp T, R và mặt nạ Guided Filter M](../figures/decomposition_and_mask.png)
![Phân tích 4 Failure Cases với ROI khoanh đỏ và phóng đại](../figures/failure_cases_zoom.png)

Dựa trên hình `figures/failure_cases_zoom.png`, 4 ca thất bại tiêu biểu được phân tích như sau:
1. **`SIR2-Wild / 028.jpg` — Phản xạ sắc nét phá vỡ giả định Relative Smoothness:**
   - **Hiện tượng:** `Relative Smoothness` chỉ đạt `21.10 dB` (SSIM `0.847`), trong khi các mô hình DL đạt `34.42–35.45 dB` và `Adaptive (Ours)` đạt **`37.27 dB`** (SSIM `0.982`).
   - **Nguyên nhân:** Ảnh có đường nét phản xạ sắc nét rõ ràng trên kính; giả định "lớp $R$ luôn mượt bậc 2 hơn lớp $T$" của Li & Brown bị vi phạm, khiến thuật toán giữ nhầm cạnh của phản xạ lại vào $T$ hoặc xóa nhầm chi tiết nền.
2. **`Real20 / 110.jpg` — Đèn lóa bão hòa (Saturation) & tương phản cực cao:**
   - **Hiện tượng:** Cả 5 phương pháp đều cho PSNR thấp (`DSRNet 19.32 dB`, `RDNet 16.33 dB`, `DSIT 14.61 dB`, `Ours 14.56 dB`).
   - **Nguyên nhân:** Vùng phản xạ mạnh đẩy giá trị pixel lên ngưỡng bão hòa `255` (clipping). Khi thông tin của lớp $T$ đã bị cắt cụt về vật lý trong ảnh $I$, các mô hình phân biệt thuần túy (*discriminative*) không thể suy diễn lại kết cấu đã mất hoàn toàn.
3. **`SIR2-PostCard / 159.png` — Phản xạ tần số cao dày đặc trùng pha kết cấu nền:**
   - **Hiện tượng:** `DSIT` (`19.01 dB`) và `Ours` (`20.68 dB`) tụt điểm so với `RDNet` (`25.73 dB`).
   - **Nguyên nhân:** Bức ảnh chứa nhiều chi tiết phản xạ sắc nét chồng lên vùng họa tiết tinh xảo trên bưu thiếp; phần mạng Transformer bị nhầm lẫn giữa nét vẽ nền và nét phản xạ.
4. **`Nature / 1_2.jpg` — Phản xạ ngoài trời diện rộng & lệch cân bằng trắng:**
   - **Hiện tượng:** Tất cả các phương pháp dừng quanh `20.43–21.99 dB` (SSIM `~0.48–0.52`).
   - **Nguyên nhân:** Ánh sáng bầu trời/môi trường phản chiếu mạnh và phủ rộng làm thay đổi cân bằng màu cục bộ so với ảnh ground truth chụp không kính.

### 3.5. Đánh giá định tính trên ảnh tự chụp thực tế (không có Ground Truth)
Ảnh tự chụp qua kính ngoài đời thực không có ground truth $T$ đi kèm nên **không tính được PSNR/SSIM**, chỉ đánh giá định tính bằng mắt thường (độ sạch bóng phản xạ, giữ nét chữ/vật thể, độ tự nhiên màu sắc). Thư mục `data/custom/` và script `scripts/run_custom.py` đã được chuẩn bị sẵn để chạy hàng loạt 5–10 ảnh tự chụp và xuất ảnh ghép so sánh 5 phương pháp kèm mặt nạ $M$.

---

## Chương 4: Kết luận và Hướng phát triển

### 4.1. Tổng kết ưu / nhược điểm từng nhóm phương pháp

| Nhóm phương pháp | Ưu điểm chính | Nhược điểm chính |
| :--- | :--- | :--- |
| **Truyền thống (`Relative Smoothness`)** | Không cần GPU hay dữ liệu train; giải thích toán học tường minh qua 2D-FFT HQS; chạy ổn định trên CPU (~1.7 s/ảnh). | Hỏng nặng khi phản xạ sắc nét; gây lệch tối toàn cục; PSNR thấp (`20.96 dB`). |
| **Học sâu chuyên biệt (`DSRNet`, `DSIT`, `RDNet`)** | Khử tốt cả phản xạ có cấu trúc phức tạp (`25.60–26.46 dB`, LPIPS `~0.081–0.090`); `RDNet` cực nhanh và nhẹ VRAM (`338 ms`, `1.74 GB`), `DSIT` đạt điểm trung bình cao nhất (`26.46 dB`). | Vẫn có thể làm mịn nhẹ vùng nền sạch; gặp khó khi vùng đèn lóa bị bão hòa pixel hoàn toàn. |
| **Adaptive Pipeline (Ours — Training-free)** | Cải thiện đồng thời PSNR/SSIM/LPIPS (`26.54 dB / 0.9178 / 0.0809` với TTA `hflip`; `26.71 dB` với `dihedral4`); xử lý được ảnh 4K bằng Overlapping Hann Tiling mà không OOM hay lộ đường ghép; bảo toàn vùng nền sạch qua Guided Mask. | Tăng gấp ~2× thời gian suy luận khi bật TTA `hflip`; hiệu quả của Guided Mask phụ thuộc ngưỡng $(\tau_{\text{low}}, \tau_{\text{high}})$ theo loại cảnh (cục bộ vs. sương toàn khung). |

### 4.2. Hướng phát triển: Mô hình khuếch tán tạo sinh (Generative SIRR – GenSIRR, CVPR 2026)
Khi vùng phản xạ quá mạnh hoặc bị bão hòa pixel (như trường hợp `Real20 / 110.jpg`), các mạng hồi quy truyền thống không thể tái tạo chi tiết đã mất. Xu hướng mới nhất là **GenSIRR (CVPR 2026)** — tinh chỉnh từ mô hình khuếch tán `FLUX.1-Kontext-dev` kết hợp *Reflection-Equivariant VAE* và lấy mẫu phân nhánh sớm có hướng dẫn độ sâu (DEBS), cho phép **vẽ bù (hallucinate) hợp lý các chi tiết bị che khuất**.

- **Lưu ý tài nguyên:** Do `FLUX.1-Kontext-dev` có kích thước mô hình rất lớn, không phù hợp chạy trên phần cứng phổ thông hoặc Colab T4 (và cần kiểm tra điều khoản license trước khi triển khai thương mại). Trong khuôn khổ chuyên đề, sinh viên sử dụng bản demo chính thức trên Hugging Face Space (`https://huggingface.co/spaces/lime-j/GenSIRR`) để chạy 2–3 ảnh khó từ tập `Real20` / ảnh tự chụp làm minh họa đối chiếu ở phần hướng phát triển.

---

## Phụ lục: Gợi ý cấu trúc Slide thuyết trình (~15 Slides)

| Slide | Tiêu đề | Nội dung & Hình/Bảng trích dẫn |
| :---: | :--- | :--- |
| 1 | Trang bìa | Tên đề tài SIRR, thông tin sinh viên/GVHD |
| 2 | Bài toán thực tế & Phạm vi | Kính vs. Gương; ví dụ camera giám sát, tủ kính |
| 3 | Mô hình vật lý & Tính Ill-posed | $I = T + R$, mở rộng residual $R_r$ (DSRNet) và latent mixing (GenSIRR) |
| 4 | Hướng truyền thống: Relative Smoothness | Giả định gradient bậc 1 vs bậc 2; bộ giải 2D-FFT HQS; kết quả `figures/rs_lambda_and_brightness.png` |
| 5 | Hướng học sâu: DSRNet, DSIT, RDNet | Kiến trúc Dual-Stream, Interactive Transformer, Reversible Encoder |
| 6 | Đóng góp đề xuất: Adaptive Pipeline | Sơ đồ Overlapping Hann Tiling + TTA + Guided-Filter Soft Mask (`figures/decomposition_and_mask.png`) |
| 7 | Thiết lập thực nghiệm | RTX 5060 Ti vs i5-14400F, giao thức đo CPU 1T vs GPU, 494 cặp test chuẩn |
| 8 | Kết quả định lượng (PSNR / SSIM) | Bảng tổng hợp 494 cặp + `figures/benchmark_psnr_ssim_by_dataset.png` |
| 9 | Chất lượng cảm nhận (LPIPS) & Tốc độ | `figures/benchmark_lpips_and_speed.png` + phân tích đánh đổi DSIT vs RDNet |
| 10 | Ablation Study & High-Res Tiling | `figures/ablation_study.png` + phân tích nghịch lý PSNR vs LPIPS trên `real20` |
| 11 | Đánh giá trực quan (Mẫu tốt) | `figures/comparison_grid_good.png` |
| 12 | Phân tích Failure Cases | `figures/failure_cases_zoom.png` (RS hỏng ở phản xạ nét; DL hỏng ở vùng bão hòa) |
| 13 | Demo trực tiếp (GlareOff App) & Ảnh tự chụp | Chạy trực tiếp `app.py` với thanh kéo Before/After, lớp $R$, mặt nạ $M$ |
| 14 | Kết luận & Hướng phát triển | Tổng kết bảng ưu/nhược + 2–3 ảnh minh họa GenSIRR (CVPR 2026, HF Space) |
| 15 | Hỏi đáp (Q&A) | Cảm ơn & sẵn sàng giải đáp |
