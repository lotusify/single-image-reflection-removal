**HỌC VIỆN CÔNG NGHỆ BƯU CHÍNH VIỄN THÔNG**

**KHOA ĐA PHƯƠNG TIỆN**

**----------***----------**

**BÁO CÁO CUỐI KỲ**

**MÔN HỌC: XỬ LÝ ẢNH VÀ VIDEO**

**Đề tài: Khử phản xạ kính từ ảnh đơn (SIRR)** 

| **Sinh viên thực hiện:** | Đặng Hữu Trung - B23DCPT324 Nguyễn Quang Điền - B23DCPT064 Vũ Duy Mạnh - B23DCPT216 |
| ---: | --- |
| **Giảng viên phụ trách:** | Vũ Hữu Tiến |

HÀ NỘI - 2026

# **TÓM TẮT**

Khi chụp ảnh xuyên qua bề mặt kính (cửa sổ, tủ kính trưng bày, kính xe hơi, camera giám sát), ảnh quan sát được thường bị pha trộn giữa cảnh nền cần giữ lại (lớp truyền qua - Transmission layer, T) và hình ảnh phản xạ ngoài ý muốn (lớp phản xạ - Reflection layer, R). Bài toán Khử phản xạ kính từ ảnh đơn (Single Image Reflection Removal - SIRR) mang tính bất định ngược (ill-posed) nghiêm trọng vì từ một ảnh đầu vào I phải khôi phục đồng thời hai ảnh ẩn T và R.

Trong chuyên đề này, chúng tôi triển khai và đánh giá hệ thống trên 494 cặp ảnh thực tế có ảnh chuẩn (ground truth) tổng hợp từ 5 tập chuẩn (Real20, SIR2-Objects, SIR2-PostCard, SIR2-Wild, Nature), cùng 20 ảnh độ phân giải gốc (real20, lên tới 3456 × 2304 điểm ảnh) và các ảnh chụp thực tế bằng điện thoại qua 4 phương pháp đại diện từ cổ điển đến hiện đại: (1) Relative Smoothness (Li & Brown, CVPR 2014 - tối ưu 2D-FFT Half-Quadratic Splitting trên CPU); (2) DSRNet (Hu & Guo, ICCV 2023 - mạng hai luồng kết hợp thành phần residual học được); (3) DSIT (NeurIPS 2024 - Dual-Stream Interactive Transformer); và (4) RDNet (CVPR 2025 - mạng mã hóa khả nghịch Reversible Decoupling Network; phiên bản cải tiến RDNet+ của đội X-Reflection giành giải Nhất NTIRE 2025). Chuyên đề sử dụng các trọng số đã huấn luyện sẵn từ bộ công cụ XReflection, không huấn luyện lại mạng học sâu từ đầu.

Từ phân tích điểm yếu của các mô hình hiện có (nhiễu nhẹ vùng nền sạch không phản xạ, quá tải VRAM hoặc mờ chi tiết khi xử lý ảnh độ phân giải cao), chúng tôi đề xuất Adaptive Pipeline - một quy trình hậu xử lý ảnh không cần huấn luyện lại (training-free) kết hợp: Overlapping 2D-Hann Tiling, Test-Time Augmentation (TTA), lọc lặp đa lượt (Multi-Pass Refinement) và mặt nạ mềm giữ cạnh Guided-Filter Soft Mask. Kết quả thực nghiệm cho thấy trên 494 cặp ảnh, Adaptive Pipeline trên nền DSIT đạt PSNR 26,54 dB, SSIM 0,9178 và LPIPS 0,0809 (cải thiện đồng thời cả 3 độ đo so với các mô hình đơn lẻ trong bảng chính), trong khi cấu hình DSIT + TTA (dihedral4) đạt tới 26,71 dB / 0,9206 / 0,0797. Trên tập ảnh 4K real20, Overlapping Hann Tiling giới hạn đỉnh VRAM ở 4.049 MB và cải thiện mạnh LPIPS (0,1788 so với 0,2414 của phương pháp thu nhỏ ảnh).

**MỤC LỤC VÀ DANH MỤC**

### Danh mục các từ viết tắt

**Bảng 0.1.** Danh mục các từ viết tắt sử dụng trong báo cáo

| **Từ viết tắt** | **Thuật ngữ tiếng Anh** | **Nghĩa tiếng Việt** |
| :---: | --- | --- |
| SIRR | Single Image Reflection Removal | Khử phản xạ kính từ ảnh đơn |
| PSNR | Peak Signal-to-Noise Ratio | Tỷ số tín hiệu cực đại trên nhiễu (dB) |
| SSIM | Structural Similarity Index Measure | Chỉ số tương đồng cấu trúc |
| LPIPS | Learned Perceptual Image Patch Similarity | Khoảng cách cảm nhận thị giác học sâu |
| FFT / HQS | Fast Fourier Transform / Half-Quadratic Splitting | Biến đổi Fourier nhanh / Tách nửa bậc hai |
| TTA | Test-Time Augmentation | Tăng cường dữ liệu tại thời điểm suy luận |
| VRAM | Video Random Access Memory | Bộ nhớ đồ họa của GPU |
| DL / VAE | Deep Learning / Variational Autoencoder | Học sâu / Bộ tự mã hóa biến phân |
| ROI | Region of Interest | Vùng quan tâm (cắt phóng đại) |
| SPA | Single-Page Application | Ứng dụng web trang đơn |

### Danh mục bảng biểu

Bảng 0.1. Danh mục các từ viết tắt sử dụng trong báo cáo

Bảng 3.1. Kết quả PSNR (dB) và SSIM theo từng tập dữ liệu chuẩn (494 cặp ảnh)

Bảng 3.2. Tổng hợp chất lượng toàn cục, tốc độ suy luận và bộ nhớ VRAM (494 cặp ảnh)

Bảng 3.3. Kết quả nghiên cứu cắt bỏ (Ablation Study) trên nền DSIT (494 cặp ảnh)

Bảng 3.4. Kiểm thử xử lý ảnh độ phân giải cao trên tập real20 gốc (lên tới 3456 × 2304 px)

Bảng 3.5. Độ nhạy tham số λ và hiệu chỉnh độ sáng của Relative Smoothness trên SIR2-Wild

Bảng 4.1. Tổng kết so sánh ưu điểm và nhược điểm của các nhóm phương pháp

### Danh mục hình vẽ

Hình 2.1. Minh họa tách lớp ảnh đầu vào I thành T, R và bản đồ mặt nạ mềm Guided Filter M

Hình 3.1. So sánh PSNR (dB) và SSIM của 5 phương pháp trên 5 tập dữ liệu chuẩn

Hình 3.2. So sánh khoảng cách cảm nhận LPIPS (AlexNet) và thời gian xử lý trung bình

Hình 3.3. Kết quả Ablation Study của Adaptive Pipeline và kiểm thử Tiling trên ảnh 4K real20

Hình 3.4. Ảnh hưởng của tham số λ và bước hiệu chỉnh độ sáng trên Relative Smoothness

Hình 3.5. Lưới so sánh trực quan 5 phương pháp trên các mẫu khử phản xạ tốt

Hình 3.6. Phân tích 4 trường hợp thất bại tiêu biểu với vùng ROI phóng đại

## **CHƯƠNG 1: TỔNG QUAN BÀI TOÁN KHỬ PHẢN XẠ KÍNH TỪ ẢNH ĐƠN**

### 1.1. Đặt vấn đề và tính cấp thiết

Trong nhiếp ảnh thực tế và thị giác máy tính, việc ghi nhận hình ảnh xuyên qua các bề mặt kính là tình huống diễn ra rất phổ biến: chụp hiện vật qua tủ kính bảo tàng, chụp sản phẩm qua kính cửa hàng, camera giám sát đặt trong nhà nhìn ra ngoài, hay camera hỗ trợ lái xe đặt phía sau kính chắn gió ô tô. Do tính chất quang học bán phản xạ của kính, ảnh thu được không chỉ chứa cảnh phía sau kính mà còn bị chồng lấp bởi hình ảnh phản chiếu từ môi trường phía trước. Hiện tượng này làm suy giảm mạnh độ tương phản, che khuất chi tiết quan trọng và ảnh hưởng xấu đến các tác vụ thị giác phía sau như nhận diện vật thể hay đọc văn bản.

### 1.2. Phạm vi nghiên cứu: Phân biệt Khử phản xạ kính và Phân đoạn gương/kính

Để đảm bảo tính nhất quán về bản chất vật lý và tránh làm loãng phạm vi chuyên đề, cần phân biệt rõ hai bài toán thường bị nhầm lẫn:

- **Khử phản xạ kính (SIRR - phạm vi chuyên đề):** Kính là môi trường bán phản xạ, vừa cho ánh sáng từ cảnh nền phía sau truyền qua (T) vừa phản xạ một phần ánh sáng phía trước (R). Mục tiêu của SIRR là tách và loại bỏ lớp R để khôi phục lớp T sạch nhất có thể.
- **Phân đoạn gương/kính (Mirror/Glass Segmentation - ngoài phạm vi):** Các mô hình như MirrorNet hay GDNet chỉ thực hiện định vị mặt nạ nhị phân chứa bề mặt gương hoặc kính, không giải quyết bài toán tách lớp xuyên thấu. Chuyên đề này tập trung hoàn toàn vào SIRR trên bề mặt kính.

### 1.3. Mô hình vật lý hình thành ảnh phản xạ và tính Ill - Posed

Mô hình hình thành ảnh tuyến tính cơ bản của bài toán khử phản xạ kính từ ảnh đơn được biểu diễn dưới dạng tổng của hai lớp ảnh:

*I = T + R*        (1.1)

trong đó I ∈ ℝ^(H×W×3) là ảnh quan sát được, T là lớp truyền qua cần khôi phục và R là lớp phản xạ ngoài ý muốn. Trong trường hợp tổng quát có xét đến hệ số truyền qua α và hệ số phản xạ β của bề mặt kính, mô hình được viết lại thành:

*I = αT + βR*        (1.2)

Về mặt toán học, bài toán SIRR mang tính bất định ngược (ill-posed) nghiêm trọng: tại mỗi điểm ảnh ta chỉ có 1 phương trình quan sát (3 kênh màu RGB) nhưng phải tìm đồng thời 2 ẩn vector là T và R (số ẩn gấp đôi số phương trình). Vì vậy, mọi phương pháp giải quyết SIRR đều buộc phải bổ sung các tiên nghiệm (priors) về thống kê ảnh tự nhiên hoặc học phân phối từ tập dữ liệu lớn.

Các thế hệ mạng học sâu gần đây đã mở rộng mô hình (1.1) nhằm mô phỏng sát hơn quang học thực tế. Cụ thể, DSRNet (ICCV 2023) [6] bổ sung thành phần phần dư học được Rᵣ để hấp thụ các sai lệch phi tuyến như suy giảm ánh sáng theo góc chụp, tán xạ trên kính và bão hòa điểm ảnh:

*I = T + R + Rᵣ*        (1.3)

Trong khi đó, xu hướng tạo sinh mới nhất như GenSIRR (CVPR 2026) [11] chuyển mô hình trộn hệ số α sang không gian tiềm ẩn (latent space) thông qua bộ tự mã hóa biến phân Reflection-Equivariant VAE trên nền mô hình khuếch tán FLUX.1-Kontext-dev.

### 1.4. Mục tiêu và đóng góp chính của chuyên đề

Chuyên đề hướng đến triển khai, đối chứng công bằng và cải tiến quy trình khử phản xạ kính thực tiễn với 4 đóng góp chính: (1) Cài đặt hoàn chỉnh thuật toán cổ điển Relative Smoothness [1] (2D-FFT HQS) có sửa lỗi suy giảm thành phần DC và hiệu chỉnh độ sáng; (2) Xây dựng wrapper suy luận ảnh đơn thống nhất cho 3 mô hình SOTA (DSRNet [6], DSIT [7], RDNet [8]) trên bộ công cụ XReflection [10] (do thư viện gốc chưa có script inference 1 ảnh); (3) Đề xuất Adaptive Pipeline (training-free) giúp tăng đồng thời PSNR/SSIM/LPIPS và xử lý mượt ảnh độ phân giải 4K không tràn VRAM; và (4) Xây dựng ứng dụng web demo trực quan GlareOff (React + FastAPI) kèm đánh giá chuyên sâu cả trên 494 cặp ảnh chuẩn lẫn ảnh chụp thực tế bằng điện thoại.

## **CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ PHƯƠNG PHÁP NGHIÊN CỨU**

### 2.1. Phương pháp truyền thống: Độ mượt tương đối (Relative Smoothness - CVPR 2014)

Phương pháp Relative Smoothness do Li & Brown đề xuất tại CVPR 2014 [1] khai thác một tiên nghiệm vật lý phổ biến khi chụp gần kính: máy ảnh lấy nét vào cảnh nền T phía sau kính nên T có các biên sắc nét (gradient bậc 1 thưa, phân bố đuôi dài - long-tail), trong khi ảnh phản xạ R = I - T thường nằm ngoài khoảng lấy nét nên bị mờ (độ biến thiên gradient bậc 2 nhỏ). Hàm mục tiêu tối ưu hóa được phát biểu như sau:

*min_{L₁}  ∑ₚ ρ(∇L₁(p)) + λ ‖∇²(I − L₁)‖₂²    với   0 ≤ L₁ ≤ I*        (2.1)

trong đó L₁ đại diện cho lớp truyền qua T, L₂ = I - L₁ là lớp phản xạ R, hàm phạt ρ(·) khuyến khích độ thưa gradient bậc 1, và tham số λ kiểm soát mức độ mượt bậc 2 của lớp phản xạ.

Để giải bài toán (2.1) nhanh và ổn định trên CPU, thuật toán áp dụng kỹ thuật tách nửa bậc hai (Half-Quadratic Splitting - HQS) kết hợp biến đổi Fourier nhanh 2 chiều (2D-FFT) với độ phức tạp O(N log N) mỗi vòng lặp. Trong cài đặt thực tế (src/methods/relative_smoothness.py), chúng tôi bổ sung biến phụ ràng buộc hộp w_box = clip(L₁, 0, I) với trọng số γ = 2,0 nhằm khắc phục triệt để lỗi triệt tiêu thành phần tần số 0 (DC) của phép chia Fourier, đồng thời cung cấp bước hậu xử lý cân bằng độ sáng (match_luminance_to_input) để bù lại xu hướng làm tối toàn cục do điều kiện 0 ≤ L₁ ≤ I.

### 2.2. Các phương pháp học sâu tiên tiến (Deep Learning SIRR)

#### 2.2.1. DSRNet (Hu & Guo, ICCV 2023)

DSRNet [6] (Dual-Stream Reflection Removal Network, checkpoint dsr-25.8915.ckpt, dung lượng 1,54 GB) thiết kế kiến trúc hai luồng song song tương tác lẫn nhau thông qua các khối MuGIBlock (Mutual Gated Interaction), khai thác đặc trưng ngữ nghĩa đa tỷ lệ từ mạng VGG19 và tích hợp module ước lượng phần dư học được LRM theo mô hình (1.3) để xử lý các sai lệch phi tuyến.

#### 2.2.2. DSIT (NeurIPS 2024)

DSIT [7] (Dual-Stream Interactive Transformer, checkpoint dsit-26.6959.ckpt, dung lượng 2,30 GB) nâng cấp cơ chế tương tác hai luồng lên kiến trúc Transformer. Mạng kết hợp hai nhánh trích xuất tiên nghiệm bổ trợ: Swin-Large-384 (nắm bắt ngữ cảnh toàn cục tầm xa) và LocalFeatureExtractor tích chập (bảo toàn chi tiết cục bộ), sau đó trao đổi thông tin hai chiều qua các khối DualAttentionInteractiveBlock với cửa sổ chú ý window_size = 12.

#### 2.2.3. RDNet (CVPR 2025 - Giải Nhất NTIRE 2025 với RDNet+)

RDNet [8] (Reversible Decoupling Network, checkpoint rdnet-26.4849.ckpt, dung lượng 3,22 GB) giải quyết hiện tượng nút thắt thông tin (Information Bottleneck) khiến các mạng sâu thông thường dễ làm mất ngữ nghĩa cấp cao qua nhiều tầng nén. RDNet sử dụng bộ mã hóa khả nghịch nhiều cột (Reversible Encoder với SubNet dựa trên ReverseFunction, giúp tiết kiệm đáng kể VRAM), kết hợp khung FocalNet và bộ sinh prompt nhận biết tỷ lệ truyền qua (PretrainedConvNext → prompt_alpha). Phiên bản mở rộng RDNet+ của đội X-Reflection (phát triển từ RDNet trên bộ công cụ XReflection [10]) đã giành giải Nhất tại thử thách NTIRE 2025 Single Image Reflection Removal in the Wild [9].

Về mặt kỹ thuật triển khai, do bộ công cụ XReflection [10] gốc chưa hoàn thiện script suy luận cho một ảnh đơn lẻ, chúng tôi đã xây dựng lớp bọc thống nhất XReflectionModelWrapper (src/methods/xreflection_wrapper.py) tự động mở rộng biên đối xứng (reflect-padding) lên bội số 32 rồi cắt trả về kích thước gốc, đồng thời xử lý triệt để các lỗi nội bộ của thư viện gốc (lỗi đảo ngược tại chỗ danh sách channels trong RDNet, lỗi DSIT.train() trả về None, và lỗi nạp Swin backbone).

### 2.3. Đóng góp đề xuất: Training-Free Adaptive Pipeline

Qua quan sát thực nghiệm, các mô hình học sâu có sẵn vẫn tồn tại hai hạn chế lớn khi triển khai thực tế: (i) vùng ảnh không bị phản xạ đôi khi vẫn bị làm mịn nhẹ hoặc sai lệch tông màu; và (ii) ảnh chụp độ phân giải cao (tới 4K) nếu thu nhỏ sẽ mất chi tiết tần số cao, còn suy luận trực tiếp dễ tràn bộ nhớ GPU. Chúng tôi đề xuất Adaptive Pipeline thuần xử lý ảnh không cần huấn luyện lại gồm 3 cơ chế phối hợp:

#### 2.3.1. Reflect-Padding và Overlapping 2D-Hann Tile Blending

Với ảnh vượt ngưỡng kích thước tile_size, ảnh được chia thành các ô chồng lấn (overlap = 64 px) và trộn mượt bằng cửa sổ Hann 2 chiều tách biến để triệt tiêu hoàn toàn đường ghép nối giữa các ô:

*W(y, x) = wᵧ(y) · wₓ(x),     T_out = (∑ₖ Wₖ ⊙ T̂ₖ) / (∑ₖ Wₖ + ε)*        (2.2)

#### 2.3.2. Test-Time Augmentation (TTA) và Lọc lặp đa lượt (Multi-Pass)

TTA trung bình hóa kết quả dự đoán trên các phép biến đổi đối xứng hình học (hflip - 2 lượt hoặc dihedral4 - 4 lượt), giúp triệt tiêu sai số bất đối xứng và tăng ổn định biên ảnh. Ngoài ra, trong môi trường ứng dụng tương tác thực tế, pipeline hỗ trợ tùy chọn chạy lặp đa lượt (passes = 1..3) để tăng độ sạch trên các ảnh điện thoại có phản xạ mạnh.

#### 2.3.3. Mặt nạ mềm giữ cạnh bằng Bộ lọc dẫn hướng (Guided-Filter Soft Mask)

Để bảo toàn 100% độ sắc nét gốc tại các vùng không có phản xạ, chúng tôi tính bản đồ cường độ phản xạ thô S_raw từ biên độ lớp phản xạ dự đoán R̂ và phần dư |I − T̂|:

*S_raw = 0,5 · max_c |R̂_c| + 0,5 · max_c |I_c − T̂_c|*        (2.3)

Sau đó áp dụng Bộ lọc dẫn hướng (Guided Filter - He et al., 2010/2013) [2] cài đặt thuần OpenCV bằng cv2.boxFilter với độ phức tạp tuyến tính O(N) (lấy ảnh xám của I làm ảnh dẫn hướng, bán kính radius = 16, ε = 10⁻³) để tạo bản đồ S_guided bám sát cạnh vật thể gốc, rồi chuẩn hóa thành mặt nạ mềm M ∈ [0, 1] và trộn ảnh đầu ra:

*M = clip((S_guided − τ_low) / (τ_high − τ_low), 0, 1)*        (2.4)

*T_final = M ⊙ T̂ + (1 − M) ⊙ I*        (2.5)

![Hình 2.1](../figures/decomposition_and_mask.png)

**Hình 2.1.** Minh họa tách lớp ảnh đầu vào I thành lớp truyền qua T, lớp phản xạ R và bản đồ mặt nạ mềm Guided Filter M.

### 2.4. Các độ đo đánh giá chất lượng ảnh

- **PSNR (Peak Signal-to-Noise Ratio, dB ↑) và SSIM (Structural Similarity ↑):** Được tính trên ảnh RGB 8-bit [0, 255] theo đúng chuẩn Bandwise SSIM trong mã nguồn chính thức của XReflection [10] để đảm bảo so sánh nhất quán với công bố khoa học.
- **LPIPS (AlexNet v0.1 ↓):** Đo khoảng cách cảm nhận thị giác trong không gian đặc trưng sâu của mạng AlexNet [5]; giá trị càng thấp chứng tỏ kết cấu và độ sắc nét càng gần ảnh thật trong mắt người xem.

## **CHƯƠNG 3: THỰC NGHIỆM, ĐÁNH GIÁ VÀ TRIỂN KHAI HỆ THỐNG**

### 3.1. Môi trường phần cứng, phần mềm và bộ dữ liệu thực nghiệm

- **Phần cứng cục bộ:** GPU NVIDIA GeForce RTX 5060 Ti (16 GB VRAM, kiến trúc Blackwell sm_120), CPU Intel Core i5-14400F (10 nhân / 16 luồng), RAM 31,8 GB, hệ điều hành Windows.
- **Môi trường phần mềm:** Python 3.12.14 (môi trường ảo độc lập), PyTorch 2.9.1+cu128, Torchvision 0.24.1+cu128, XReflection 0.0.1a0 [10], OpenCV, scikit-image và LPIPS (v0.1, backbone AlexNet) [5].
- **Bộ dữ liệu kiểm thử (từ sirs.zip chuẩn):** Gồm 494 cặp ảnh có ground truth thuộc 5 tập chuẩn: Real20 [4] (real20_420, 20 cặp), SIR2-Objects (200 cặp), SIR2-PostCard (199 cặp), SIR2-Wild (55 cặp) thuộc bộ SIR² [3] và Nature (20 cặp); bổ sung 20 ảnh độ phân giải gốc real20 (kích thước từ 678 × 517 đến 3456 × 2304 px) cho bài kiểm thử 4K, cùng ảnh chụp thực tế bằng điện thoại để đánh giá định tính.
- **Giao thức đo thời gian công bằng:** Thời gian nạp mô hình vào GPU được tách riêng (DSRNet: 2,82 s; DSIT: 4,25 s; RDNet: 3,38 s). Mọi mô hình học sâu đều chạy 3 lượt làm nóng (warm-up) và đồng bộ torch.cuda.synchronize(). Đối với Relative Smoothness chạy CPU, bên cạnh chế độ chạy song song 12 tiến trình (6.559,7 ms/ảnh do chia tải băng thông), chúng tôi đo chuẩn hóa trên 1 luồng CPU (1-thread) với tập con 20 ảnh (10 Real20 + 10 SIR2-Wild) đạt trung bình 1.693,5 ms/ảnh (~1,69 giây/ảnh) để báo cáo công bằng.

### 3.2. Kết quả định lượng tổng thể trên 494 cặp ảnh

Để trình bày rõ ràng trên khổ giấy A4, kết quả định lượng trên toàn bộ 494 cặp ảnh được trình bày qua Bảng 3.1 (chi tiết PSNR/SSIM theo từng tập dữ liệu) và Bảng 3.2 (tổng hợp chất lượng toàn cục kèm LPIPS, tốc độ suy luận và đỉnh VRAM).

**Bảng 3.1.** Kết quả PSNR (dB) và SSIM theo từng tập dữ liệu chuẩn (494 cặp ảnh)

| **Phương pháp** | **Real20** **(20)** | **SIR2-Obj** **(200)** | **SIR2-Post** **(199)** | **SIR2-Wild** **(55)** | **Nature** **(20)** | **Overall** **(494)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Relative Smoothness | 19,17 (0,6918) | 21,13 (0,8235) | 20,79 (0,8103) | 22,19 (0,8366) | 19,42 (0,7147) | 20,96 (0,8099) |
| DSRNet (ICCV 2023) | 23,46 (0,8111) | 26,52 (0,9212) | 24,75 (0,9134) | 26,47 (0,9102) | 24,48 (0,8207) | 25,60 (0,9083) |
| RDNet (CVPR 2025) | **24,28** **(0,8275)** | 26,52 (0,9208) | 25,67 (0,9199) | **27,42** **(0,9117)** | **26,10** **(0,8314)** | 26,17 (0,9121) |
| DSIT (NeurIPS 2024) | 23,64 (0,8138) | **27,28** **(0,9264)** | 25,94 (0,9285) | 26,60 (0,9137) | 25,89 (0,8284) | 26,46 (0,9173) |
| **Adaptive Pipeline** | 23,89 (0,8142) | 27,16 (0,9259) | **26,14** **(0,9305)** | 26,92 (0,9134) | 25,96 (0,8254) | **26,54** **(0,9178)** |

*Nguồn: Kết quả thực nghiệm trên 494 cặp ảnh chuẩn; mỗi ô hiển thị PSNR (dB) ở dòng trên và SSIM trong ngoặc ở dòng dưới. Giá trị in đậm là tốt nhất mỗi cột.*

**Bảng 3.2.** Tổng hợp chất lượng toàn cục, tốc độ suy luận và bộ nhớ VRAM (494 cặp ảnh)

| **Phương pháp** | **Thiết bị** | **PSNR ↑** **(dB)** | **SSIM ↑** | **LPIPS ↓** | **Thời gian** **(ms/ảnh)** | **Peak VRAM** **(MB)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Relative Smoothness | CPU (1T) | 20,96 | 0,8099 | 0,2125 | 1.693,5 | — |
| DSRNet (ICCV 2023) | GPU | 25,60 | 0,9083 | 0,0901 | 755,6 | 3.020 |
| RDNet (CVPR 2025) | GPU | 26,17 | 0,9121 | 0,0813 | **338,3** | **1.737** |
| DSIT (NeurIPS 2024) | GPU | 26,46 | 0,9173 | 0,0821 | 584,8 | 3.959 |
| **Adaptive Pipeline** | GPU+Post | **26,54** | **0,9178** | **0,0809** | 1.161,2 | ~4.049 |

*Nguồn: Thực nghiệm trên RTX 5060 Ti 16 GB (GPU) và Core i5-14400F (CPU 1 luồng chuẩn hóa). Cấu hình Adaptive Pipeline: DSIT + TTA (hflip) + Guided Soft Mask (τ_low = 0,01; τ_high = 0,06).*

![Hình 3.1](../figures/benchmark_psnr_ssim_by_dataset.png)

**Hình 3.1.** *So sánh PSNR (dB) và SSIM của 5 phương pháp trên 5 tập dữ liệu chuẩn và trung bình toàn cục.*

![Hình 3.2](../figures/benchmark_lpips_and_speed.png)

**Hình 3.2.** *So sánh khoảng cách cảm nhận thị giác LPIPS (AlexNet) và thời gian xử lý trung bình mỗi ảnh.*

Từ Bảng 3.1 và Bảng 3.2, có thể rút ra hai nhận xét khoa học quan trọng: Thứ nhất, không có một mô hình học sâu đơn lẻ nào thống trị tuyệt đối mọi loại cảnh — DSIT dẫn đầu trung bình toàn cục (26,46 dB / 0,9173 SSIM) nhờ đạt điểm rất cao trên hai tập chụp trong phòng thí nghiệm có kích thước lớn là SIR2-Objects (27,28 dB) và SIR2-PostCard (25,94 dB); ngược lại, RDNet thắng thuyết phục trên toàn bộ các tập cảnh thực ngoài trời (Real20: 24,28 dB, SIR2-Wild: 27,42 dB, Nature: 26,10 dB), đồng thời đạt LPIPS tốt nhất trong 3 mô hình gốc (0,0813), chạy nhanh nhất (338,3 ms/ảnh - nhanh gấp 1,73 lần DSIT và 2,23 lần DSRNet) và tiêu thụ ít VRAM nhất (1.737 MB). Thứ hai, Adaptive Pipeline đạt điểm tổng thể cao nhất bảng chính ở đồng thời cả 3 chỉ số (26,54 dB / 0,9178 SSIM / 0,0809 LPIPS).

### 3.3. Nghiên cứu cắt bỏ (Ablation Study) và kiểm thử chuyên sâu

#### 3.3.1. Đánh giá từng thành phần của Adaptive Pipeline

**Bảng 3.3.** Kết quả nghiên cứu cắt bỏ (Ablation Study) trên nền DSIT (494 cặp ảnh)

| **Biến thể** | **Real20** | **Objects** | **PostCard** | **Wild** | **Nature** | **Overall** **PSNR ↑** | **Overall** **SSIM ↑** | **LPIPS ↓ /** **Time(ms)** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Base (DSIT) | 23,64 | 27,28 | 25,94 | 26,60 | 25,89 | 26,46 | 0,9173 | 0,0821 550,9 |
| 2. + TTA (hflip) | 24,04 | 27,40 | 26,09 | 26,72 | 26,02 | 26,60 | 0,9190 | 0,0812 1.126,9 |
| 3. + TTA (dihedral4) | **24,18** | **27,45** | **26,29** | 26,70 | **26,13** | **26,71** | **0,9206** | **0,0797** **2.244,4** |
| 4. + Guided Mask | 23,51 | 27,03 | 25,99 | 26,81 | 25,85 | 26,40 | 0,9163 | 0,0819 582,0 |
| **5. Full Adaptive** | 23,89 | 27,16 | 26,14 | **26,92** | 25,96 | 26,54 | 0,9178 | 0,0809 1.161,2 |

*Nguồn: Kết quả thực nghiệm trên 494 cặp ảnh*

Bảng 3.3 cho thấy vai trò hai mặt rất rõ của Guided-Filter Soft Mask (τ_low = 0,01; τ_high = 0,06): trên tập cảnh thực ngoài trời SIR2-Wild có vùng nền sạch rõ ràng, mặt nạ mềm giúp tăng PSNR từ 26,60 lên 26,81 dB (kết hợp TTA đạt 26,92 dB, +0,32 dB) và cải thiện mạnh LPIPS trên Nature (0,1231 → 0,1168). Ngược lại, trên tập studio SIR2-Objects nơi lớp sương phản xạ rất mờ phủ đều toàn khung hình (nhỏ hơn τ_low), mặt nạ giữ lại ảnh gốc nên làm PSNR giảm nhẹ (27,28 → 27,03 dB). Do đó, Guided Soft Mask đặc biệt phù hợp với phản xạ cục bộ, còn khi gặp sương phản xạ toàn khung nên giảm ngưỡng hoặc tắt mặt nạ.

#### 3.3.2. Kiểm thử ảnh độ phân giải cao (4K) và nghịch lý PSNR - LPIPS

**Bảng 3.4.** Kiểm thử chiến lược suy luận ảnh độ phân giải cao trên real20 gốc (20 ảnh, tới 3456 × 2304 px)

| **Chiến lược suy luận (Backbone DSIT)** | **PSNR ↑** **(dB)** | **SSIM ↑** | **LPIPS ↓** | **Thời gian** **(ms)** | **Peak VRAM** **(MB)** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Downscale-Upscale (max 512px) | **24,20** | 0,7879 | 0,2414 | **499** | 4.055 |
| Non-Overlapping Tiling (512px, ov=0) | 22,97 | 0,7998 | 0,1791 | 5.736 | 4.049 |
| **Overlapping Hann Tiling (512px, ov=64)** | 22,93 | **0,8007** | **0,1788** | 6.815 | **4.049** |

*Nguồn: Thực nghiệm trên 20 ảnh độ phân giải gốc tập real20 (outputs/tiling_stress.csv).*

![Hình 3.3](../figures/ablation_study.png)

**Hình 3.3.** *Kết quả nghiên cứu cắt bỏ (Ablation Study) của Adaptive Pipeline và kiểm thử Tiling trên ảnh độ phân giải cao real20.*

Bảng 3.4 ghi nhận một nghịch lý đáng chú ý giữa PSNR và LPIPS: chiến lược thu nhỏ ảnh xuống 512px rồi phóng to lại (Naive Downscale) đạt PSNR cao hơn (24,20 dB) do phép nội suy bicubic làm trơn nhiễu toàn cục, nhưng phá hủy nghiêm trọng chi tiết tần số cao khiến LPIPS xấu đi rõ rệt (0,2414). Trái lại, Overlapping Hann Tiling bảo toàn độ sắc nét nguyên bản của ảnh 4K (SSIM cao nhất 0,8007, LPIPS tốt nhất 0,1788) đồng thời khống chế đỉnh VRAM ở mức 4.049 MB; tuy nhiên việc xử lý độc lập từng ô 512×512 làm mất ngữ cảnh ánh sáng toàn cục khiến PSNR toàn ảnh thấp hơn (22,93 dB).

#### 3.3.3. Độ nhạy tham số λ và hiệu chỉnh độ sáng trên Relative Smoothness

**Bảng 3.5.** Độ nhạy tham số λ và hiệu chỉnh độ sáng của Relative Smoothness trên SIR2-Wild (55 ảnh)

| **Cấu hình Relative Smoothness** | **PSNR ↑ (dB)** | **SSIM ↑** | **LPIPS ↓** | **Sai lệch độ sáng** **(mean T − mean GT)** |
| :---: | :---: | :---: | :---: | :---: |
| lam = 10 | 21,48 | 0,8127 | 0,2260 | −0,0274 |
| lam = 50 (mặc định) | 22,19 | 0,8366 | 0,1960 | −0,0207 |
| lam = 200 | **22,91** | **0,8596** | **0,1651** | −0,0145 |
| **lam = 50 + LumMatch** | **22,91** | 0,8370 | 0,1952 | **+0,0096** |

*Nguồn: Thực nghiệm trên 55 ảnh SIR2-Wild*

![Hình 3.4](../figures/rs_lambda_and_brightness.png)

**Hình 3.4.** *Ảnh hưởng của tham số λ và bước hiệu chỉnh độ sáng đến chất lượng của thuật toán Relative Smoothness trên SIR2-Wild.*

Do ràng buộc 0 ≤ T ≤ I kết hợp việc ép năng lượng gradient sang R, Relative Smoothness luôn có xu hướng làm tối toàn cục ảnh T (sai lệch độ sáng -0,0207 ở lam = 50). Chỉ với bước cân bằng độ sáng nhẹ (LumMatch), PSNR đã tăng ngay +0,72 dB (22,19 → 22,91 dB).

### 3.4. Đánh giá định tính và phân tích các trường hợp thất bại (Failure Cases)

#### 3.4.1. Đánh giá trực quan trên các mẫu khử tốt

![Hình 3.5](../figures/comparison_grid_good.png)

**Hình 3.5.** *Lưới so sánh trực quan 5 phương pháp trên các mẫu khử phản xạ đạt kết quả tốt.*

#### 3.4.2. Phân tích 4 trường hợp thất bại trên tập chuẩn

![Hình 3.6](../figures/failure_cases_zoom.png)

**Hình 3.6.** *Phân tích 4 trường hợp thất bại tiêu biểu với vùng quan tâm (ROI) phóng đại.*

**1. SIR2-Wild / 028.jpg (Phản xạ sắc nét phá vỡ giả định Relative Smoothness):** Relative Smoothness chỉ đạt 21,10 dB (SSIM 0,847) trong khi các mạng học sâu đạt 34,42-35,45 dB và Adaptive Pipeline đạt 37,27 dB (SSIM 0,982). Nguyên nhân là lớp phản xạ có biên sắc nét rõ ràng, vi phạm giả định R luôn mượt bậc 2 hơn T.

**2. Real20 / 110.jpg (Đèn lóa bão hòa - Saturation):** Cả 5 phương pháp đều cho PSNR thấp (DSRNet 19,32 dB; RDNet 16,33 dB; DSIT 14,61 dB; Ours 14,56 dB). Vùng đèn chói đẩy điểm ảnh chạm ngưỡng bão hòa 255 khiến thông tin vật lý của T bị cắt cụt hoàn toàn; các mạng phân biệt (discriminative) không thể tự tái tạo kết cấu đã mất.

**3. SIR2-PostCard / 159.png (Phản xạ tần số cao trùng pha kết cấu nền):** DSIT (19,01 dB) và Ours (20,68 dB) giảm điểm mạnh so với RDNet (25,73 dB) do kiến trúc Transformer nhầm lẫn giữa nét vẽ họa tiết tinh xảo trên bưu thiếp và nét phản xạ sắc nét chồng lấp.

**4. Nature / 1_2.jpg (Phản xạ bầu trời diện rộng và lệch cân bằng trắng):** Tất cả phương pháp dừng quanh 20,43-21,99 dB (SSIM ~0,48-0,52) do ánh sáng môi trường phản xạ mạnh phủ rộng làm thay đổi cân bằng màu cục bộ so với ảnh chụp không kính.

#### 3.4.3. Nghiên cứu tình huống trên ảnh chụp thực tế bằng điện thoại (không có Ground Truth)

Bên cạnh tập chuẩn, chúng tôi tiến hành kiểm thử định tính trực tiếp trên các ảnh tự chụp qua kính bằng điện thoại (không có ground truth nên không tính PSNR/SSIM). Kết quả cho thấy RDNet vượt trội rõ rệt so với DSIT trên ảnh đời thực; cấu hình mặc định thực tế (RDNet độ phân giải gốc với tile_size = 1280, chạy lặp 2 lượt kết hợp TTA hflip, đỉnh VRAM chỉ ~2,4 GB) xóa rất sạch lớp sương phản xạ trên tán lá cây và vệt chói trên giỏ kim loại. Tuy nhiên, hai tình huống cực đoan đã bộc lộ giới hạn căn bản của nhóm mạng discriminative:

- **Tủ kính trưng bày cây cảnh (1024 × 576 px):** Dù tán lá phía trước được làm sạch tốt, bóng ô tô đỗ ngoài đường phản chiếu trong hốc tối phía trên vẫn còn sót lại. Nguyên nhân là tại vùng nền tối gần như đen (T ≈ 0 ⇒ I ≈ R), mô hình không có đủ tín hiệu nền để phân tách và xóa bỏ hoàn toàn vật thể phản xạ.
- **Tủ kính bảo tàng lịch sử (1024 × 768 px):** Hệ thống khử tốt lớp sương mờ bên trái nhưng không xóa được bản đồ và ảnh chân dung phản chiếu sắc nét đúng tiêu cự trên bức tường xám phía sau. Do ảnh phản xạ có đầy đủ cấu trúc ngữ nghĩa sắc nét giống vật thể thật, chỉ có mô hình tạo sinh hiểu ngữ cảnh (như GenSIRR [11]) hoặc kỹ thuật tô vùng kết hợp Inpainting mới giải quyết được triệt để.

### 3.5. Kiến trúc hệ thống Demo trực quan GlareOff

Để phục vụ trình diễn và kiểm thử tương tác, chúng tôi xây dựng ứng dụng web GlareOff theo kiến trúc SPA hiện đại thay thế cho giao diện Gradio truyền thống: giao diện người dùng phát triển bằng React 19, TypeScript, Tailwind CSS v4 và shadcn/ui (thư mục web/), giao tiếp với backend FastAPI (src/api/server.py, cổng 7860). Ứng dụng hỗ trợ 3 phân hệ: Single Studio (thanh kéo so sánh Trước/Sau, quan sát đồng thời lớp T, lớp R, mặt nạ mềm M, dán ảnh trực tiếp từ clipboard), Compare Studio (so sánh song song nhiều phương pháp) và trang tra cứu bảng Benchmark.

Về tối ưu tài nguyên, backend áp dụng cơ chế Single-GPU-Resident Eviction (chỉ lưu trú tối đa 1 mô hình học sâu trên GPU tại một thời điểm, tự động giải phóng VRAM khi chuyển đổi), giúp tránh tràn bộ nhớ chia sẻ trên RTX 5060 Ti 16 GB và giữ đỉnh VRAM ổn định ở 2,4-4,0 GB. Cấu hình mặc định sử dụng RDNet 2-pass + TTA hflip cho ảnh đời thực, đồng thời tích hợp sẵn công tắc tùy chọn tắt mặc định cho GenSIRR (CVPR 2026) [11] hỗ trợ cả hai chế độ gọi Hugging Face Space API và chạy cục bộ lượng tử hóa INT4 (~6,5 GB VRAM) / FP8 (~12 GB VRAM).

## **CHƯƠNG 4: KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN**

### 4.1. Tổng kết kết quả đạt được và so sánh ưu - nhược điểm

**Bảng 4.1.** Tổng kết so sánh ưu điểm và nhược điểm của các nhóm phương pháp

| **Nhóm phương pháp** | **Ưu điểm chính** | **Nhược điểm chính** |
| :---: | :---: | :---: |
| Truyền thống (Relative Smoothness) | Không cần GPU hay dữ liệu huấn luyện; cơ sở toán học 2D-FFT HQS tường minh; chạy ổn định trên CPU (~1,69 s/ảnh). | Hỏng nặng khi phản xạ sắc nét; gây lệch tối toàn cục nếu không hiệu chỉnh độ sáng; PSNR thấp (20,96 dB). |
| Học sâu chuyên biệt (DSRNet [6], DSIT [7], RDNet [8]) | Khử tốt phản xạ cấu trúc phức tạp (25,60-26,46 dB; LPIPS 0,081-0,090). RDNet cực nhanh (338 ms), ít VRAM (1,74 GB), mạnh trên cảnh thực; DSIT đạt trung bình toàn cục cao nhất (26,46 dB). | Vẫn có thể làm mịn nhẹ vùng nền sạch; gặp khó khi vùng đèn lóa bão hòa pixel hoặc phản xạ sắc nét trên nền tối T ≈ 0. |
| Adaptive Pipeline | Cải thiện đồng thời PSNR/SSIM/LPIPS (26,54 dB / 0,9178 / 0,0809 với hflip; 26,71 dB với dihedral4); xử lý mượt ảnh 4K bằng Hann Tiling không OOM hay lộ đường ghép; bảo toàn nền sạch qua Guided Mask. | Tăng khoảng 2 lần thời gian suy luận khi bật TTA hflip; hiệu quả của Guided Mask phụ thuộc vào loại phản xạ (cục bộ hay sương toàn khung). |

*Nguồn: Tổng hợp từ kết quả thực nghiệm và phân tích định tính của chuyên đề.*

### 4.2. Hạn chế còn tồn tại

Các mô hình phân biệt (discriminative) hiện tại hoạt động rất tốt khi phản xạ ở mức trung bình hoặc mờ, nhưng vẫn gặp giới hạn vật lý không thể vượt qua trong ba tình huống: (1) vùng đèn lóa bị bão hòa pixel 255; (2) phản xạ mạnh nằm trên vùng nền gần như đen (T ≈ 0); và (3) phản xạ sắc nét đúng tiêu cự mang ngữ nghĩa giống vật thể thật (như trường hợp tủ kính bảo tàng). Ngoài ra, chiến lược chia ô (Tiling) trên ảnh 4K tuy bảo toàn chi tiết cực tốt nhưng cần kết hợp thêm nhánh ngữ cảnh toàn cục để không bị lệch sáng giữa các ô.

### 4.3. Hướng phát triển

- **Mô hình khuếch tán tạo sinh (Generative SIRR - GenSIRR, CVPR 2026):** Tinh chỉnh từ FLUX.1-Kontext-dev kết hợp Reflection-Equivariant VAE và lấy mẫu hướng dẫn độ sâu (DEBS) [11], cho phép mô hình hiểu ngữ nghĩa cảnh để tái tạo (hallucinate) hợp lý các chi tiết bị phản xạ che khuất hoàn toàn. Trong khuôn khổ chuyên đề, GenSIRR đã được tích hợp sẵn dưới dạng tùy chọn mở rộng qua Hugging Face Space (lime-j/GenSIRR) hoặc chạy cục bộ lượng tử hóa INT4/FP8.
- **Mặt nạ tương tác kết hợp Inpainting cục bộ:** Cho phép người dùng tô cọ chọn riêng các vùng phản xạ cực đoan còn sót lại (như hốc tối chứa bóng ô tô hoặc mảng tường xám có bản đồ phản chiếu), sau đó dùng mô hình Inpainting (LaMa cục bộ hoặc Gemini Image API) hòa trộn mượt vào kết quả RDNet 2-pass mà vẫn bảo toàn 100% chi tiết tiền cảnh.

## **TÀI LIỆU THAM KHẢO**

[1] Y. Li and M. S. Brown, "Single Image Layer Separation Using Relative Smoothness," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2014, pp. 2752-2759, doi: 10.1109/CVPR.2014.346.

[2] K. He, J. Sun, and X. Tang, "Guided Image Filtering," IEEE Trans. Pattern Analysis and Machine Intelligence (TPAMI), vol. 35, no. 6, pp. 1397-1409, Jun. 2013, doi: 10.1109/TPAMI.2012.213 (first presented at ECCV 2010).

[3] R. Wan, B. Shi, L.-Y. Duan, A.-H. Tan, and A. C. Kot, "Benchmarking Single-Image Reflection Removal Algorithms," in Proc. IEEE Int. Conf. Computer Vision (ICCV), 2017, pp. 3942-3950, doi: 10.1109/ICCV.2017.423 (SIR² Dataset).

[4] X. Zhang, R. Ng, and Q. Chen, "Single Image Reflection Separation with Perceptual Losses," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2018, pp. 4786-4794, doi: 10.1109/CVPR.2018.00503 (Real20 Dataset).

[5] R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang, "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2018, pp. 586-595, doi: 10.1109/CVPR.2018.00068 (LPIPS v0.1).

[6] Q. Hu and X. Guo, "Single Image Reflection Separation via Component Synergy," in Proc. IEEE Int. Conf. Computer Vision (ICCV), 2023, pp. 13092-13101, doi: 10.1109/ICCV51070.2023.01208 (DSRNet; arXiv:2308.10027).

[7] Q. Hu, H. Wang, and X. Guo, "Single Image Reflection Separation via Dual-Stream Interactive Transformers," in Advances in Neural Information Processing Systems (NeurIPS), 2024 (DSIT; code: https://github.com/mingcv/DSIT).

[8] H. Zhao, M. Li, Q. Hu, and X. Guo, "Reversible Decoupling Network for Single Image Reflection Removal," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2025, pp. 26430-26439, doi: 10.1109/CVPR52734.2025.02461 (RDNet; arXiv:2410.08063).

[9] K. Yang, J. Cai, L. Ouyang, F.-A. Vasluianu, R. Timofte, et al., "NTIRE 2025 Challenge on Single Image Reflection Removal in the Wild: Datasets, Methods and Results," in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR) Workshops, 2025, pp. 1301-1311 (OpenRR-1k; đội X-Reflection giành giải Nhất với RDNet+).

[10] H. Wang, M. Li, Q. Hu, H. Zhao, and X. Guo, "XReflection: An Easy-to-use Toolbox for Single-image Reflection Removal," [Trực tuyến]. Địa chỉ: https://github.com/hainuo-wang/XReflection (truy cập ngày 30/11/2026).

[11] M. Li, J. Hu, H. Wang, Q. Hu, J. Wang, and X. Guo, "Rectifying Latent Space for Generative Single-Image Reflection Removal," in Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR), 2026, pp. 8397-8407 (GenSIRR; arXiv:2512.06358; mã nguồn: https://github.com/lime-j/GenSIRR; demo: https://huggingface.co/spaces/lime-j/GenSIRR).
