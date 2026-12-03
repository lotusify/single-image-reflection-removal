# Kịch bản thuyết trình — Khử phản xạ kính từ ảnh đơn

Bản kịch bản nói cho deck 18 slide, đi hết từ bìa đến **phần demo trực tiếp** (slide 16 và phần chạy app). Slide 17 và 18 (kết luận, hỏi đáp) chưa nằm trong bản này.

- Deck: `designs/sirr-report`
- Tổng thời gian đến hết demo: **khoảng 16 phút** (nói 14 phút + demo 2 phút)
- Mỗi slide có: thời lượng, mục đích, lời nói, thao tác trên slide, câu chuyển ý.

---

## 0. Chuẩn bị trước khi lên

| Việc | Ghi chú |
|---|---|
| Chạy app trước | `python app.py`, mở `http://localhost:7860`, nạp sẵn 1 ảnh mẫu ở Single Studio và 1 ảnh ở Compare Studio |
| Trạng thái app | Gói 1 (RDNet, 2 pass, TTA hflip, tile 1280), **tắt** công tắc GenSIRR, kiểm tra VRAM còn trống trên 4 GB |
| Đóng ứng dụng khác | Trình duyệt nhiều tab, Discord, game launcher — giải phóng VRAM để demo không giật |
| Hai cửa sổ | Trái: chế độ Present của deck. Phải: app GlareOff. Alt-Tab phải mượt, thử trước một lần |
| Dự phòng | Xuất sẵn PDF deck, và mở sẵn thư mục `outputs/` cùng `figures/` để nếu app lỗi vẫn có ảnh thật để nói |
| Tắt thông báo | Windows Focus Assist, tắt Slack/Zalo/Telegram |

**Cách đọc các con số dễ vấp** (tập một lần cho quen miệng):

| Trên slide | Đọc là |
|---|---|
| 26.54 dB | hai mươi sáu phẩy năm tư đề-xi-ben |
| 0.9178 | không phẩy chín một bảy tám |
| 1,693.5 ms | một nghìn sáu trăm chín mươi ba phẩy năm mi-li-giây (nói gọn: khoảng 1,7 giây) |
| 6,559.7 ms | sáu nghìn năm trăm năm mươi chín phẩy bảy |
| 4,049 MB | bốn nghìn không trăm bốn mươi chín mi-li-gam-bai (nói gọn: khoảng 4 GB) |
| 3456 × 2304 | ba nghìn bốn trăm năm mươi sáu nhân hai nghìn ba trăm lẻ bốn |
| 494 | bốn trăm chín mươi tư |
| 1.73 lần | một phẩy bảy ba lần |

---

## Lịch chạy

| # | Slide | Giây | Lũy kế |
|---|---|---|---|
| 1 | Bìa | 20 | 0:20 |
| 2 | Bài toán phản xạ kính và phạm vi | 50 | 1:10 |
| 3 | Mô hình vật lý và tính ill-posed | 60 | 2:10 |
| 4 | Độ mượt tương đối và bộ giải 2D-FFT | 75 | 3:25 |
| 5 | Kiến trúc DSRNet DSIT và RDNet | 70 | 4:35 |
| 6 | Cấu trúc Adaptive Pipeline | 75 | 5:50 |
| 7 | Môi trường thực nghiệm và giao thức đo | 45 | 6:35 |
| 8 | Kết quả định lượng trên tập kiểm thử chuẩn | 70 | 7:45 |
| 9 | Chất lượng cảm nhận và chi phí suy luận | 45 | 8:30 |
| 10 | Nghiên cứu cắt bỏ từng thành phần | 55 | 9:25 |
| 11 | Ảnh độ phân giải cao và nghịch lý PSNR | 55 | 10:20 |
| 12 | Vai trò hai mặt của mặt nạ Guided Filter | 50 | 11:10 |
| 13 | Đánh giá trực quan trên các mẫu tốt | 40 | 11:50 |
| 14 | Các ca thất bại tiêu biểu | 55 | 12:45 |
| 15 | Thử nghiệm trên ảnh chụp điện thoại | 55 | 13:40 |
| 16 | Ứng dụng demo GlareOff | 40 | 14:20 |
| — | Demo trực tiếp | 100 | 16:00 |

**Nếu bị cắt xuống 12 phút:** bỏ lời ở slide 9 (đã nằm trong slide 8), rút slide 12 còn 20 giây, rút slide 13 còn 20 giây, demo còn 60 giây.

---

## Slide 1 — Bìa

**20 giây · Mục đích:** chào, giới thiệu tên đề tài, nói trước bố cục để người nghe biết mình đang ở đâu.

**Lời nói:**

> Kính chào thầy cô và các bạn. Em là [họ tên], lớp [lớp].
>
> Hôm nay em trình bày chuyên đề **Khử phản xạ kính từ ảnh đơn**. Bố cục gồm bốn phần: đặt vấn đề, phương pháp, thực nghiệm đánh giá, và cuối cùng là kết luận, sau đó em sẽ chạy thử ứng dụng để thầy cô xem trực tiếp.
>
> Một điều em muốn nói rõ ngay từ đầu, vì nó chi phối toàn bộ phần sau: đây là chuyên đề **so sánh và đánh giá có hệ thống**, em không huấn luyện mạng học sâu từ đầu, mà dùng checkpoint chính thức và tự xây dựng một pipeline hậu xử lý không cần huấn luyện.

**Thao tác:** đứng yên, không chỉ tay. Đọc chậm câu đầu, nhanh dần ở câu bố cục.

**Chuyển ý:** "Em bắt đầu từ bài toán."

---

## Slide 2 — Bài toán phản xạ kính và phạm vi

**50 giây · Mục đích:** người nghe thấy được ảnh hưởng thực tế, và hiểu ranh giới Kính và Gương.

**Lời nói:**

> Bài toán đến từ một tình huống rất thường gặp: chụp ảnh xuyên qua kính.
>
> Kính là môi trường bán phản xạ. Ánh sáng của cảnh phía sau truyền qua được, nhưng mặt kính đồng thời hắt lại cảnh phía trước. Nên ảnh nhận được là **hai lớp chồng lên nhau**: cảnh mình muốn giữ, và hình phản xạ mình không muốn. Chuyện này gặp khi chụp tủ trưng bày trong bảo tàng, khi camera giám sát đặt trong nhà nhìn ra cửa kính, hay camera hỗ trợ lái xe đặt sau kính chắn gió.
>
> Ở đây có một chỗ rất dễ nhầm, em xin tách ra cho rõ. **Khử phản xạ kính** là tách ảnh thành hai lớp rồi loại bỏ lớp phản xạ để khôi phục cảnh. Còn **phân đoạn gương** — các mô hình như MirrorNet hay GDNet — chỉ định vị vùng nào là mặt kính, hoàn toàn không tách lớp. Chuyên đề của em chỉ làm bài toán thứ nhất, trên bề mặt kính.
>
> Câu hỏi xuyên suốt của chuyên đề là: với cùng một ảnh đầu vào, phương pháp nào khôi phục tốt nhất, và **cái giá phải trả là gì** — thời gian, bộ nhớ, hay chất lượng cảm nhận. Em sẽ trả lời cả hai vế, không chỉ vế đầu.

**Thao tác:** chỉ vào câu hỏi ở cuối cột trái khi nói "câu hỏi xuyên suốt". Dừng một nhịp sau "hai lớp chồng lên nhau".

**Chuyển ý:** "Vậy hai lớp đó được mô tả bằng toán như thế nào."

---

## Slide 3 — Mô hình vật lý và tính ill-posed

**60 giây · Mục đích:** đưa ra công thức gốc và giải thích vì sao bài toán không có lời giải duy nhất.

**Lời nói:**

> Mô hình hình thành ảnh chỉ gồm một phép cộng: ảnh quan sát **I** bằng lớp truyền qua **T** cộng lớp phản xạ **R**.
>
> Trong đó **I** là ảnh mình chụp được, kích thước H nhân W, ba kênh màu. **T** là cảnh sau kính, thứ mình cần giữ. **R** là hình phản xạ, thứ mình cần loại. Dạng tổng quát có thêm hệ số truyền qua và hệ số phản xạ, còn DSRNet thì cộng thêm một phần dư học được để mô hình hóa các hiệu ứng phi tuyến như bão hòa điểm ảnh.
>
> Nhưng đây là chỗ mấu chốt: **bài toán ill-posed**. Với ba kênh màu, mỗi điểm ảnh chỉ cho mình ba phương trình, trong khi cần tìm **hai ảnh ẩn** — tức là số ẩn gấp đôi số phương trình. Về mặt toán học, có vô số cặp T và R cùng cho ra đúng ảnh I đó.
>
> Hệ quả là không thể giải bằng đại số thuần. Mọi phương pháp, từ cổ điển đến học sâu, đều phải bổ sung thêm ràng buộc: hoặc là **tiên nghiệm thống kê** về ảnh tự nhiên, hoặc là **học phân phối** của cặp T và R từ dữ liệu. Hai hướng tiếp cận trong chuyên đề chia đúng theo hai cách đó.

**Thao tác:** chỉ vào công thức lớn `I = T + R`. Ba nhãn I, T, R bên dưới chỉ khi đọc tên từng lớp.

**Chuyển ý:** "Hướng thứ nhất, dùng tiên nghiệm: độ mượt tương đối."

---

## Slide 4 — Độ mượt tương đối và bộ giải 2D-FFT

**75 giây · Mục đích:** người nghe hiểu giả định vật lý, hàm mục tiêu, cách giải, và đâu là điểm yếu thật của phương pháp này.

**Lời nói:**

> Phương pháp cổ điển của Li và Brown dựa trên một quan sát rất đời thường. Khi mình chụp sát kính, camera lấy nét vào cảnh phía sau, nên cảnh sau kính **sắc nét**. Còn ảnh phản xạ nằm ngoài khoảng lấy nét nên **mờ**. Nói theo ngôn ngữ gradient: ảnh truyền qua có gradient bậc một thưa nhưng biên độ lớn — cạnh sắc; ảnh phản xạ có gradient bậc hai nhỏ — mượt.
>
> Từ đó có hàm mục tiêu: phạt gradient bậc một của lớp truyền qua để **giữ cạnh**, phạt gradient bậc hai của lớp phản xạ để **ép mượt**, ràng buộc lớp truyền qua nằm trong khoảng 0 đến I.
>
> Cách giải: tách nửa bậc hai, đưa bài toán sang miền tần số và giải bằng FFT hai chiều. Mỗi vòng lặp chỉ tốn **O(N log N)**, nên rất nhanh về mặt thuật toán.
>
> Trong lúc cài đặt em gặp và sửa hai lỗi. Thứ nhất, khi giải trong miền Fourier thì thành phần tần số không — tức là độ sáng trung bình của ảnh — bị suy giảm; em thêm một biến hộp với trọng số hai phẩy không để chặn lại. Thứ hai, vì ràng buộc 0 đến I không cho phép vượt quá I, ảnh kết quả có xu hướng **tối đi toàn cục**; chỉ cần thêm một bước cân bằng độ sáng, như biểu đồ bên phải.
>
> Nhìn biểu đồ: với lambda bằng 50, mặc định, được 22 phẩy mười chín dB và vẫn lệch tối khoảng âm không phẩy không hai. Tăng lambda lên 200 thì lên 22 phẩy chín một, nhưng vẫn lệch tối. Còn chỉ riêng bước cân bằng độ sáng đã cộng **không phẩy bảy hai dB** — gần bằng cả việc tăng lambda gấp bốn lần, mà gần như không tốn thời gian.

**Thao tác:** chỉ vào giả định ở trên, công thức ở giữa, rồi biểu đồ bên phải khi nói "nhìn biểu đồ".

**Câu nên nói thêm nếu có thời gian (để phòng phản biện):** "Em xin nói rõ: phương pháp này không chậm. Trên CPU một luồng, trung bình 1,7 giây một ảnh. Điểm yếu thật của nó là **giả định**, không phải tốc độ — khi phản xạ sắc nét thì giả định sai, và điểm số tụt rất sâu, em sẽ cho thầy cô thấy ở phần ca thất bại."

**Chuyển ý:** "Hướng thứ hai bỏ hẳn giả định đó: học từ dữ liệu."

---

## Slide 5 — Kiến trúc DSRNet DSIT và RDNet

**70 giây · Mục đích:** phân biệt ba kiến trúc trong một hơi, và cài sẵn con số để slide 8 chỉ việc đọc bảng.

**Lời nói:**

> Ba mạng đại diện cho ba thế hệ, cả ba đều lấy từ toolbox XReflection với checkpoint chính thức.
>
> **DSRNet**, ICCV 2023. Hai luồng chạy song song và tương tác với nhau qua khối MuGI, lấy đặc trưng đa tỷ lệ từ VGG19, cộng thêm module ước lượng phần dư để bù các hiệu ứng nằm ngoài mô hình cộng tuyến tính. Điểm trung bình 25 phẩy sáu dB, tốn khoảng 3 GB bộ nhớ, 756 mi-li-giây một ảnh.
>
> **DSIT**, NeurIPS 2024. Thay khối tích chập bằng transformer: một nhánh Swin cửa sổ lớn nắm ngữ cảnh toàn cục, một nhánh tích chập giữ chi tiết cục bộ, hai nhánh tương tác qua cơ chế chú ý. Điểm cao nhất trong ba mạng: 26 phẩy bốn sáu dB, nhưng tốn gần 4 GB — nặng nhất.
>
> **RDNet**, CVPR 2025 và vô địch NTIRE cùng năm. Ý tưởng là chống **nút thắt thông tin**: mạng sâu thường mất dần thông tin ngữ nghĩa khi đi qua nhiều tầng nén. RDNet dùng bộ mã hóa **khả nghịch** nhiều cột, tức là biến đổi mà có thể đảo ngược, nên không mất thông tin; và vì khả nghịch nên khi lan truyền ngược có thể tính lại activation thay vì lưu, rất tiết kiệm bộ nhớ. Kết quả là 26 phẩy mười bảy dB — thấp hơn DSIT một chút — nhưng chỉ tốn **1,7 GB** và chạy **338 mi-li-giây**.
>
> Một chi tiết kỹ thuật đáng nói: toolbox gốc **không có** script suy luận cho một ảnh, tài liệu chỉ ghi TODO. Nên em phải tự viết wrapper, nạp thẳng file checkpoint, tự đệm ảnh lên bội số 32 rồi cắt lại, và xử lý ba lỗi nội bộ của thư viện — trong đó có một lỗi làm hàm eval trả về None.

**Thao tác:** đọc theo thứ tự trái sang phải, mỗi thẻ một nhịp. Khi nói "1,7 GB" và "338" thì chỉ vào dòng số của thẻ RDNet.

**Chuyển ý:** "Ba mạng này đều có chung hai điểm yếu khi đem ra dùng thật. Đó là lý do em làm phần tiếp theo."

---

## Slide 6 — Cấu trúc Adaptive Pipeline

**75 giây · Mục đích:** đây là đóng góp chính. Phải nói rõ vấn đề, rồi bốn thành phần giải quyết đúng bốn việc.

**Lời nói:**

> Đây là phần đóng góp của em. Xuất phát từ hai quan sát khi chạy ba mạng trên ảnh thật.
>
> Thứ nhất: **vùng nền sạch, không có phản xạ, vẫn bị làm mờ nhẹ hoặc lệch màu** khi đi qua toàn mạng. Nghĩa là mô hình sửa cả những chỗ không cần sửa.
>
> Thứ hai: ảnh độ phân giải lớn. Nếu thu nhỏ cho vừa thì mất chi tiết; nếu chạy thẳng thì tràn bộ nhớ.
>
> Bốn thành phần giải quyết đúng bốn việc đó.
>
> **Một, ghép ô chồng lấn.** Ảnh lớn được chia thành lưới các ô, mỗi ô chồng lên ô bên cạnh 64 điểm ảnh, rồi trộn lại bằng cửa sổ Hann hai chiều. Vì cửa sổ Hann tiến về không ở mép, chỗ nối giữa hai ô không còn nhìn thấy được — đây là điểm khác so với ghép ô thường.
>
> **Hai, tăng cường lúc suy luận**, hay TTA. Chạy cùng một ảnh qua phép lật ngang, hoặc bốn hướng lật, rồi lấy trung bình. Cách này triệt tiêu bất đối xứng ngẫu nhiên của mạng và giảm nhiễu ở biên.
>
> **Ba, chạy lặp nhiều lượt.** Với ảnh chụp điện thoại có vệt phản xạ mạnh, chạy hai lượt liên tiếp thì sạch hơn hẳn một lượt.
>
> **Bốn, mặt nạ mềm bằng Guided Filter.** Đây là phần tinh tế nhất và em sẽ nói kỹ ở slide 12. Ý tưởng: chỉ sửa ở nơi **có** phản xạ. Nơi không có phản xạ thì trả về đúng ảnh gốc, không qua mạng.
>
> Điểm quan trọng: cả bốn thành phần đều là **xử lý ảnh thuần**, không huấn luyện lại, nên bọc được ngoài bất kỳ backbone nào — DSRNet, DSIT hay RDNet.

**Thao tác:** đếm bằng tay 1–2–3–4, mỗi số chỉ vào một thẻ. Nhấn mạnh "không qua mạng" ở thẻ 04.

**Chuyển ý:** "Trước khi vào kết quả, em nói qua cách đo, vì phần này quyết định độ tin của mọi con số phía sau."

---

## Slide 7 — Môi trường thực nghiệm và giao thức đo

**45 giây · Mục đích:** chứng minh số liệu đo công bằng. Đây là slide ăn điểm với hội đồng, đừng đọc hết thông số.

**Lời nói:**

> Toàn bộ thực nghiệm chạy trên **một máy duy nhất**: GPU RTX 5060 Ti 16 GB, kiến trúc Blackwell; CPU i5-14400F, 10 nhân 16 luồng; RAM 31,8 GB. Python 3.12 với PyTorch 2.9 bản CUDA 12.8.
>
> Dữ liệu là **494 cặp ảnh có ground truth**, gom từ năm tập chuẩn: Real20, SIR2-Objects, SIR2-PostCard, SIR2-Wild và Nature. Riêng Real20 em chạy thêm bộ ảnh gốc, kích thước tới 3456 nhân 2304, để thử phần ghép ô.
>
> Về cách đo thời gian, em tách ba việc cho công bằng. Một: **thời gian nạp mô hình đo riêng**, không tính vào thời gian suy luận — nạp DSRNet 2,82 giây, DSIT 4,25, RDNet 3,38. Hai: các mạng chạy **ba lần warm-up** rồi mới bấm giờ, và có đồng bộ CUDA, vì nếu không đồng bộ thì số đo vô nghĩa. Ba: Relative Smoothness chạy trên **CPU**, nên em báo cáo con số **một luồng** là 1,7 giây một ảnh. Khi chạy song song 12 tiến trình để kịp 494 ảnh thì thời gian mỗi ảnh bị chia tải, lên 6,5 giây — con số đó **không** dùng để so sánh.

**Thao tác:** chỉ hai cột. Chậm lại ở câu "ba việc cho công bằng".

**Chuyển ý:** "Và đây là bảng kết quả chính."

---

## Slide 8 — Kết quả định lượng trên tập kiểm thử chuẩn

**70 giây · Mục đích:** đọc bảng theo hai hướng — trung bình toàn cục và theo loại cảnh — để không ai nói mình tô hồng.

**Lời nói:**

> Bảng này là kết quả chính, trên 494 cặp ảnh. Ba cột cuối là chất lượng cảm nhận, thời gian và bộ nhớ.
>
> Em xin đọc theo hai hướng.
>
> **Hướng thứ nhất, điểm trung bình toàn cục.** DSIT dẫn đầu với 26 phẩy bốn sáu dB. Nhưng cần biết vì sao: hai tập studio — Objects và PostCard — chiếm phần lớn trong 494 ảnh, mà DSIT rất mạnh ở đúng hai tập đó.
>
> **Hướng thứ hai, theo loại cảnh.** RDNet thắng ở **cả ba** tập cảnh thực ngoài trời: Real20, Wild và Nature. Và nó thắng kèm lợi thế về chi phí: nhanh nhất bảng và tốn ít bộ nhớ nhất, 1,7 GB, chưa bằng một nửa DSIT.
>
> **Dòng cuối là pipeline của em**, chạy trên nền DSIT, cộng TTA lật ngang và mặt nạ mềm. Kết quả 26 phẩy năm tư dB, SSIM không phẩy chín một bảy tám, LPIPS không phẩy không tám không chín — cao nhất bảng ở **cả ba** độ đo.
>
> Nhưng em xin nói luôn phần không đẹp: thời gian **1.161 mi-li-giây**, gấp đôi DSIT. Đây là đánh đổi có thật, không phải miễn phí.
>
> Và kết luận em muốn nhấn: **không có mô hình nào thắng tuyệt đối mọi tập**. Nên báo cáo phải gắn kết luận với loại cảnh, chứ không thể nói "mô hình X là tốt nhất".

**Thao tác:** dùng que/thước hoặc rê chuột theo hàng. Dừng ở dòng cam "Adaptive Pipeline (Ours)" lâu hơn một nhịp.

**Chuyển ý:** "PSNR và SSIM chưa kể hết. Còn một độ đo gần với mắt người hơn."

---

## Slide 9 — Chất lượng cảm nhận và chi phí suy luận

**45 giây · Mục đích:** giải thích LPIPS và chỉ ra vùng đánh đổi trên biểu đồ.

**Lời nói:**

> Ảnh có thể đạt PSNR cao mà trông vẫn bết, vì PSNR đo trung bình bình phương sai số trên từng điểm ảnh — nó tha thứ cho việc làm mờ đều. LPIPS thì đo khoảng cách trong **không gian đặc trưng của mạng nơ-ron**, nên gần với cảm nhận của mắt hơn. Càng thấp càng tốt.
>
> Bên trái: RDNet dẫn đầu trong ba mạng gốc, không phẩy không tám một ba. DSIT sát ngay sau. DSRNet kém hơn rõ. Relative Smoothness tệ nhất, vì nó giữ nguyên cấu trúc phản xạ.
>
> Bên phải là biểu đồ đánh đổi: trục tung là độ chính xác, trục hoành là thời gian, theo thang logarit. Vùng lý tưởng là góc trên trái. **RDNet nằm gần đó nhất** — điểm cao mà thời gian thấp nhất. Pipeline của em đẩy được LPIPS xuống thấp hơn một chút, nhưng lùi sang phải gấp ba lần thời gian.
>
> Nên nếu triển khai thật, với ảnh thường ngày em sẽ chọn RDNet; còn khi cần chất lượng tối đa cho một ảnh quan trọng thì mới dùng pipeline đầy đủ.

**Thao tác:** chỉ vào biểu đồ trái khi nói LPIPS, biểu đồ phải khi nói đánh đổi.

**Chuyển ý:** "Đóng góp nào thực sự tạo ra phần tăng đó, em tách ra bằng nghiên cứu cắt bỏ."

---

## Slide 10 — Nghiên cứu cắt bỏ từng thành phần

**55 giây · Mục đích:** chỉ ra thành phần nào đóng góp nhiều, và trung thực về trường hợp Guided Mask làm giảm điểm.

**Lời nói:**

> Bảng này bật từng thành phần lên một, trên cùng nền DSIT, cùng 494 ảnh.
>
> **Dòng một** là bản gốc: 26 phẩy bốn sáu dB, 551 mi-li-giây.
>
> **TTA là thành phần đóng góp lớn nhất.** Lật ngang cộng không phẩy mười bốn dB, thời gian gấp đôi. Lật bốn hướng cộng không phẩy hai lăm dB, nhưng thời gian **gấp bốn**. Đây là đánh đổi rõ nhất trong toàn bộ pipeline.
>
> **Dòng bốn là điều bất ngờ, và em giữ nguyên nó trong báo cáo thay vì bỏ đi.** Chỉ bật Guided Mask mà không có TTA thì điểm **giảm** không phẩy không sáu dB. Nguyên nhân em đã truy ra: trên ảnh studio, tấm kính phủ một lớp sương mờ gần như toàn khung, cường độ dưới ngưỡng, nên mặt nạ tưởng là "vùng sạch" và giữ lại ảnh gốc — trong khi chỗ đó thật ra **cần** xử lý.
>
> **Dòng năm** là bản đầy đủ: TTA cộng mặt nạ. Hai thành phần bù nhau, kết quả tăng không phẩy không tám dB và LPIPS tốt nhất bảng.
>
> Bài học: mặt nạ mềm không phải "càng bật càng tốt". Nó hiệu quả khi phản xạ **cục bộ trên nền sạch**, và phản tác dụng khi sương phủ đều toàn khung. Ngưỡng phải chọn theo loại cảnh.

**Thao tác:** chỉ theo hàng. Ở dòng bốn, hạ giọng và nói chậm — đây là chỗ thể hiện sự trung thực.

**Chuyển ý:** "Còn một nghịch lý nữa, ở ảnh độ phân giải cao."

---

## Slide 11 — Ảnh độ phân giải cao và nghịch lý PSNR

**55 giây · Mục đích:** đây là slide hay bị hỏi nhất. Phải nói rõ "PSNR cao là ảo giác".

**Lời nói:**

> Bài này chạy trên 20 ảnh gốc của Real20, kích thước tới 3456 nhân 2304. Ba chiến lược, ba kết quả trái ngược.
>
> **Thu nhỏ rồi phóng lại** cho PSNR **cao nhất**: 24 phẩy hai dB. Nhưng đó là ảo giác. Bộ lọc nội suy làm mượt nhiễu, mà nhiễu thì bị phạt nặng trong PSNR, nên điểm số tăng. Trong khi chi tiết tần số cao đã mất thật — nhìn cột LPIPS: **không phẩy hai bốn**, tệ nhất bảng, gần gấp rưỡi hai phương pháp còn lại.
>
> **Ghép ô** thì ngược lại. PSNR chỉ 22 phẩy chín, thấp hơn gần một phẩy ba dB. Nhưng SSIM và LPIPS **tốt nhất**: không phẩy tám không không bảy và không phẩy một bảy tám tám. Lý do PSNR thấp: mỗi ô 512 điểm ảnh được xử lý riêng, nên mất **ngữ cảnh ánh sáng toàn cục** giữa các ô.
>
> Điểm em muốn thầy cô ghi nhận: nếu chỉ nhìn PSNR, mình sẽ chọn đúng phương pháp **tệ nhất về mặt thị giác**. Đây là lý do em báo cáo cả ba độ đo, và không bao giờ kết luận bằng một con số.
>
> Về bộ nhớ: cả hai cách ghép ô đều chặn đỉnh ở 4.049 MB, tức khoảng 4 GB, không tràn dù ảnh gần 8 megapixel.

**Thao tác:** chỉ cột LPIPS khi nói "nhìn cột LPIPS". Nhấn mạnh số 1,3 dB bằng cách nói chậm.

**Chuyển ý:** "Quay lại thành phần gây tranh cãi nhất: mặt nạ mềm."

---

## Slide 12 — Vai trò hai mặt của mặt nạ Guided Filter

**50 giây · Mục đích:** giải thích cơ chế, rồi chỉ ra hai mặt lợi và hại bằng số.

**Lời nói:**

> Đây là hình minh họa tách lớp: từ ảnh quan sát I, ra lớp truyền qua T, lớp phản xạ R, và bản đồ mặt nạ M.
>
> Cách tính mặt nạ gồm ba bước. Một: tính bản đồ cường độ phản xạ thô từ độ lớn lớp R dự đoán và phần dư giữa ảnh gốc với ảnh dự đoán. Hai: lọc bản đồ đó bằng **Guided Filter**, lấy ảnh xám của ảnh gốc làm ảnh dẫn hướng — nhờ vậy mặt nạ **bám theo cạnh vật thể thật** chứ không tràn sang. Ba: ngưỡng hóa về khoảng 0 đến 1. Vùng không phản xạ ra 0, vùng có phản xạ ra 1.
>
> Kết quả là một phép trộn: chỗ nào mặt nạ bằng 0 thì **giữ nguyên ảnh gốc**, chỗ nào bằng 1 thì lấy kết quả của mạng.
>
> Hai mặt của nó. **Mặt tốt:** trên SIR2-Wild, nơi phản xạ cục bộ trên nền sạch, điểm tăng từ 26 phẩy sáu lên 26 phẩy tám một, cộng TTA lên 26 phẩy chín hai. LPIPS trên Nature giảm từ không phẩy mười hai ba xuống không phẩy mười một sáu tám. **Mặt xấu:** trên SIR2-Objects, sương phủ đều toàn khung, điểm giảm từ 27 phẩy hai tám xuống 27 phẩy không ba, vì mặt nạ giữ lại đúng phần ảnh đã bị phủ mờ.
>
> Nên tham số ngưỡng là **tham số theo loại cảnh**, không phải hằng số dùng chung.

**Thao tác:** chỉ vào ảnh khi nói tách lớp; chỉ dòng công thức khi nói ba bước.

**Chuyển ý:** "Số liệu là một chuyện. Em xin cho thầy cô xem ảnh thật."

---

## Slide 13 — Đánh giá trực quan trên các mẫu tốt

**40 giây · Mục đích:** cho mắt thấy, và đọc trung thực cả hàng mà mình thua.

**Lời nói:**

> Lưới này bốn hàng là bốn tập khác nhau, bảy cột: ảnh đầu vào, năm phương pháp, và ground truth. Mỗi ô ghi PSNR và SSIM so với ground truth.
>
> Em xin đọc **cả hàng mình thắng và hàng mình thua**.
>
> Hàng đầu, SIR2-Wild: pipeline của em 37 phẩy hai bảy dB, cao nhất hàng. Relative Smoothness chỉ 21 phẩy một — vì phản xạ ở đây sắc nét, đúng chỗ giả định độ mượt bị phá vỡ.
>
> Hàng hai, Real20: **RDNet thắng**, 37 phẩy mười sáu. Bản của em 33 phẩy bốn bảy, thấp hơn gần bốn dB. Em không giấu điểm này.
>
> Hàng ba, PostCard: DSIT 30 phẩy sáu, còn RDNet chỉ 24 phẩy bốn lăm — cùng một mô hình, khác tập là khác hẳn.
>
> Hàng bốn, Nature: DSIT 34 phẩy ba tư, sát ground truth.
>
> Điều rút ra: **thứ hạng đổi theo loại cảnh.** Đó là lý do em không đưa ra một bảng xếp hạng duy nhất.

**Thao tác:** chỉ theo hàng, dừng lâu ở hàng Real20 (hàng mình thua).

**Chuyển ý:** "Vậy khi nào thì hỏng hẳn? Em đi vào bốn ca thất bại."

---

## Slide 14 — Các ca thất bại tiêu biểu

**55 giây · Mục đích:** chứng minh mình hiểu giới hạn của phương pháp. Slide này thường được đánh giá cao.

**Lời nói:**

> Bốn ca này chia thành **hai kiểu hỏng** khác nhau về bản chất.
>
> **Kiểu hỏng thứ nhất: hỏng giả định.** SIR2-Wild 028 có phản xạ sắc nét. Relative Smoothness chỉ được 21 phẩy mười dB, trong khi các mạng học sâu 34 đến 35, và pipeline của em 37 phẩy hai bảy. Nguyên nhân đúng như slide 4: giả định lớp phản xạ mượt hơn lớp nền bị vi phạm, nên thuật toán giữ nhầm cạnh phản xạ vào lớp truyền qua.
>
> **Kiểu hỏng thứ hai: hỏng thông tin.** Real20 110 có đèn lóa đẩy điểm ảnh lên ngưỡng 255. Khi đã bị cắt ngọn, thông tin vật lý của lớp truyền qua **mất hẳn**, không có thuật toán nào lấy lại được. Kết quả là cả năm phương pháp đều thấp: DSRNet 19 phẩy ba, RDNet 16 phẩy ba, DSIT 14 phẩy sáu, bản của em 14 phẩy năm sáu. Đây không phải lỗi mô hình, đây là giới hạn của dữ liệu.
>
> Hai ca còn lại. PostCard 159 có phản xạ tần số cao trùng pha với kết cấu nền, DSIT chỉ 19 phẩy không một trong khi RDNet 25 phẩy bảy ba — mạng transformer nhầm giữa nét vẽ bưu thiếp và nét phản xạ. Nature 1_2 có phản xạ bầu trời diện rộng, mọi phương pháp dừng ở 20 đến 22 dB, SSIM chỉ khoảng 0 phẩy năm — gần như không giải được.

**Thao tác:** chỉ khung đỏ ở ảnh phóng đại. Tách rõ "hỏng giả định" và "hỏng thông tin" bằng hai ngón tay đếm.

**Chuyển ý:** "Trên tập chuẩn là vậy. Còn ảnh em tự chụp bằng điện thoại thì khác."

---

## Slide 15 — Thử nghiệm trên ảnh chụp điện thoại

**55 giây · Mục đích:** chuyển từ benchmark sang thực tế; nêu rõ không có ground truth nên chỉ đánh giá định tính.

**Lời nói:**

> Phần này là ảnh em tự chụp bằng điện thoại, nên **không có ground truth**. Vì vậy em tuyệt đối không tính PSNR hay SSIM ở đây — chỉ đánh giá bằng mắt: bóng phản xạ có sạch không, vật thể có còn nét không, màu có tự nhiên không.
>
> **Ca một, tủ kính trưng bày cây cảnh.** Đây là ca mà RDNet vượt DSIT rõ nhất. Gói mặc định của ứng dụng — RDNet chạy full-res, hai lượt, TTA lật ngang — xóa sạch lớp sương trên lá và vệt chói trên giỏ bạc, mà không làm bệt màu. Nhưng còn sót một chỗ: bóng ô tô đỗ ngoài đường phản chiếu trong **hốc tối phía trên cùng**.
>
> Lý do rất vật lý, và em muốn nói rõ vì nó giải thích giới hạn của cả hướng tiếp cận: ở vùng nền gần như đen, lớp truyền qua xấp xỉ 0, nên ảnh quan sát gần như **chính là** ảnh phản xạ. Một mô hình phân biệt không dám quyết định xóa một vật thể có thật trong ảnh để điền vào màu đen — vì về mặt xác suất, đó là một quyết định sai.
>
> **Ca hai, tủ kính bảo tàng.** Sương mờ bên trái được xóa tốt, màu giữ được. Nhưng bản đồ Việt Nam và ảnh chân dung phản chiếu **sắc nét** trên tường xám thì không xóa được.
>
> Đây là minh chứng rõ nhất cho giới hạn của nhóm mô hình phân biệt khi phản xạ nằm **đúng tiêu cự** và có ngữ nghĩa giống vật thật. Và đó chính là lý do em đặt hướng phát triển ở phần kết luận.

**Thao tác:** nói "không có ground truth" ngay đầu, rõ ràng — để hội đồng không hỏi lại.

**Chuyển ý:** "Từ những ca như vậy, em đóng gói thành một ứng dụng để thử nhanh. Em xin mời thầy cô xem trực tiếp."

---

## Slide 16 — Ứng dụng demo GlareOff

**40 giây · Mục đích:** giới thiệu kiến trúc đủ để hiểu, rồi chuyển sang chạy app thật.

**Lời nói:**

> Ứng dụng demo em viết lại hoàn toàn, từ Gradio sang kiến trúc web: giao diện React 19 chạy Vite, backend FastAPI ở cổng 7860 phục vụ cả API lẫn bản build tĩnh. Có chín endpoint.
>
> Ba màn hình: **Single Studio** để kéo thanh trượt trước sau và xem riêng từng lớp; **Compare Studio** để so nhiều phương pháp trên cùng một ảnh; và màn hình tra cứu số liệu của 494 cặp.
>
> Vấn đề kỹ thuật lớn nhất là **bộ nhớ**. RTX 5060 Ti chỉ có 16 GB, mà ba mô hình cộng lại đã hơn 7 GB chỉ riêng checkpoint, nạp cùng lúc là tràn sang bộ nhớ chia sẻ và chậm khủng khiếp. Nên em cho ứng dụng **chỉ giữ một mô hình trên GPU**, đổi mô hình thì giải phóng ngay. Nhờ vậy đỉnh bộ nhớ ổn định dưới 4 GB.
>
> Giờ em xin chạy thử.

**Thao tác:** Alt-Tab sang cửa sổ app. **Không** đọc chi tiết endpoint trên slide — để dành cho câu hỏi.

---

# Phần demo trực tiếp (khoảng 100 giây)

Chuẩn bị: app đang mở ở Gói 1, ảnh tủ kính cây cảnh đã nạp sẵn, GenSIRR tắt.

### Bước 1 — Single Studio, thanh trượt trước sau (25 giây)

Thao tác: kéo thanh trượt từ trái sang phải, chậm.

> Đây là ảnh gốc, chụp qua tủ kính. Bên phải là kết quả. Em kéo chậm để thầy cô thấy chỗ thay đổi: lớp sương trên lá biến mất, còn **cái giỏ bạc vẫn giữ nguyên chi tiết** — nếu mô hình làm bệt đi thì chỗ đó sẽ mất vân.

### Bước 2 — Xem lớp R và mặt nạ M (25 giây)

Thao tác: bật chế độ xem lớp phản xạ R, rồi mặt nạ M.

> Đây là lớp phản xạ mà mô hình tách ra — phần bị loại bỏ. Còn đây là **mặt nạ M**: chỗ trắng là nơi có phản xạ và được xử lý, chỗ đen là vùng sạch được **giữ nguyên ảnh gốc**. Thầy cô để ý mặt nạ bám đúng theo cạnh của lá và của giỏ, không tràn ra nền.

### Bước 3 — Compare Studio, RDNet và DSIT (25 giây)

Thao tác: chuyển sang Compare Studio, chọn cùng ảnh, so RDNet với DSIT.

> Cùng một ảnh, so hai mô hình. RDNet cho kết quả sạch hơn trên ảnh này, đúng như số liệu ở slide 8 khi nói RDNet thắng ở cảnh thực. DSIT giữ được chi tiết nhưng còn vệt sương nhẹ ở góc phải.

### Bước 4 — Nói về bộ nhớ, không bật GenSIRR (25 giây)

Thao tác: mở bảng thông số, chỉ số VRAM đang dùng.

> Đây là bộ nhớ đang dùng, dưới 4 GB trên 16 GB. Nếu em đổi sang mô hình khác, ứng dụng giải phóng mô hình cũ trước rồi mới nạp mô hình mới — nên không bao giờ tràn.
>
> Còn công tắc **GenSIRR** ở đây, em để tắt mặc định. Đó là hướng tạo sinh, cần tải mô hình 22 GB hoặc gọi qua Hugging Face, nên em không đưa vào phần so sánh chính. Em chỉ nhắc để thầy cô biết nó có tồn tại như một tùy chọn.

### Câu chốt trước khi rời demo

> Điểm em muốn thầy cô thấy ở phần demo này không phải là ảnh đẹp, mà là **vùng nền sạch được giữ nguyên** và **chi phí bộ nhớ có kiểm soát** — đó là hai thứ em mất nhiều thời gian nhất khi làm.

### Ba phương án khi demo gặp sự cố

| Sự cố | Xử lý ngay | Câu nói để giữ nhịp |
|---|---|---|
| App không chạy, lỗi cổng | Mở thư mục `outputs/` hoặc `figures/comparison_grid_good.png` đã mở sẵn | "Em có ảnh kết quả xuất sẵn, thầy cô xem trên đây cũng đủ, em xin gửi link repo để thầy cô chạy lại sau." |
| Suy luận quá 30 giây | Giảm còn ảnh nhỏ hơn, hoặc chuyển Compare Studio đã có kết quả cache | "Ảnh này chạy hai lượt nên lâu, em chuyển sang ảnh đã chạy xong." |
| Máy nóng, GPU tụt xung | Bỏ qua demo, sang kết luận | "Máy đang bị giới hạn xung, em xin phép dùng ảnh đã xuất." |
| Bị hỏi khi đang demo | Trả lời xong mới thao tác tiếp, không vừa nói vừa bấm | "Em xin trả lời câu này trước rồi làm tiếp thao tác." |

---

## Từ demo sang kết luận

Câu chuyển, nói khi đã quay lại màn hình trình chiếu:

> Như vậy là em đã đi hết phần phương pháp, thực nghiệm và ứng dụng. Em xin tóm lại những gì làm được và những gì còn mở, ở phần tiếp theo.

*(Slide 17 và 18 — Tổng kết và Hỏi đáp — cần kịch bản riêng; nói nếu cần.)*
