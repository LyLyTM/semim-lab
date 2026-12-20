# semim-lab — M-estimation bán giám sát với dữ liệu không nhãn đa nguồn không đồng nhất

Mô phỏng chính xác bài báo **Fengchuan Zhang, Jiangyu Guo, Ruiyue Yang,
Guanzhou Chen, Shuangge Ma, Zechen Zhou, Liang Sun & Sanguo Zhang,
"Semi-supervised M-estimation with multi-source heterogeneous data"**
(arXiv:2612.27777, nộp 17/12/2026; đã đọc abstract + toàn văn HTML
Mục 1–6).

Bài toán: một mẫu có nhãn nhỏ, kèm dữ liệu không nhãn từ nhiều nguồn
(trung tâm/thời gian/quần thể khác nhau) mà phân phối covariate lệch
nhau. Gộp bừa mọi nguồn có thể tệ hơn chỉ dùng dữ liệu có nhãn
(negative transfer). Phương pháp của bài báo: (1) biến đổi covariate
thành `z = (x, x², …, x^α)`; (2) tóm tắt mỗi miền bằng mean/covariance
của `z`; (3) phân cụm các miền không nhãn bằng cây khung nhỏ nhất
(MST) trên mean và trên covariance, cắt cạnh dài; (4) chọn miền
"informative" bằng phạt tách đa hướng lõm CMDSP (MCP) kéo mean/
covariance của miền có nhãn về cụm gần nhất, miền được chọn khi thuộc
cả hai cụm được kéo tới; (5) ước lượng bằng hồi quy có trọng số (6)
trên dữ liệu có nhãn, trọng số khớp mean của `z` với mẫu gộp có
nhãn + không nhãn đã chọn. Lý thuyết: chọn đúng tập informative
(Theorem 2), chuẩn tiệm cận với bias `B_μ` theo độ lệch mean của miền
đã chọn và hạng tử `R_Σ` theo độ lệch covariance (Theorem 3), MSE
tách bias² − giảm phương sai (Corollary 1).

Repo này dựng **analogue chính xác tuyệt đối** bằng `Fraction` (thư
viện chuẩn thuần), giữ nguyên cơ chế, đơn giản hoá ghi rõ:

- **Lớp chính xác**: `x` trên support hữu hạn `{-3,…,3}`, miền có nhãn
  Binomial(6, 1/2) dịch tâm 0, hồi quy thật bậc hai `y = 1 + x + x² + ε`,
  mô hình làm việc tuyến tính `w = (1, x)`, `z = (x, x²)`. Bảy miền
  không nhãn: giống hệt, khớp mô-men bậc cao (cùng mô-men 0–5, khác
  phân phối), lệch mean nhỏ/lớn, lệch covariance thuần phình/co
  (giữ nguyên `μ_z`, chỉ đổi `Var(x²)`), lệch cả hai. `θ*`, ma trận
  chiếu score `A`, bias `B_μ`, covariance Theorem 3(iii) và MSE tiệm
  cận của **mọi tập con** miền (2⁷) đều là phân số chính xác. Bài toán
  proximal CMDSP (3) giải chính xác trong 1-D; MST dùng khoảng cách
  bình phương chính xác.
- **Lớp float**: tái lập thiết kế Example 1 của bài báo ở `p = 2`
  (covariate Gaussian AR(0,8), 6 miền nhiễu mean/covariance đúng các
  `ε` của bài báo), pipeline đủ 5 bước + sai số sandwich Mục 2.4.
  Hằng số tuning cố định theo bội số của tốc độ `φ_μ = √(q/n₀)`,
  `φ_Σ = √(q²log q/n₀)` thay cho validation split của bài báo; không
  cross-fitting trong `V₁`. Đây là analogue, không tái lập Bảng 2–5
  của bài báo (p = 5, n_k = 5000, dữ liệu gait thật).

## Phát hiện chính (benchmark 15 bảng, ~63 giây)

- **CMDSP có vùng chết mà bài báo không nêu.** Với một cụm cách
  `z̄⁽⁰⁾` khoảng `d`: `d ≤ λ` thì `μ̂` trùng tâm cụm (chọn được);
  `d ≥ aλ` thì `μ̂ = z̄⁽⁰⁾` (neo lại, đúng bài báo); nhưng
  `λ < d < aλ` (a = 3 nên vùng rộng `2λ`) nghiệm toàn cục chính xác
  nằm **giữa đường** — kéo một phần, không trùng cụm nào — nên theo
  định nghĩa (5) tập chọn rỗng. Ví dụ λ = 1, d = 2: `μ̂ = 1/2`, mục
  tiêu 5/4, thắng cả hai đầu mút. Hệ quả đo được: pipeline float với
  `λ = 0,5·√(q/n₀)` chọn rỗng 90% số lần, `λ = 1×` rỗng 50%,
  `λ = 3×` rỗng 2% và chọn đúng hai miền informative 98%. Lasso lồi
  không có vùng chết nhưng luôn bị kéo về cụm xa (d = 4, λ = 1 vẫn
  kéo 1 đơn vị) — đúng đánh đổi bài báo mô tả, cộng thêm vùng chết ở
  phía lõm.
- **Co rút (shrinkage) là đường cứu thứ hai ngoài chọn miền.** Ước
  lượng tuyến tính hoá `θ̂_sup − γ·M⁻¹Aᵀ(z̄_A − z̄₀)` có `γ*` tối ưu
  chính xác: miền informative `γ* = 1 − c*` đúng như bài báo; thêm
  miền lệch mean nhỏ `γ* = 0,805` so `1 − c* = 0,960`; miền lệch
  mean nhỏ dùng một mình `γ* = 0,342` đưa MSE 0,0752 → 0,0475
  (dưới supervised 0,0583); **pool toàn bộ 7 miền** với
  `γ* = 0,041` đưa MSE 0,7345 → 0,0570, vẫn dưới supervised. Chọn
  miền đặt `γ ∈ {0, 1−c*}` theo từng miền; co rút liên tục cứu được
  cả tập miền tệ nhất, đổi lại cần ước lượng độ lệch.
- **Oracle tập con không trùng tập informative.** MSE tiệm cận chính
  xác (n₀ = 250, n_k = 2000): supervised 0,0583; informative (giống
  hệt + khớp mô-men bậc cao) 0,0285 (tỉ số 0,489); tập con tốt nhất
  trong 128 tập là informative + cả hai miền lệch covariance thuần
  0,0276 (0,474). Miền lệch covariance thuần có bias đúng 0 và chi
  phí phương sai chỉ qua hệ số `(1−c*)²ρ` rất nhỏ khi không nhãn
  nhiều, nên tiêu chí covariance loại chúng là bỏ phí cỡ mẫu gần như
  miễn phí; ở cùng cỡ mẫu, co covariance (0,02791) chỉ nhỉnh hơn
  phình (0,02796) khoảng 0,2%. Ngược lại pool-all tệ gấp 12,6 lần
  supervised, miền lệch cả mean+covariance dùng một mình tệ gấp
  336 lần.
- **Vùng informative co đúng `1/√n₀`.** Hệ số phóng độ lệch mean hoà
  vốn `s*` (MSE bằng supervised) của tập informative + miền lệch
  nhỏ: 3,61 → 2,28 → 1,14 → 0,57 khi n₀ = 100 → 4000 với
  n_k = 8n₀, tỉ số 6,32 = √40 chính xác — bản số của Hình 3 bài báo
  (vùng informative co khi mẫu có nhãn chính xác hơn). Ở n₀ = 4000,
  n_k cố định 2000, thêm miền lệch nhỏ đã làm MSE tệ hơn supervised
  (tỉ số 1,30).
- **Bias chỉ sống trên hình chiếu `r_tᵀΔ_μ`.** Độ lệch mean trực giao
  với `r₁ = A M⁻¹e₁` cho bias hệ số góc đúng 0 dù `‖Δ_μ‖` lớn (bias
  dồn sang hệ số chặn) — tiêu chí khoảng cách Euclid của bài báo bảo
  thủ theo hướng. Miền lệch mean nhỏ ở đây bias chủ yếu vào hệ số
  góc (0,076 so 0,005 hệ số chặn khi thêm vào informative).
- **Sai đặc tả là nhiên liệu, đúng Mục 1.** `b₂ = 0` (mô hình đúng):
  `A = 0` chính xác, mọi tập con cho MSE bằng supervised, bias 0 kể
  cả pool-all. Tỉ số MSE informative đi 1,000 → 0,812 → 0,620 →
  0,489 → 0,441 khi `b₂ = 0 → 2`, trong khi pool-all tệ dần tới gấp
  13,7 lần. Bậc đa thức: `α = 1` tỉ số 0,731; `α = 2` 0,489;
  `α = 3` 0,167 vì `E[s|x]` là bậc ba nên `V_δ = σ²M` chính xác —
  và GBIC của Mục 2.5 chọn `α = 3` trong 100% số lần mô phỏng
  (pipeline float ở đây cố định α = 2 nên mức cải thiện khiêm tốn
  hơn bài báo, xem dưới).
- **Clustering MST quyết định tần suất chọn, không quyết định MSE ở
  quy mô này.** Pipeline float n₀ = 250: có clustering chọn đúng hai
  miền informative 97%, rỗng 3%; bỏ clustering (mỗi miền một cụm)
  chọn đúng tụt còn 35%/24%, rỗng 41% — nhưng MSE proposed gần như
  không đổi (0,0806 so 0,0805) vì rỗng thì lùi về supervised và một
  miền informative đơn lẻ vẫn giúp. Thất bại ở đây là âm tính giả
  (rỗng), không phải dương tính giả như Hình 2 bài báo lo (miền lệch
  được chọn 0% cả hai cách).
- **Cutoff MST tỉ lệ theo n₀ là điểm gãy khi n_k cố định.** Chọn
  đúng giảm 97% → 92% → 78% khi n₀ = 250 → 500 → 1000 (n_k = 2000 cố
  định): khoảng cách miền–miền không co theo n₀ nhưng cutoff
  `C·φ_{n₀}` thì co, cụm informative bị cắt vụn. Lý thuyết cần
  `n₀ ≲ n_B` và cutoff nằm giữa hai bậc độ lớn (Theorem 1); thực
  hành validation của bài báo có thể né, hằng số cố định thì không.
- **MST single-linkage nối chuỗi qua miền cầu nối.** Miền informative
  tại 0 và 0,1, miền cầu nối cách đều `s`, miền xa tại 3,0, cutoff
  0,35: `s = 0,4` còn tách được, `s = 1/3` toàn bộ 11 miền dính một
  cụm — miền xa gấp 30 lần khe informative vẫn vào cụm chỉ cần cầu
  nối đủ dày.
- **Negative transfer và độ phủ ở analogue p = 2.** Pool-all MSE gấp
  ~18 lần supervised (1,626 so 0,0904, n₀ = 250), proposed 0,0806,
  oracle 0,0782 — cải thiện ~11% so supervised, nhỏ hơn nhiều mức
  ~48–58% của bài báo ở p = 5 (ở đây phần score giải thích được bởi
  z bậc hai ít hơn). Quét thang lệch: pool đã tệ gấp ~2 lần
  supervised ở thang 0,25 và proposed cũng hụt dưới supervised ở
  thang đó (0,0812 so 0,0763, chọn nhầm miền lệch 12%) trước khi
  thắng trở lại từ thang 0,5. Độ phủ khoảng 95% proposed
  0,90–0,97 qua các tọa độ/n₀.
- **Trọng số (6) có thể âm và cực đoan.** `z̄_A` xa: trọng số nhỏ
  nhất −4,00, lớn nhất 15,14, cỡ mẫu hiệu dụng 0,29/10, trong khi
  trung bình trọng số vẫn đúng 1 và đẳng thức khớp mean của Mục 2.4
  đúng chính xác từng phân số.

## Chạy

```bash
python3 -m unittest discover -s tests   # 29 test, ~8 giây
python3 benchmarks/bench_semim.py       # 15 bảng, ~63 giây
```

Thư viện chuẩn thuần, Python ≥ 3.10.

## Giới hạn

Analogue hữu hạn/tuyến tính hoá: MSE lớp chính xác là MSE tiệm cận
Theorem 3(iii) (không phải MSE mẫu hữu hạn của pipeline chọn miền);
pipeline float p = 2, α = 2 cố định, hằng số tuning cố định thay
validation split, không cross-fitting, không DRESS/PSS, không dữ
liệu gait. Vùng chết CMDSP là tính chất của bài toán proximal (3)–(5)
đúng như viết; thuật toán ADMM của bài báo có thể phân loại cụm theo
cách khác ở vùng giữa — phụ lục thuật toán không nằm trong toàn văn
HTML đã đọc.

## English summary

Exact finite-support analogue of semi-supervised M-estimation with
multi-source heterogeneous unlabeled data (arXiv:2612.27777). With a
rational discrete design, population moments, the score projection,
Theorem 3(iii) bias/covariance and the asymptotic MSE of all 128
unlabeled-domain subsets are exact fractions; a float layer runs the
full five-step pipeline (MST clustering, CMDSP selection, weighted
estimation, sandwich SEs) on the paper's Example 1 design at p = 2.
Findings: the CMDSP proximal problem has a dead zone
`lambda < d < a*lambda` where the exact minimizer is a partial pull
and the selected set (5) is empty (90% empty selections at small
lambda in simulation); continuous shrinkage gamma rescues even
pooling all domains (MSE 0.73 -> 0.057, below supervised); the
oracle subset includes pure covariance-shifted domains that the
moment criterion excludes; the break-even mean-shift scale shrinks
exactly like 1/sqrt(n0); bias lives only on the projection
`r_t^T Delta_mu`; MST clustering drives selection frequency
(97% vs 35% without) but not MSE at this scale, and n0-scaled
pruning cutoffs break when domain sizes stay fixed.
