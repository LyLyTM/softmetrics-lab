# softmetrics-lab

Kiểm chứng chính xác các metric mềm kiểu soft-ChrF / soft-BLEU / soft-ROUGE
(thay khớp n-gram rời rạc bằng số đếm n-gram kỳ vọng), theo hướng của bài
"Soft Metrics: Continuous Relaxations of ChrF, BLEU, and ROUGE"
(arXiv:2612.34587, nộp 21/12/2026). Chỉ đọc abstract nên đây là tái dựng
tường minh, không phải tái lập code/số liệu của tác giả: giả thuyết là phân
phối tích theo vị trí (mỗi vị trí một phân phối `Fraction` chính xác trên
token), tham chiếu cố định, và mọi kỳ vọng điểm cứng đều tính bằng liệt kê
toàn bộ chuỗi — không lấy mẫu, không xấp xỉ, trừ exp/log của BLEU.

Hai tử số mềm được tách bạch vì hai khẳng định trong abstract kéo hai hướng:

- `expected_count`: `sum_g min(E[c_hyp(g)], c_ref(g))` — cắm số đếm kỳ vọng
  vào phép clip (đúng nghĩa đen "expected n-gram counts").
- `expected_clipped`: `E[sum_g min(c_hyp(g), c_ref(g))]` — kỳ vọng của tử số
  cứng.

## Phát hiện chính (benchmark 8 bảng, test 19 ca)

- **Đẳng thức xác định đúng tuyệt đối**: census 10.164 cặp (bảng chữ 3, dài
  ≤5) soft = hard chính xác cho ROUGE-1/2, chrF và BLEU, 0 lệch.
- **Nhưng trên đầu vào xác suất, bản cắm-số-đếm-kỳ-vọng luôn lạc quan**:
  `min` lõm nên Jensen cho tử số mềm ≥ kỳ vọng tử số cứng, và vì F của ROUGE
  tuyến tính theo số khớp bị clip (`F1 = 2m/(|hyp|+|ref|)`), khoảng lệch có
  công thức đóng `2(A-B)/(|hyp|+|ref|) ≥ 0`. Đo ngẫu nhiên: F1 lệch trung
  bình +0,065…+0,097, chrF +0,021…+0,025, BLEU +0,085…+0,153, không ca nào
  âm. Bản `expected_clipped` thì khớp kỳ vọng điểm cứng **chính xác** cho
  ROUGE mọi bậc n, và cho chrF khi hai độ dài bằng nhau (p trung bình = r
  trung bình nên F tuyến tính); lệch độ dài mới lộ khe Jensen của F_beta,
  nhưng rất nhỏ (+0,0001…+0,0003).
- **Hedging đạt điểm mềm hoàn hảo**: tham chiếu L token phân biệt, mọi vị trí
  đều trên L token đó thì soft F1 = 1,0 với mọi L, trong khi kỳ vọng F1 thật
  đúng bằng `1-(1-1/L)^L` (L=2: 0,750; L=7: 0,660) và tiến về `1-1/e ≈ 0,632`.
  Điểm mềm thưởng việc "rải khối lượng phủ kín tham chiếu" — đúng hành vi
  một mô hình tối ưu trực tiếp metric mềm sẽ học. Bigram gần như không có khe
  này (soft F2 0,122 so kỳ vọng 0,118 ở L=7) vì số đếm kỳ vọng bigram không
  phủ được tham chiếu.
- **Gradient mềm gần hướng REINFORCE nhưng phóng đại và lệch**: cosine trung
  bình ~0,92 (min 0,72), chuẩn lớn hơn 1,4–1,6 lần. Bù lại REINFORCE một mẫu
  cực nhiễu: cần ~150–640 mẫu mới đạt SNR=1 ở L=4–6, còn gradient mềm xác
  định và rẻ (số hạng cửa sổ đa thức theo L thay vì V^L trạng thái liệt kê).
- **Tối ưu hoá phơi bày khe**: leo gradient từ gần đều, tối đa soft dừng ở
  vùng hedging (soft 0,989 nhưng kỳ vọng thật chỉ 0,692, xác suất lớn nhất
  mỗi vị trí ~0,35), trong khi leo theo kỳ vọng thật tới 0,995. Tối ưu metric
  mềm không tương đương tối ưu metric kỳ vọng — nó có cực trị giả.
- **BLEU cứng gần như luôn 0** ở quy mô này (P=0,97–0,99) trong khi soft BLEU
  dương rõ; smoothing +0,1 thu hẹp khe từ ~+0,06…+0,09 xuống ~+0,035 nhưng
  không xoá.
- **Làm sắc phân phối thu hẹp khe** (T=1: +0,066 → T=0,1: +0,018) nhưng khe
  không đơn điệu theo entropy ở vùng giữa.
- **Brevity penalty**: cắm độ dài kỳ vọng vào BP thổi phồng mạnh — độ dài
  {2,10}, tham chiếu 6: BP(E[len])=1,0 nhưng E[BP]=0,568.
- **Mù tương quan**: cùng marginal đều (a/b), kỳ vọng khớp unigram bị clip
  dao động 1 (tương quan hoàn hảo) → 3/2 (độc lập) → 2 (phản tương quan);
  metric mềm theo marginal từng vị trí không thấy được điều này, phải dùng
  marginal cửa sổ chung cho n-gram bậc cao.

## Chạy

```bash
python3 -m unittest discover -s tests   # 19 test
python3 -m benchmarks.bench             # 8 bảng
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact-arithmetic audit of soft ChrF/BLEU/ROUGE (expected n-gram counts,
arXiv:2612.34587, abstract only — an explicit reconstruction). Soft equals
hard exactly on deterministic inputs (10,164-pair census, 0 mismatches), but
the plug-in expected-count numerator always overestimates the expected hard
score (Jensen through the concave clip; closed-form ROUGE gap), while the
expected-clipped numerator matches it exactly. Uniform hedging over the
reference tokens scores soft F1 = 1.0 for every length while the true
expected F1 is 1-(1-1/L)^L → 1-1/e, and gradient ascent on the soft score
stalls at that hedging plateau (0.989 soft / 0.692 expected) instead of
reaching the true optimum (0.995). Soft gradients point close to exact
REINFORCE (cosine ≈0.92) with 1.4–1.6× the norm, at polynomial cost instead
of V^L enumeration or hundreds of REINFORCE samples for SNR 1.

## Giấy phép

MIT — xem `LICENSE`.
