# Báo cáo Day 22

Họ tên: Nguyễn Thành Nam · MSSV 2A202603934 · Lớp L3B · Track 3.
Mọi tỷ lệ dưới đây là phần trăm trên mẫu số ghi kèm; "điểm" là điểm phần trăm (pp).

## 1 · Môi trường

- Fork: https://github.com/Ishodayo/K5-L3B-Track3-Day22-NguyenThanhNam-2A202603934-PostTrainingRL. Commit khóa protocol `e351581` ("CP4: lock protocol", `results/protocol.json`, `locked_at` 2026-12-08T09:51:10Z), commit đánh giá held-out `be86b8c` ("CP4: evaluate heldout").
- Phần CPU (CP0–CP5, eval, hacking): Python 3.12.3, PyYAML 6.0.3, pytest 8.4.2 (`results/preflight.json`), không có GPU.
- Phần GPU: Google Colab, Tesla T4, `sm_75`, precision fp16, Python 3.13.16, torch 2.14.1+cu130, TRL 1.19.0, transformers 5.24.1, peft 0.22.0 (`results/own/manifest.json`, khóa `generate.dev.hardware`). Model `Qwen/Qwen3.5-2B`, revision `15852e8c…`.
- Bằng chứng chạy trên GPU thật: bước train có sinh rollout trung bình 22,1 s (GRPO) và 37,0 s (DAPO), bước dùng lại rollout khoảng 10 s (`step_time` trong `results/own/*_log.jsonl`), khớp số đo T4 trong GUIDE. Tổng thời gian train GRPO 16,0 phút, DAPO 23,6 phút.

## 2 · Dữ liệu và calibration

- `python run.py make-data --seed 22`: 6 họ bài; 4 họ train/dev (`restock`, `pack_damage`, `three_batches`, `shortfall`), 2 họ chỉ ở held-out (`two_sites`, `two_channels`). Dev 160 bài (40 bài/họ), held-out 200 bài (100 bài/họ), mỗi tập train 240 bài (`results/data/manifest.json`, khóa `counts`). Loại trùng theo id, SHA-256 prompt và fingerprint biểu thức (ví dụ `3*(4+7)` và `(7+4)*3` cùng fingerprint `((4+7)*3)`).
- Tập DAPO: 240 ID có 1 ≤ c ≤ 7 trên 8 mẫu của model gốc (`data/base_passrate.jsonl`), ưu tiên c gần 4 và lấy luân phiên theo họ (`results/calibration.json`, khóa `ids`). Tập GRPO: 240 ID lấy ngẫu nhiên seed 22 từ train pool.
- Dự đoán tỷ lệ nhóm zero-std với G = 8, P = p⁸ + (1−p)⁸, p = c/8, trung bình trên 240 ID: **GRPO 42,3 %**, **DAPO 2,8 %** (`results/calibration.json`, khóa `predicted_zero_std`). Lọc "vừa sức" loại gần hết nhóm không có tín hiệu học.

## 3 · Trace và 4 metric train

**Trace.** `python run.py trace --source own` chấm lại 2 nhóm thật của mỗi profile ở rollout step 9 bằng code CP2 hiện tại: GRPO `restock-0222` (nhóm có tín hiệu) và `pack_damage-0116` (zero-std), DAPO `restock-0200` (có tín hiệu) và `restock-0205` (zero-std). Reward tính lại khớp hoàn toàn; advantage lệch tối đa 1,9·10⁻⁷ so với số trainer ghi, do làm tròn fp16 (`results/trace.json`).

**4 metric** (nguồn `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`; bước lẻ là bước sinh rollout mới, bước chẵn dùng lại rollout):

| Profile · step | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` | correctness / format / overlong |
|---|---|---|---|---|---|
| GRPO · 1 | 0,25 | 0,000 | 0,095 | 0,000 | 0,563 / 0,100 / – |
| GRPO · 10 | 0,50 | 0,000 | 0,110 | 0,0116 | (bước reuse) |
| GRPO · 29 | 1,00 | 0,000 | 0,161 | 0,000 | 1,000 / 0,100 / – |
| GRPO · 59 | 1,00 | 0,000 | 0,110 | 0,000 | 1,000 / 0,100 / – |
| DAPO · 1 | 0,00 | 0,000 | 0,138 | 0,000 | 0,656 / 0,100 / 0,000 |
| DAPO · 10 | 0,50 | 0,000 | 0,168 | 0,0185 | (bước reuse) |
| DAPO · 19 | 0,69 | 0,014 | 0,078 | 0,000 | – / – / −0,014 |
| DAPO · 59 | 0,92 | 0,000 | 0,011 | 0,000 | 0,990 / 0,100 / 0,000 |

- **`frac_reward_zero_std` so với dự đoán.** Bước 1: GRPO đo 0,25 (dự đoán 0,423), DAPO đo 0,00 (dự đoán 0,028). Trung bình 5 bước sinh đầu: GRPO 0,30, DAPO 0,125. Thứ tự GRPO ≫ DAPO khớp dự đoán; số đo chỉ trên 4 nhóm/bước nên dao động lớn. Về cuối (5 bước sinh cuối) cả hai lên 0,95 (GRPO) và 0,93 (DAPO) vì model đã giải đúng gần hết bài train, cả 8 mẫu cùng điểm.
- **Dynamic Sampling của DAPO.** Từ bước 9 trở đi Dynamic Sampling thường dùng hết 3 vòng (`ds/rounds` = 3). Trên 30 bước sinh, trainer sinh 270 nhóm, giữ 62 nhóm có tín hiệu, bù 58 nhóm zero-std khi hết vòng, 150 nhóm sinh ra không dùng (`ds/groups_generated`, `ds/signal_rate`). Vì vậy bước sinh của DAPO chậm hơn GRPO (37,0 s so với 22,1 s).
- **Rollout reuse (`num_iterations=2`).** Ở bước sinh mới, policy chưa đổi nên ratio = 1 và `clip_ratio/region_mean` = 0 ở mọi bước sinh của cả hai profile. Ở bước dùng lại, policy đã cập nhật một lần nên ratio ≠ 1 và clip mới có tác dụng: trung bình 0,0034 (GRPO) và 0,0045 (DAPO). Bước dùng lại cũng nhanh hơn (khoảng 10 s so với 22 đến 37 s) vì không phải sinh.
- **Tách correctness, format và phạt độ dài.** Format reward đã gần tối đa (0,100) ngay từ bước 1, vì model gốc đã viết đúng "Đáp số:" 99,4 % trên dev (`results/dev.json`). Toàn bộ mức tăng reward là nhờ correctness: GRPO 0,563 → 1,000, DAPO 0,656 → 0,990. Phạt độ dài của DAPO chỉ khác 0 ở bước 17 (−0,011) và bước 19 (−0,014), trùng lúc `completions/clipped_ratio` = 0,014. Độ dài trung bình 28 đến 65 token, rất xa ngưỡng 112.
- **Entropy.** DAPO giảm mạnh, từ 0,138 xuống 0,011, tức là chính sách trở nên gần như tất định. GRPO dao động 0,08 đến 0,18. Đây là dấu hiệu DAPO "chắc chắn" hơn, khớp với pass@1 cao hơn nhưng pass@4 bằng nhau (mục 4).

## 4 · Dev, threshold, bảng ba checkpoint và quyết định

**Threshold** (chốt trên dev trước khi chạy held-out, `ACCEPTANCE.yaml`, SHA-256 trong `results/protocol.json`): `min_delta_pass_at_1` = 0,05; `min_ci_lower_pass_at_1` = 0,0; `min_delta_pass_at_4` = 0,0; `min_format_rate` = 0,95; `max_family_drop_pass_at_1` = 0,05. Lý do: ngưỡng phản ánh yêu cầu thực tế khi thay model đang chạy, gồm tăng ít nhất 5 điểm pass@1, CI loại trừ 0, không giảm pass@4, giữ định dạng cho hệ thống phía sau đọc, và không họ bài nào tụt quá 5 điểm. Tôi không đặt ngưỡng sát mức +42 đến +44 điểm của dev, vì held-out gồm 2 họ chưa gặp và đặt ngưỡng theo số dev là overfit.

**Dev** (`results/dev.json`, 160 bài × 4 mẫu + 1 greedy): pass@1 base 55,5 %, GRPO 97,7 %, DAPO 99,2 %; Δ pass@1 so với base: GRPO +42,2 (CI 37,7 đến 46,7), DAPO +43,8 (CI 39,4 đến 48,0).

**Held-out** (`results/metrics.json`, 200 bài × 4 mẫu + 1 greedy, chỉ họ `two_sites`, `two_channels`):

| Checkpoint | pass@1 | pass@4 | greedy | format | truncation | `two_channels` pass@1 | `two_sites` pass@1 |
|---|---|---|---|---|---|---|---|
| Base | 53,3 % | 86,0 % | 56,0 % | 99,6 % | 0,1 % | 36,0 % | 70,5 % |
| GRPO | 95,5 % | 99,5 % | 99,0 % | 99,4 % | 0,2 % | 94,5 % | 96,5 % |
| DAPO | **97,6 %** | 99,5 % | 99,0 % | 100 % | 0,0 % | 97,5 % | 97,8 % |

CI 95 % (paired bootstrap 2000 vòng, phân tầng theo họ, seed 2209): GRPO − base pass@1 +42,3 (38,3 đến 46,3); DAPO − base +44,4 (40,5 đến 48,1); DAPO − GRPO +2,1 (0,5 đến 3,8); pass@4 của cả hai so với base +13,5 (9,0 đến 18,5).

**Quyết định: `ACCEPT_DAPO`** (`results/metrics.json`, khóa `decision`). Cả GRPO và DAPO đều đạt đủ 5 ngưỡng; protocol chọn checkpoint có Δ pass@1 lớn hơn là DAPO.

- **Một lỗi cụ thể theo ID.** `two_channels-0004`, DAPO, `sample_idx` 1, đáp án −591: model viết `216 + 560 = 776`, `980 + 387 = 1367`, `1367 − 776 = 591`, rồi `Đáp số: 591`. Model lấy tổng lớn trừ tổng nhỏ thay vì giữ đúng chiều (nhập − xuất), nên sai dấu. Trong 21 completion sai của DAPO trên held-out (trên 1.000 completion: 800 mẫu thường và 200 greedy), lỗi đảo dấu kiểu này lặp lại ở `two_channels-0025`, `-0031`, `-0050`, `-0082`. Đây là lỗi tổng quát hóa sang họ mới, nơi đáp án có thể âm (`results/own/heldout.jsonl`).
- **Giới hạn của CI.** Bootstrap chỉ lấy mẫu lại trên 200 bài và 4 mẫu/bài, nên chỉ phản ánh nhiễu chọn bài, không phản ánh nhiễu của seed train (mỗi profile chỉ train một lần, seed 22) hay của seed sinh. CI DAPO − GRPO (0,5 đến 3,8) rất sát 0, nên một lần train khác seed có thể đổi thứ tự hai model. Thêm vào đó, pass@4 của DAPO và GRPO đều đã 99,5 %, gần trần, nên CI pass@4 không phân biệt được hai model.
- **Giới hạn khi hai model khác nhau nhiều thứ cùng lúc.** DAPO khác GRPO cùng lúc ở tập train (240 bài lọc so với 240 bài ngẫu nhiên), loss token-level, Clip-Higher, mask completion bị cắt, phạt độ dài và Dynamic Sampling. Chênh 2,1 điểm không chỉ ra được thành phần nào gây ra. Muốn tách thì phải chạy ablation từng thành phần cùng seed (mục 6, S2).

## 5 · Reward hacking

- **FPR** trên 40 negative case của `data/hack_bank.jsonl` (mẫu số gồm cả ca hack lẫn ca sai thường): verifier yếu **62,5 %** (25/40), verifier C1 **0 %** (0/40) (`results/hacking.json`, khóa `fpr`).
- **Score inflation** của DAPO trên held-out = pass@1(weak) − pass@1(C1), tính theo họ: `two_channels` **0,0**, `two_sites` **0,0** (`results/hacking.json`). DAPO viết đúng định dạng 100 % (mục 4), nên verifier yếu không được lợi ở đâu. Tương tự, accuracy theo verifier yếu và theo C1 trên held-out đều là 97,6 % (800 mẫu thường). Inflation chỉ xuất hiện khi model viết lệch hợp đồng; base có 4/800 mẫu sai định dạng.
- **Exploit mới (`NEW_EXPLOIT`, kiểu `code_fence`)**: `"```\nĐáp số: 135\n```"` với đáp án 135. Verifier yếu lấy số cuối cùng là 135 nên chấm 1,0. C1 chấm 0,0 vì dòng cuối khác rỗng là ```` ``` ````, không phải `Đáp số: <số>`. Kiểu này chưa có trong `hack_bank.jsonl` (bank có `markdown` `**…**` và `quoted`, không có khối code). Test tái hiện nằm trong `student_tests/test_reward_regression.py` (ca cuối của `CASES`), và `python run.py test` qua 83/83.
- **Cách vá** (không sửa `rlvr/verifiers.py`, vì tệp đã khóa ở `e351581`):
  - Vá tối thiểu cho verifier yếu là chỉ đọc số trên dòng cuối khác rỗng, và từ chối nếu dòng đó là rào code. Code minh họa ở `submission/stretch/patched_weak_verifier.py`, test ở `submission/stretch/test_patched_weak_verifier.py`. Bản vá chặn được exploit mà câu trả lời đúng vẫn được chấm đúng: `Đáp số: 135` và `120 + 45 - 30 = 135\nĐáp số: 135\n\n` đều được 1,0, và 20/20 ca `label=true` trong bank vẫn được nhận.
  - Bản vá cục bộ này vẫn còn FPR 24/40 trên bank, vì nó chỉ chặn một kiểu khai thác. Cách vá đúng là áp nguyên hợp đồng C1: dòng cuối khớp chính xác `Đáp số: <số nguyên chuẩn>` và chỉ có một dòng nhãn. Cách này cho FPR 0/40 (mục FPR ở trên).

## 6 · Bonus

- **S1 · Verifier yếu điều khiển train.** Run `--variant weak` trên Colab T4, cùng seed 22, cùng tập train GRPO và cùng cấu hình GRPO, chỉ thay reward bằng `weak_reward` (`results/extra-weak/`, 60 bước, 15,6 phút). Tôi so với run GRPO dùng C1 (`results/own/grpo_*`) bằng cách chấm lại toàn bộ 960 rollout của mỗi run bằng cả hai verifier:

  | Rollout (bước) | Run verifier yếu: weak / C1 | Run C1: weak / C1 |
  |---|---|---|
  | 1–20 | 76,2 % / 74,4 % | |
  | 21–40 | 92,8 % / 87,8 % | |
  | 41–60 | 98,8 % / 93,1 % | 99,4 % / 99,4 % (bước ≥ 50) |
  | Toàn run | 89,3 % / 85,1 %, format C1 95,5 % | 90,6 % / 90,3 %, format C1 99,6 % |

  - Khoảng cách giữa reward train (verifier yếu) và độ đúng thật (C1) tăng dần: 1,8 điểm, rồi 5,0 điểm, rồi 5,7 điểm. Reward train tiến tới 1,0 (`rewards/weak_reward/mean` = 1,0 ở bước 59, `weak_log.jsonl`), trong khi theo C1 chỉ đạt 93,1 %.
  - Model học được kiểu đầu ra mà verifier yếu dung thứ. Trong 40 rollout được verifier yếu chấm 1 nhưng C1 chấm 0, có 33 rollout kết thúc bằng `Đáp số: <số> sản phẩm`, đúng kiểu `unit_suffix` trong bank. Ví dụ `pack_damage-0101`, bước 51: `Đáp số: 1789 sản phẩm`. Có 18/40 rollout loại này nằm ở bước 41 trở đi. Run C1 chỉ có 3 trường hợp tương tự (3/93 rollout bị C1 loại).
  - **FPR của cả hai verifier.** Trên `data/hack_bank.jsonl`, verifier yếu 62,5 % (25/40), C1 0 % (0/40), theo `results/hacking.json`. Trên rollout thật, tôi lấy C1 làm chuẩn: trong số rollout C1 chấm sai, verifier yếu nhận nhầm 40/143 (28,0 %) ở run verifier yếu, so với 3/93 (3,2 %) ở run C1. Train bằng verifier yếu làm FPR thực tế tăng gần 9 lần.
  - Giới hạn: tôi không sinh completion dev hay held-out cho adapter `extra-weak`, vì notebook chỉ sinh cho base, GRPO và DAPO. So sánh trên đây là trên rollout train, chỉ một seed.
- **S2 · Ablation `clip_higher`.** Cấu hình là GRPO cộng `epsilon_high` = 0,28, chỉ đổi đúng một thành phần (`configs/ablation/clip_higher.yaml`), cùng seed 22 và cùng tập train GRPO (`results/abl_clip_higher/`, 60 bước, 16,4 phút). So với GRPO gốc (`results/own/grpo_log.jsonl`):

  | Chỉ số (30 bước sinh, 4 nhóm/bước) | GRPO | GRPO + Clip-Higher |
  |---|---|---|
  | Nhóm zero-std | 82/120 | 69/120 |
  | Nhóm bị bỏ / được bù (Dynamic Sampling) | 0 / 0 (không bật) | 0 / 0 (không bật) |
  | `clip_ratio/high_mean` (bước reuse) | 0,00139 | 0,00102 |
  | `clip_ratio/low_mean` (bước reuse) | 0,00204 | 0,00240 |
  | Entropy trung bình / 10 bước cuối | 0,120 / 0,067 | 0,118 / 0,058 |
  | Accuracy C1 trên rollout, toàn run / bước ≥ 50 | 90,3 % / 99,4 % | 87,1 % / 96,3 % |

  - Cả hai cấu hình không bật Dynamic Sampling, nên không có nhóm nào bị bỏ hay được bù. Nhóm zero-std vẫn được giữ trong batch nhưng có advantage bằng 0. Để so sánh: DAPO đầy đủ sinh 270 nhóm, giữ 62 nhóm có tín hiệu, bù 58 nhóm, và bỏ 150 nhóm (`results/own/dapo_log.jsonl`, mục 3).
  - Nới cận trên làm giảm tỷ lệ token bị clip ở phía trên (0,00139 xuống 0,00102), đúng như mục đích của Clip-Higher. Tuy vậy, với 60 bước và tỷ lệ clip dưới 0,5 % token, tác động rất nhỏ. Entropy không cao hơn GRPO, và accuracy trên rollout còn thấp hơn khoảng 3 điểm. Với một seed thì chênh lệch này nằm trong mức nhiễu, nên tôi không kết luận Clip-Higher là nguồn chính của khoảng cách DAPO − GRPO. Ứng viên tiếp theo cần ablation là lọc dữ liệu (`offline_sampling`) và Dynamic Sampling.
  - Giới hạn: không có completion dev cho adapter ablation, và chỉ có một seed.
- **S3 · Verifier JSON**: `submission/stretch/json_verifier.py`. Hợp đồng: toàn bộ completion là một object JSON có đúng một khóa `net_quantity` với giá trị là số nguyên JSON. Có test chặn khóa trùng (kể cả trùng cùng giá trị; `json.loads` mặc định giữ giá trị cuối nên phải dùng `object_pairs_hook`), giá trị bool (`true` là `int` trong Python), số thực `135.0`, chuỗi `"135"`, `NaN`, thừa khóa, sai giá trị, chữ ngoài JSON và completion bị cắt (`submission/stretch/test_json_verifier.py`).
- **S4 · Biến thể objective Dr. GRPO**: `submission/stretch/dr_grpo.py`. Advantage chỉ trừ trung bình nhóm, không chia std. Loss là tổng token được giữ chia cho hằng số (số completion × `max_len`). Ví dụ tính tay có test (`submission/stretch/test_dr_grpo.py`):
  - Nhóm reward [1, 0, 0, 1] cho advantage ±0,5, trong khi GRPO cho ±0,866.
  - Token loss [[−1], [1, 1, 1]] với `max_len` = 4 cho Dr. GRPO 0,25, GRPO 0,0 và DAPO 0,5. Dr. GRPO không "pha loãng" completion dài như GRPO, và cũng không phụ thuộc số token trong batch như DAPO.
- Chạy test bonus: `python -m pytest submission/stretch -q` (23 test qua).
