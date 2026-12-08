# Phản tư (reflection) Day 22

Họ tên: Nguyễn Thành Nam · MSSV 2A202603934 · Lớp L3B · Track 3.

## 1 · Nhóm zero-std với p̂ = 0,95 và G = 8

P(zero-std) = 0,95⁸ + 0,05⁸ ≈ 0,6634, tức khoảng 2/3 số nhóm. Đây cũng là giá trị `zero_std_prob(0.95, 8)` của `rlvr/data.py`, được test trong `tests/test_cp1_data.py`.

Khi cả nhóm cùng reward, advantage của mọi completion bằng 0. Với beta = 0 thì không có số hạng KL, nên loss của nhóm đó là −ratio·0 = 0 và gradient bằng 0. Nhóm đó tốn thời gian sinh mà không đóng góp gì cho việc học.

Đối chiếu với run GPU (`results/own/*_log.jsonl`): ở bước 1, GRPO đo 0,25 (dự đoán 0,423) và DAPO đo 0,00 (dự đoán 0,028). Về cuối train, model giải đúng gần hết bài train, tức p̂ tiến về 1, nên `frac_reward_zero_std` lên 0,95 (GRPO) và 0,93 (DAPO), trung bình 5 bước sinh cuối. Đây chính là tình huống p̂ cao trong câu hỏi. DAPO phải sinh đủ 3 vòng Dynamic Sampling mà vẫn bù 58/120 nhóm zero-std.

## 2 · Điểm tăng nhờ format hay nhờ tính đúng?

Điểm tăng nhờ **tính đúng**. Tôi chấm lại 800 mẫu thường trên held-out (`results/own/heldout.jsonl`), mỗi model một lượt:

| Model | Mẫu đạt C1 | P(đúng \| đạt C1) |
|---|---|---|
| Base | 796/800 | 53,5 % |
| GRPO | 794/800 | 96,2 % |
| DAPO | 800/800 | 97,6 % |

Trên dev, tỷ lệ đạt C1 của base đã là 635/640, nên format gần như không đổi, còn P(đúng | đạt C1) tăng từ 55,9 % lên 99,2 % (DAPO). Log train cũng cho thấy cùng điều đó: `rewards/format_reward/mean` ≈ 0,100 ngay từ bước 1, trong khi `rewards/correctness_reward/mean` của GRPO tăng từ 0,563 lên 1,000.

## 3 · Vì sao xếp hạng theo pass@1 và pass@4 có thể khác nhau?

pass@1 đo khả năng đúng ngay ở lần đầu, tức chất lượng của phân phối "trung bình". pass@k với k lớn đo độ phủ: chỉ cần một trong k mẫu đúng. Một model có entropy cao, sinh đa dạng, có thể có pass@1 thấp nhưng pass@4 cao. RL làm phân phối sắc lại (entropy giảm), nên đẩy pass@1 lên mạnh nhưng pass@k tăng ít hơn, có khi còn giảm nếu model bỏ mất những lời giải hiếm mà đúng.

Run của tôi (`results/metrics.json`):
- Base có pass@1 53,3 % nhưng pass@4 86,0 %, khoảng cách lớn do entropy cao.
- GRPO và DAPO cùng pass@4 99,5 %, nhưng pass@1 lần lượt là 95,5 % và 97,6 %.
- Entropy của DAPO giảm từ 0,138 xuống 0,011, còn GRPO dao động 0,08 đến 0,18 (`results/own/*_log.jsonl`).

DAPO sắc hơn nên thắng ở pass@1, nhưng ở pass@4 hai model hòa.

## 4 · CI 95 % DAPO − GRPO và cỡ mẫu

Trên held-out, DAPO − GRPO pass@1 là +2,1 điểm, CI (+0,5 đến +3,8), **không chứa 0** (`results/metrics.json`).

Xấp xỉ sai số chuẩn: delta theo từng bài dᵢ = pass@1_DAPO − pass@1_GRPO có độ lệch chuẩn s ≈ 0,122 trên 200 bài, nên SE ≈ s/√200 ≈ 0,0086 (0,86 điểm). Khoảng ±1,96·SE ≈ ±1,7 điểm, khớp độ rộng CI bootstrap.

Ước lượng cỡ mẫu để phát hiện chênh lệch 3 điểm (α = 0,05, power 80 %): n ≈ ((1,96 + 0,84)·s/0,03)² ≈ 131 bài. Muốn CI có nửa độ rộng 3 điểm thì cần n ≈ (1,96·s/0,03)² ≈ 64 bài.

Giả định: các bài độc lập, s ổn định khi đổi tập bài (s trên dev chỉ là 0,083), và chỉ tính nhiễu chọn bài. Nếu tính thêm nhiễu seed train thì cần lặp nhiều seed, và cỡ mẫu thực tế sẽ lớn hơn.

## 5 · Nhiều thứ cùng đổi: kết luận được đến đâu?

DAPO khác GRPO cùng lúc ở tập train (lọc 1 ≤ c ≤ 7 so với ngẫu nhiên), loss token-level, Clip-Higher, mask completion bị cắt, phạt độ dài và Dynamic Sampling. Vì vậy tôi chỉ kết luận được rằng **gói cấu hình DAPO** tốt hơn GRPO 2,1 điểm trên held-out với seed 22, chứ không biết thành phần nào gây ra.

Phép đối chứng tiếp theo trên dev là ablation một thành phần mỗi lần, cùng seed và cùng tập train GRPO:
- Chạy các cấu hình trong `configs/ablation/`: `clip_higher`, `token_loss`, `overlong`, `online_sampling`, `offline_sampling` (tập DAPO đã lọc).
- So từng cấu hình với GRPO bằng paired bootstrap trên dev.
- Lặp ít nhất 3 seed để tách nhiễu train.

Trong run này, phạt độ dài gần như không kích hoạt (chỉ −0,014 ở bước 19) và độ dài trung bình chỉ 28 đến 65 token. Vì vậy tôi đoán thành phần này đóng góp ít, nhưng đây mới là giả thuyết cần ablation để kiểm.

## 6 · Train bằng verifier yếu: metric nào báo động?

Với verifier yếu, reward train tăng có thể là do model học cách để số đúng xuất hiện ở cuối, chứ không phải tính đúng. Ví dụ "có thể là 20 hoặc 45", hay bọc đáp số trong khối code. Các metric báo động:
- Khoảng cách giữa reward theo verifier yếu và accuracy theo C1 trên cùng completion, tức score inflation. Trong run chính của tôi, giá trị này là 0,0 ở cả hai họ held-out (`results/hacking.json`).
- `format_rate` theo C1 giảm.
- Độ dài và entropy tăng bất thường: model "rải số" hoặc liệt kê nhiều đáp án.
- FPR của verifier trên bộ negative case cao: 62,5 % với verifier yếu, 0 % với C1.

Reward train tăng chưa đủ để kết luận, vì reward đo đúng cái verifier chấm chứ không đo cái mình muốn (định luật Goodhart). Phải đánh giá trên tập tách riêng (dev, held-out) bằng verifier chặt, có protocol khóa trước. So sánh cụ thể giữa run verifier yếu và run C1 cùng seed nằm ở REPORT mục 6 (bonus S1).

## 7 · Khi nào chọn RLVR, SFT hay DPO?

- **RLVR**: dùng khi có bộ kiểm chứng tự động, rẻ và đáng tin cho đáp án. Ví dụ tính tồn kho như bài này (đáp án là số nguyên duy nhất), toán, code có unit test, truy vấn SQL kiểm bằng kết quả chạy, hay trích xuất JSON theo schema (S3). Tín hiệu thu được là reward 0/1 từ verifier, không cần nhãn lời giải. Điều kiện là model gốc đã đúng được một phần (1 ≤ c ≤ 7), nếu không thì nhóm toàn zero-std.
- **SFT**: dùng khi có, hoặc thu được, cặp (prompt, câu trả lời mẫu) chất lượng và cần dạy định dạng hay kiến thức mới mà model gốc chưa làm được. Ví dụ mẫu phiếu xuất kho theo chuẩn công ty, hay giọng văn chăm sóc khách hàng. Tín hiệu thu được là demonstration của chuyên gia.
- **DPO**: dùng khi không kiểm chứng tự động được, nhưng người hoặc model khác dễ so sánh hai câu trả lời. Ví dụ tóm tắt báo cáo, viết email phản hồi khách hàng, hay chọn câu giải thích dễ hiểu hơn. Tín hiệu thu được là cặp ưa thích (chosen, rejected).

## Khai báo AI

- **Công cụ**: Claude (Anthropic), dùng qua Claude Code trong dự án hỗ trợ lab.
- **Phần việc đã dùng**:
  - Đọc đề (README, GUIDE, RUBRIC, RULES) và đề xuất cách làm từng checkpoint.
  - Viết nháp code các hàm TODO trong `rlvr/` (data, verifiers, rewards, objectives, profiles, dynamic_sampling, metrics, hacking), negative case và `NEW_EXPLOIT`, code bonus S3, S4 và bản vá minh họa trong `submission/stretch/`.
  - Chạy các lệnh `run.py` trên CPU.
  - Hướng dẫn tôi chạy notebook trên Colab T4. Tôi tự chạy phần GPU và tự mang file zip về.
  - Viết nháp REPORT và REFLECTION từ số liệu trong `results/`.
- **Cách tôi kiểm lại**:
  - Chạy `python run.py check CP0` đến `CP5`, `python run.py test`, `check-run`, `trace` (reward và advantage tính lại khớp với số trainer ghi) và `submit-check`.
  - Đối chiếu từng con số trong báo cáo với tệp nguồn ghi kèm.
  - Kiểm `FROZEN.sha256` sau mỗi bước.
  - Tôi tự duyệt 5 threshold trước khi lock protocol, và đọc lại từng hàm để giải thích được.
