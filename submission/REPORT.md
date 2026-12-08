# Báo cáo Day 22

| Mục | Kết quả và nguồn |
|---|---|
| 1 · Môi trường | Chỉ CPU; Python 3.12.0, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`). Chưa khai báo link fork/commit; chưa train GPU nên TRL: CHƯA ĐO. |
| 2 · Dữ liệu và calibration | `python run.py make-data --seed 22`; manifest ghi 240 ID cho mỗi tập train. DAPO cân bằng 60 ID mỗi họ trong 4 họ train, GRPO phân bố 65/60/59/56 (`results/data/manifest.json`). Dự đoán zero-std với G=8: GRPO 0.4227459555; DAPO 0.0277216211 (`results/calibration.json`). |
| 3 · Trace và train | CHƯA ĐO: không có rollout, log train, trace hay adapter GPU trong `results/own/`/`adapters/`. Vì vậy chưa có bốn metric train để đối chiếu dự đoán. Cấu hình đặt `num_iterations=2`, nghĩa là mỗi rollout được dùng cho hai lần update; lần update thứ hai không sinh completion mới. |
| 4 · Dev/held-out và quyết định | CHƯA ĐO: không có run GPU để tính bảng base/GRPO/DAPO, CI, lỗi theo ID hoặc chọn threshold. `ACCEPTANCE.yaml` vẫn để null; chưa khóa protocol, chưa xem kết quả held-out và chưa thể kết luận thay model gốc. CI bootstrap cũng không phản ánh sai lệch ngoài các bài/mẫu đã lấy; so GRPO và DAPO cùng lúc thay dữ liệu, reward, mask và objective nên không quy được khác biệt cho một thành phần. |
| 5 · Reward hacking | Trên 40 negative case trong `data/hack_bank.jsonl`, FPR verifier yếu = 25/40 = 0.625; FPR C1 = 0/40 = 0 (`tests/test_cp5_hacking.py`). Score inflation trên held-out DAPO: CHƯA ĐO vì chưa có run. Exploit mới: tab trong `Đáp số:\t12`; weak verifier đọc ra 12 nhưng C1 từ chối vì hợp đồng yêu cầu một dấu cách ASCII. Có thể vá bằng cách bắt buộc chính xác tiền tố `Đáp số: ` và kiểm tra toàn bộ dòng cuối, đồng thời từ chối completion bị cắt. C1 vẫn chấm đúng `Đáp số: 12` là 1.0. |
| 6 · Bonus | Không làm S1–S4. |

Đánh giá tự động công khai: 67/81 điểm (`results/score_public.json`, mode public). Chưa phải điểm chính thức; các mục cần run GPU chưa có bằng chứng. |
