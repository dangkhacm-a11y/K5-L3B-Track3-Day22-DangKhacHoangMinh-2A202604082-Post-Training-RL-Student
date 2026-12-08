"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if any(isinstance(x, bool) or not isinstance(x, int) for x in (n, c, k)) or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("invalid n, c, or k")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if (not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict)
            or not a or set(a) != set(b) or set(a) != set(families)
            or any(not isinstance(key, str) for key in a)
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                   for v in list(a.values()) + list(b.values()))
            or any(not isinstance(v, str) or not v for v in families.values())
            or isinstance(iters, bool) or not isinstance(iters, int) or iters <= 0
            or isinstance(seed, bool) or not isinstance(seed, int)):
        raise ValueError("invalid paired bootstrap inputs")
    grouped = {}
    deltas = {key: a[key] - b[key] for key in a}
    for key in sorted(a):
        grouped.setdefault(families[key], []).append(key)
    rng = random.Random(seed)
    samples = []
    for _ in range(iters):
        drawn = []
        for family in sorted(grouped):
            ids = grouped[family]
            drawn.extend(deltas[ids[rng.randrange(len(ids))]] for _ in ids)
        samples.append(sum(drawn) / len(drawn))
    samples.sort()
    lo = samples[math.ceil(0.025 * iters) - 1]
    hi = samples[math.ceil(0.975 * iters) - 1]
    return sum(deltas.values()) / len(deltas), lo, hi


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not rows:
        return {}
    if (not isinstance(k_list, (list, tuple)) or not k_list
            or any(isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in k_list)
            or len(set(k_list)) != len(k_list)):
        raise ValueError("invalid k_list")
    groups = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("invalid row")
        for key in ("checkpoint", "family", "id"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError("invalid row identity")
        if (isinstance(row.get("sample_idx"), bool) or not isinstance(row.get("sample_idx"), int)
                or row["sample_idx"] < 0 or type(row.get("greedy")) is not bool
                or type(row.get("formatted")) is not bool or type(row.get("truncated")) is not bool
                or type(row.get("correct")) is not int or row["correct"] not in (0, 1)
                or isinstance(row.get("length"), bool) or not isinstance(row.get("length"), int)
                or row["length"] < 0):
            raise ValueError("invalid row metrics")
        group_key = (row["checkpoint"], row["id"])
        entry = groups.setdefault(group_key, {"family": row["family"], "rows": [], "indices": set(), "greedy": 0})
        if entry["family"] != row["family"] or row["sample_idx"] in entry["indices"]:
            raise ValueError("inconsistent family or duplicate sample index")
        entry["indices"].add(row["sample_idx"])
        entry["rows"].append(row)
        entry["greedy"] += row["greedy"]
    normal_counts = []
    for entry in groups.values():
        n = sum(not row["greedy"] for row in entry["rows"])
        if n < 1 or entry["greedy"] != 1 or any(k > n for k in k_list):
            raise ValueError("each checkpoint/id needs sampled rows and exactly one greedy row")
        normal_counts.append(n)
    checkpoints = sorted({key[0] for key in groups})

    def calculate(entries):
        by_id = {}
        all_rows = []
        greedy_rows = []
        for key, entry in entries:
            sampled = [row for row in entry["rows"] if not row["greedy"]]
            by_id[key[1]] = sampled
            all_rows.extend(entry["rows"])
            greedy_rows.extend(row for row in entry["rows"] if row["greedy"])
        result = {f"pass_at_{k}": sum(pass_at_k(len(samples), sum(r["correct"] for r in samples), k)
                                      for samples in by_id.values()) / len(by_id) for k in k_list}
        result.update(greedy_accuracy=sum(r["correct"] for r in greedy_rows) / len(greedy_rows),
                      format_rate=sum(r["formatted"] for r in all_rows) / len(all_rows),
                      truncation_rate=sum(r["truncated"] for r in all_rows) / len(all_rows),
                      mean_length=sum(r["length"] for r in all_rows) / len(all_rows))
        return result

    output = {}
    for checkpoint in checkpoints:
        subset = [(key, entry) for key, entry in groups.items() if key[0] == checkpoint]
        summary = calculate(subset)
        families = sorted({entry["family"] for _, entry in subset})
        summary["by_family"] = {}
        for family in families:
            family_subset = [(key, entry) for key, entry in subset if entry["family"] == family]
            summary["by_family"][family] = calculate(family_subset)
        output[checkpoint] = summary
    return output
