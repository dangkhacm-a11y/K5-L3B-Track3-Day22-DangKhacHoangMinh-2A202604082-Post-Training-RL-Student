"""Split tasks and calibrate offline group sampling."""

import hashlib
import json
import math
import re

from rlvr.prompting import prompt_hash


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be str")
    tokens = re.findall(r"\d+|[()+*-]|[^\s]", expr)
    if "".join(tokens).replace(" ", "") == "":
        raise ValueError("empty expression")
    # Ensure every non-whitespace input character was consumed by the lexer.
    if re.sub(r"\s+", "", expr) != "".join(tokens):
        raise ValueError("invalid expression")
    pos = 0

    def atom():
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("unexpected end of expression")
        token = tokens[pos]
        if token == "-":
            pos += 1
            if pos >= len(tokens) or not tokens[pos].isascii() or not tokens[pos].isdigit():
                raise ValueError("unary minus must precede an integer literal")
            value = str(-int(tokens[pos]))
            pos += 1
            return value
        if token.isascii() and token.isdigit():
            pos += 1
            return str(int(token))
        if token == "(":
            pos += 1
            value = expression()
            if pos >= len(tokens) or tokens[pos] != ")":
                raise ValueError("unclosed parenthesis")
            pos += 1
            return value
        raise ValueError("expected integer or parenthesized expression")

    def product():
        nonlocal pos
        value = atom()
        while pos < len(tokens) and tokens[pos] == "*":
            pos += 1
            right = atom()
            value = "(" + "*".join(sorted((value, right))) + ")"
        return value

    def expression():
        nonlocal pos
        value = product()
        while pos < len(tokens) and tokens[pos] in ("+", "-"):
            op = tokens[pos]
            pos += 1
            right = product()
            if op == "+":
                value = "(" + "+".join(sorted((value, right))) + ")"
            else:
                value = f"({value}-{right})"
        return value

    result = expression()
    if pos != len(tokens):
        raise ValueError("unexpected token")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list) or not isinstance(heldout_families, tuple):
        raise ValueError("invalid split inputs")
    if any(not isinstance(f, str) or not f for f in heldout_families):
        raise ValueError("invalid held-out family")
    valid = []
    priorities = {"heldout": 0, "dev": 1, "train_pool": 2}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dict")
        if any(not isinstance(row.get(key), str) or not row[key]
               for key in ("id", "family", "expr")):
            raise ValueError("id, family, and expr must be nonempty strings")
        if not isinstance(row.get("prompt"), list) or any(not isinstance(m, dict) for m in row["prompt"]):
            raise ValueError("prompt must be a list of messages")
        if row.get("split") not in priorities:
            raise ValueError("invalid split")
        try:
            fp = expr_fingerprint(row["expr"])
            ph = prompt_hash(row["prompt"])
            canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as exc:
            raise ValueError("invalid row content") from exc
        split_priority = 0 if row["family"] in heldout_families else priorities[row["split"]]
        valid.append((row["id"], split_priority, canonical, row, ph, fp))
    valid.sort(key=lambda item: (item[0], item[1], item[2]))
    result = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for task_id, _, _, row, ph, fp in valid:
        if task_id in seen_ids or ph in seen_prompts or fp in seen_exprs:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(ph)
        seen_exprs.add(fp)
        split = "heldout" if row["family"] in heldout_families else row["split"]
        result[split].append(row)
    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if (isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p)
            or not 0 <= p <= 1 or isinstance(G, bool) or not isinstance(G, int) or G < 1):
        raise ValueError("p must be in [0,1] and G must be a positive integer")
    return float(p ** G + (1 - p) ** G)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    ints = (n, lo, hi)
    if (any(isinstance(v, bool) or not isinstance(v, int) for v in ints)
            or n < 0 or not 0 <= lo <= hi <= 8 or not isinstance(per_family, bool)
            or not isinstance(passrates, list)):
        raise ValueError("invalid selection parameters")
    seen = set()
    eligible = []
    for row in passrates:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError("invalid passrate row")
        if row["id"] in seen:
            raise ValueError("duplicate id")
        seen.add(row["id"])
        if not isinstance(row.get("family"), str) or not row["family"]:
            raise ValueError("invalid family")
        c = row.get("c")
        if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 8:
            raise ValueError("c must be an integer from 0 to 8")
        if "n" in row and (isinstance(row["n"], bool) or row["n"] != 8):
            raise ValueError("n must equal 8")
        if lo <= c <= hi:
            eligible.append((row["family"], row["id"], c))
    if n == 0:
        return []
    if len(eligible) < n:
        raise ValueError("not enough eligible rows")
    eligible.sort(key=lambda item: (abs(item[2] - 4), item[1]))
    if not per_family:
        return [item[1] for item in eligible[:n]]
    families = {}
    for family, task_id, c in eligible:
        families.setdefault(family, []).append((task_id, c))
    for entries in families.values():
        entries.sort(key=lambda item: (abs(item[1] - 4), item[0]))
    chosen = []
    offset = 0
    while len(chosen) < n:
        for family in sorted(families):
            if offset < len(families[family]):
                chosen.append(families[family][offset][0])
                if len(chosen) == n:
                    break
        offset += 1
    return chosen


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not isinstance(passrates, list) or not isinstance(ids, list):
        raise ValueError("passrates and ids must be lists")
    by_id = {}
    for row in passrates:
        if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                or not row["id"] or not isinstance(row.get("family"), str)
                or not row["family"]):
            raise ValueError("invalid passrate row")
        if row["id"] in by_id:
            raise ValueError("duplicate passrate id")
        c = row.get("c")
        if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 8:
            raise ValueError("c must be an integer from 0 to 8")
        if "n" in row and (isinstance(row["n"], bool) or row["n"] != 8):
            raise ValueError("n must equal 8")
        by_id[row["id"]] = c
    if len(ids) != len(set(ids)) or any(not isinstance(task_id, str) for task_id in ids):
        raise ValueError("ids must be unique strings")
    if any(task_id not in by_id for task_id in ids):
        raise ValueError("requested id missing")
    if not ids:
        return 0.0
    return sum(zero_std_prob(by_id[task_id] / 8, G) for task_id in ids) / len(ids)
