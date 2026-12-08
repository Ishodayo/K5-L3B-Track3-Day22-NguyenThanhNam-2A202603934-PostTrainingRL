"""Split tasks and calibrate offline group sampling."""

import json
import math

SPLITS = ("train_pool", "dev", "heldout")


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
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")
    tokens = _tokenize(expr)
    pos, tree = _parse_sum(tokens, 0)
    if pos != len(tokens):
        raise ValueError(f"Biểu thức sai cú pháp: {expr!r}")
    return _canonical(tree)


def _tokenize(expr: str) -> list:
    """Tách token: ("num", int), ("op", "+-*"), ("(" / ")")."""
    tokens, i, n = [], 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch in " \t\n\r":
            i += 1
            continue
        # Dấu âm liền trước literal: chỉ khi vị trí này cần một toán hạng.
        expects_operand = not tokens or tokens[-1][0] in ("op", "(")
        if ch in "0123456789" or (ch == "-" and expects_operand and i + 1 < n and expr[i + 1] in "0123456789"):
            j = i + 1
            while j < n and expr[j] in "0123456789":
                j += 1
            tokens.append(("num", int(expr[i:j])))
            i = j
        elif ch in "+-*":
            tokens.append(("op", ch))
            i += 1
        elif ch in "()":
            tokens.append((ch, ch))
            i += 1
        else:
            raise ValueError(f"Ký tự ngoài miền: {ch!r}")
    if not tokens:
        raise ValueError("Biểu thức rỗng")
    return tokens


def _parse_sum(tokens, pos):
    pos, left = _parse_product(tokens, pos)
    while pos < len(tokens) and tokens[pos] in (("op", "+"), ("op", "-")):
        op = tokens[pos][1]
        pos, right = _parse_product(tokens, pos + 1)
        left = (op, left, right)
    return pos, left


def _parse_product(tokens, pos):
    pos, left = _parse_atom(tokens, pos)
    while pos < len(tokens) and tokens[pos] == ("op", "*"):
        pos, right = _parse_atom(tokens, pos + 1)
        left = ("*", left, right)
    return pos, left


def _parse_atom(tokens, pos):
    if pos >= len(tokens):
        raise ValueError("Thiếu toán hạng")
    kind, value = tokens[pos]
    if kind == "num":
        return pos + 1, value
    if kind == "(":
        pos, node = _parse_sum(tokens, pos + 1)
        if pos >= len(tokens) or tokens[pos][0] != ")":
            raise ValueError("Thiếu ngoặc đóng")
        return pos + 1, node
    raise ValueError(f"Token không mong đợi: {value!r}")


def _canonical(node) -> str:
    if isinstance(node, int):
        return str(node)
    op, left, right = node
    left, right = _canonical(left), _canonical(right)
    if op in "+*" and right < left:
        left, right = right, left
    return f"({left}{op}{right})"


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
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    from rlvr.prompting import prompt_hash

    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    if not isinstance(heldout_families, (tuple, list, set, frozenset)) or not all(
            isinstance(f, str) and f for f in heldout_families):
        raise ValueError("heldout_families sai")
    heldout = set(heldout_families)
    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        for key in ("id", "family", "expr", "prompt", "split"):
            if key not in row:
                raise ValueError(f"Thiếu trường {key}")
        if not isinstance(row["id"], str) or not row["id"]:
            raise ValueError("id phải là str khác rỗng")
        if not isinstance(row["family"], str) or not row["family"]:
            raise ValueError("family phải là str khác rỗng")
        if not isinstance(row["expr"], str):
            raise ValueError("expr phải là str")
        if not isinstance(row["prompt"], list) or not all(isinstance(m, dict) for m in row["prompt"]):
            raise ValueError("prompt phải là danh sách message")
        if row["split"] not in SPLITS:
            raise ValueError(f"split sai: {row['split']!r}")
        if row["family"] in heldout:
            target = "heldout"
        elif row["split"] in ("train_pool", "dev"):
            target = row["split"]
        else:
            raise ValueError(f"Họ {row['family']} không thuộc held-out nhưng có split heldout")
        fingerprint = expr_fingerprint(row["expr"])
        canonical = json.dumps(row, ensure_ascii=False, sort_keys=True)
        priority = {"heldout": 0, "dev": 1, "train_pool": 2}[target]
        prepared.append((row["id"], priority, canonical, target, fingerprint, row))
    prepared.sort(key=lambda item: item[:3])
    out = {name: [] for name in SPLITS}
    seen_ids, seen_prompts, seen_fps = set(), set(), set()
    for task_id, _, _, target, fingerprint, row in prepared:
        digest = prompt_hash(row["prompt"])
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_fps.add(fingerprint)
        out[target].append(row)
    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1]")
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int >= 1")
    if p in (0, 1) or G == 1:
        return 1.0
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
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    for name, value in (("n", n), ("lo", lo), ("hi", hi)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} phải là int")
    if n < 0 or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần n >= 0 và 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")
    by_id = _validate_passrates(passrates)
    if n == 0:
        return []
    eligible = sorted((row for row in by_id.values() if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, cần {n}")
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    queues = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    cursors = {family: 0 for family in queues}
    chosen = []
    while len(chosen) < n:
        for family in sorted(queues):
            if cursors[family] < len(queues[family]):
                chosen.append(queues[family][cursors[family]])
                cursors[family] += 1
                if len(chosen) == n:
                    break
    return chosen


def _validate_passrates(passrates) -> dict:
    """Kiểm từng dòng calibration, trả dict id -> dòng."""
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        task_id, family, c = row.get("id"), row.get("family"), row.get("c")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError("id phải là str khác rỗng")
        if not isinstance(family, str) or not family:
            raise ValueError("family phải là str khác rỗng")
        if isinstance(c, bool) or not isinstance(c, int) or not 0 <= c <= 8:
            raise ValueError(f"c sai ở {task_id}")
        if "n" in row and (isinstance(row["n"], bool) or row["n"] != 8 or not isinstance(row["n"], int)):
            raise ValueError(f"n phải bằng 8 ở {task_id}")
        if task_id in by_id:
            raise ValueError(f"ID trùng: {task_id}")
        by_id[task_id] = row
    return by_id


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    by_id = _validate_passrates(passrates)
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError("G phải là int >= 1")
    if not isinstance(ids, list):
        raise ValueError("ids phải là list")
    if len(set(ids)) != len(ids):
        raise ValueError("ID lặp trong danh sách")
    if not ids:
        return 0.0
    total = 0.0
    for task_id in ids:
        if task_id not in by_id:
            raise ValueError(f"Thiếu ID: {task_id}")
        total += zero_std_prob(by_id[task_id]["c"] / 8, G)
    return total / len(ids)
