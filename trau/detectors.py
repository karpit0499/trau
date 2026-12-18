"""The detectors of the Generalize step. None of them asks the model.

Tools that spread the user's marks: the missing-value tool and the added-text tool.
The typo detector reads the dirty table only. Reasons use the columns that the user named as the reason of a correction."""
import math
import re

from . import constants as K
from .dataset import is_null


# ----------------------------------------------------------------------------------------------------------------- tools that spread the marks
def spread_missing(dataset, row_ids, marks):
    """Missing-value tool: when the user marked a missing value, the empty cells of every column are flagged where empty cells are rare
    (at most half of the column) and no checked row has an empty cell that the user left unmarked."""
    if not any(m.kind == 'missing' for m in marks):
        return set()
    rows = dataset.rows
    marked = {m.cell for m in marks}
    cells = set()
    for j in range(dataset.n_columns):
        nulls = [i for i, row in enumerate(rows) if is_null(row[j])]
        if not nulls or len(nulls) > K.CATCH_ALL_SHARE * len(rows):
            continue
        if any(is_null(rows[i][j]) and (i, j) not in marked for i in row_ids):
            continue
        cells |= {(i, j) for i in nulls}
    return cells


def spread_added_text(dataset, row_ids, marks):
    """Added-text tool: when a correction shows text added before or after a value, every value of the column with the same added text
    is flagged, unless a checked row has it unmarked or more than half of the column has it."""
    rows = dataset.rows
    marked = {m.cell for m in marks}
    added = set()
    for m in marks:
        if m.kind != 'extra' or not m.correct or m.correct not in m.value:
            continue
        k = m.value.find(m.correct)
        before, after = m.value[:k], m.value[k + len(m.correct):]
        if before.strip():
            added.add((m.col, 'pre', before))
        if after.strip():
            added.add((m.col, 'suf', after))
    cells = set()
    for j, side, text in sorted(added):
        has = (lambda v: v.startswith(text)) if side == 'pre' else (lambda v: v.endswith(text))
        if any(has(rows[i][j]) and (i, j) not in marked for i in row_ids):
            continue
        hit = [i for i, row in enumerate(rows) if has(row[j])]
        if len(hit) > K.CATCH_ALL_SHARE * len(rows):
            continue
        cells |= {(i, j) for i in hit}
    return cells


# ----------------------------------------------------------------------------------------------------------------- typo detector
def banded_distance(a, b, limit):
    """Edit distance, or limit + 1 when it is larger."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    if a == b:
        return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [limit + 1] * len(b)
        lo, hi = max(1, i - limit), min(len(b), i + limit)
        for j in range(lo, hi + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != b[j - 1]))
        if min(cur[max(0, lo - 1):hi + 1]) > limit:
            return limit + 1
        prev = cur
    return prev[len(b)] if prev[len(b)] <= limit else limit + 1


def is_number(v):
    try:
        x = float(v.replace(',', '')) if v.strip() else None
        return x is not None and math.isfinite(x)
    except ValueError:
        return False


_token_shape = lambda x: re.sub(r'(.)\1+', r'\1', re.sub(r'[0-9]', '9', re.sub(r'[a-z]', 'a', x)))        # noqa: E731


def differ_in_digit_tokens(v, u):
    """True when every token that differs between the two values holds a digit and has the same shape in both (codes, not typos)."""
    a, b = re.findall(r'[a-z0-9]+', v.lower()), re.findall(r'[a-z0-9]+', u.lower())
    if len(a) != len(b):
        return False
    diff = [(x, y) for x, y in zip(a, b) if x != y]
    return bool(diff) and all(any(ch.isdigit() for ch in x + y) and _token_shape(x) == _token_shape(y) for x, y in diff)


def typo_limit(value):
    """Letters that may differ: 1 for a value of up to 5 characters, else 2."""
    return 1 if len(value) <= 5 else K.TYPO_MAX_DISTANCE


def find_typos(rows):
    """Typo detector: a value that is one or two characters away from a frequent value of its column (at least 5 rows and 10 times as
    frequent). Two numbers, and codes that differ in a digit token, are not typos. Reads the dirty table only."""
    out = set()
    if not rows:
        return out
    for j in range(len(rows[0])):
        count = {}
        for r in rows:
            k = r[j].strip().lower()
            count[k] = count.get(k, 0) + 1
        frequent = [(u, c) for u, c in count.items() if c >= K.TYPO_MIN_COUNT]
        typos = set()
        for v, c in count.items():
            if len(v) < 3:
                continue
            for u, cu in frequent:
                if u == v or cu < max(K.TYPO_MIN_COUNT, K.TYPO_MIN_RATIO * c) or (is_number(u) and is_number(v)) or differ_in_digit_tokens(v, u):
                    continue
                if banded_distance(v, u, typo_limit(u)) <= typo_limit(u):
                    typos.add(v)
                    break
        out |= {(i, j) for i, r in enumerate(rows) if r[j].strip().lower() in typos}
    return out


# ----------------------------------------------------------------------------------------------------------------- reasons
def apply_reasons(index, reasons_by_column):
    """Reasons: the user said that the values of column j follow from column a. A cell of j is flagged when a named column speaks
    against it (at least 3 other rows share the row's value in a; their most frequent value in j has at least 3 rows and half of them, and
    differs from the cell's value) and no named column speaks for it. reasons_by_column: {j: set of columns a}."""
    out, D = set(), index.rows
    for j, named in reasons_by_column.items():
        for i in range(index.n_rows):
            v, speaks_for, against = D[i][j], 0, 0
            for a in named:
                va = D[i][a]
                if va == '':
                    continue
                size = index.group_size(a, va) - 1
                if size < 3:
                    continue
                best, best_count, _ = index.top_two(a, va, j)
                if best == v:
                    speaks_for += (best_count - 1 >= 3 and (best_count - 1) / size >= .5)
                elif best_count >= 3 and best_count / size >= .5:
                    against += 1
            if against and not speaks_for:
                out.add((i, j))
    return out
