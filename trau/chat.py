"""The Chat step: the chatbot reads the user's message and writes down the marks.

A mark is a cell the user calls wrong, with the value the user says it should have. The chatbot (the model) reads the message once
(mark reader) and is asked again in four fixed cases (follow-up questions). When the user says that a value follows from another
column, the chatbot writes that column down as the reason."""
import re
from collections import Counter
from dataclasses import dataclass

from . import constants as K
from . import prompts as P
from .dataset import is_null


@dataclass
class Mark:
    """A cell the user calls wrong."""
    row: int
    col: int
    column: str            # the column's name
    value: str             # the value in the table
    correct: str           # the value the user gave
    kind: str = None       # what the two values show (see mark_kind); 'conflict', 'typo' or 'other' are set by marks_of
    key: str = None        # for kind 'conflict': the column whose rows should agree

    @property
    def cell(self):
        return (self.row, self.col)


# ----------------------------------------------------------------------------------------------------------------- the kind of a mark
def edit_distance(a, b):
    """Edit distance; 9 when the lengths differ by more than 3."""
    if abs(len(a) - len(b)) > 3:
        return 9
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def as_number(s):
    t = s.strip().rstrip('%').replace(',', '')
    try:
        return float(t)
    except ValueError:
        return None


def mark_kind(value, correct):
    """The kind of a mark from its two values alone, or None when the other rows decide (conflict, typo, other)."""
    vs, cs = value.strip().lower(), correct.strip().lower()
    if vs in K.NULLS and cs not in K.NULLS:
        return 'missing'
    if vs in K.NULLS and vs != '' and cs == '':
        return 'null_text'
    if len(value) == len(correct) and all((x == y) or x in 'xX' for x, y in zip(value, correct)):
        return 'x'
    if correct and correct in value:
        return 'extra'
    if value and value in correct:
        return 'cut'
    norm = lambda v: re.sub(r'[\W_]+', '', v.lower())                         # noqa: E731
    if norm(value) == norm(correct):
        return 'format'
    if as_number(value) is not None and as_number(value) == as_number(correct):
        return 'number'
    return None


def added_text(value, correct):
    """The text around the correct value inside the table's value, in words."""
    k = value.find(correct)
    before, after = value[:k], value[k + len(correct):]
    return ' and '.join(x for x in (("'%s' before the value" % before) if before else '', ("'%s' after it" % after) if after else '') if x)


def marks_of(dataset, row_ids, corrections):
    """The marks of a chat as Mark objects, each with its kind, and the marks in words ("what the user said" for the later steps).

    corrections: {(row, col): correct value}. A cell whose correct value equals its value in the table is not a mark."""
    header, rows, groups = dataset.header, dataset.rows, dataset.groups
    marks = []
    for i in row_ids:
        for j, value in enumerate(rows[i]):
            correct = corrections.get((i, j), value)
            if value != correct:
                marks.append(Mark(i, j, header[j], value, correct, mark_kind(value, correct)))
    # one key column that explains the most marks still without a kind: the other rows with the same key mostly hold the correct value
    best_key, best = None, []
    open_marks = [m for m in marks if m.kind is None]
    for k in range(len(header)):
        hits = []
        for m in open_marks:
            if m.col == k:
                continue
            others = [r for r in groups.of(k).get(rows[m.row][k], []) if r != m.row]
            if len(others) >= K.GROUP_MIN_ROWS - 1:
                top, count = groups.most_common(others, m.col)[0]
                if top == m.correct and 2 * count > len(others):
                    hits.append(m)
        if len(hits) > len(best):
            best_key, best = k, hits
    for m in best:
        m.kind, m.key = 'conflict', header[best_key]
    for m in marks:
        if m.kind is None:
            m.kind = 'typo' if edit_distance(m.value, m.correct) <= 2 else 'other'
    return marks, marks_in_words(marks, len(row_ids))


def marks_in_words(marks, n_rows):
    if not marks:
        return P.NO_MARKS_TEXT % n_rows
    by_kind = {}
    for m in marks:
        by_kind.setdefault(m.kind, []).append(m)
    lines = [P.MARKS_FIRST % (n_rows, len(marks))]
    for kind in sorted(by_kind, key=lambda k: (-len(by_kind[k]), k)):
        ms = by_kind[kind]
        if kind == 'extra':
            example = ', '.join(x for x, _ in Counter(added_text(m.value, m.correct) for m in ms).most_common(3))
        else:
            example = ms[0].value
        text = P.KIND_TEXT[kind] % {'ex': example, 'key': ms[0].key or ''}
        first = ms[0]
        lines.append(P.MARKS_KIND % (len(ms), text, ', '.join(sorted({m.column for m in ms})), first.column, first.value, first.correct))
    lines.append(P.MARKS_LAST)
    return ' '.join(lines)


# ----------------------------------------------------------------------------------------------------------------- the mark reader
def _cells_of(answer_marks, header, row_ids):
    """{(row, col): correct value} from the chatbot's list; an entry that names no checked row or no column of the table is left out."""
    by_lower = {h.strip().lower(): j for j, h in enumerate(header)}
    row_ids, out = set(row_ids), {}
    for m in answer_marks if isinstance(answer_marks, list) else []:
        if not isinstance(m, dict):
            continue
        try:
            i = int(m.get('row_id'))
        except (TypeError, ValueError):
            continue
        name = str(m.get('column', '')).strip()
        j = header.index(name) if name in header else by_lower.get(name.lower())
        if i not in row_ids or j is None:
            continue
        v = m.get('correct')
        out[(i, j)] = '' if v is None else str(v)
    return out


def read_reasons(answer_marks, cells, header):
    """{(row, col): [columns]}: for a mark, the columns the user gave as the reason ("because")."""
    by_lower = {h.strip().lower(): k for k, h in enumerate(header)}
    reasons = {}
    for m in answer_marks if isinstance(answer_marks, list) else []:
        try:
            i = int(m.get('row_id'))
            name = str(m.get('column', '')).strip()
            j = header.index(name) if name in header else by_lower.get(name.lower())
        except (TypeError, ValueError, AttributeError):
            continue
        b = m.get('because') if isinstance(m, dict) else None
        b = [b] if isinstance(b, str) else (b if isinstance(b, list) else [])
        cols = sorted({by_lower[str(x).strip().lower()] for x in b if str(x).strip().lower() in by_lower} - {j})
        if (i, j) in cells and cols:
            reasons[(i, j)] = cols
    return reasons


class ModelError(RuntimeError):
    """The model server did not answer."""


def read_marks(model, dataset, row_ids, user_message, expect_marks=True, max_tokens_after_cut=K.MAX_TOKENS_AFTER_CUT):
    """The chatbot reads the user's message. Returns (corrections, reasons, notes).

    corrections {(row, col): correct value}, reasons {(row, col): [columns]}, notes: which follow-up questions were asked.
    expect_marks False: the message is known to name no wrong value; the chatbot is not asked."""
    header, rows, table = dataset.header, dataset.rows, dataset.name
    notes, corrections, reasons = {}, {}, {}
    if not expect_marks:
        return corrections, reasons, notes
    has_list = lambda a: isinstance(a.get('marks'), list)                                   # noqa: E731
    prompt = P.mark_reader_prompt(table, header, rows, row_ids, user_message)

    def ask(check, max_tokens=None, json_format=False):
        answer, info = model.ask(P.MARK_READER_SYSTEM, prompt, check, seed=K.MODEL_SEED, max_tokens=max_tokens, json_format=json_format)
        if answer is None and 'error' in info:
            raise ModelError('server error in the chatbot: %s' % info.get('error'))
        return answer, info

    answer, info = ask(has_list)
    if answer is None and info.get('completion_tokens', 0) >= model.max_tokens - 10:           # follow-up, case "answer cut off": the same question, longer answer
        notes['answer_cut_off'] = True
        answer, info = ask(has_list, max_tokens=max_tokens_after_cut)
    ended_early = isinstance(answer, dict) and bool(set(answer) - {'marks'})                # marks may sit outside the list
    if answer is None or ended_early:                                                       # follow-up, cases "list ended early" and "answer not readable":
        notes['list_ended_early' if ended_early else 'answer_not_readable'] = True          # the same question, with the answer's form fixed by the server
        only_list = lambda a: isinstance(a.get('marks'), list) and not (set(a) - {'marks'})   # noqa: E731
        second, _ = ask(only_list, max_tokens=max_tokens_after_cut if notes.get('answer_cut_off') else None, json_format=K.MARKS_SCHEMA)
        notes['second_answer_used'] = second is not None
        if second is not None:
            answer = second
    answer_marks = (answer or {}).get('marks', [])
    corrections = _cells_of(answer_marks, header, row_ids)
    repeated = sorted(c for c, v in corrections.items() if v == rows[c[0]][c[1]])
    if repeated:                                                                             # follow-up, case "value repeated": asked for these cells only
        notes['value_repeated'] = len(repeated)
        again_rows = sorted({i for i, _ in repeated})
        third, info3 = model.ask(P.MARK_READER_SYSTEM, P.value_repeated_prompt(table, header, rows, again_rows, user_message, repeated), has_list)
        if third is None and 'error' in info3:
            raise ModelError('server error in the chatbot: %s' % info3.get('error'))
        got = _cells_of((third or {}).get('marks', []), header, again_rows)
        fixed = {c: v for c, v in got.items() if c in set(repeated) and v != rows[c[0]][c[1]]}
        corrections.update(fixed)                                                            # a cell that still has its present value is no mark
        notes['value_repeated_fixed'] = len(fixed)
    reasons = read_reasons(answer_marks, corrections, header)
    notes['readable'] = answer is not None
    return corrections, reasons, notes
