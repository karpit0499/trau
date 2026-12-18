"""The rules of the Generalize step: from the user's marks to rules for the whole table.

A rule is a dict of one of two types:
  {'type': 'pattern', 'columns': [names], 'candidate_regex': pattern, 'criterion': text}   values that the pattern matches
  {'type': 'group', 'key': name, 'columns': [names], 'criterion': text}                    rows with the same key should agree in the columns
The rule writer (the model) writes the rules. A rule is kept only in the columns where the checked rows confirm it: it catches at least
one of the user's marks there, it points at no cell of a checked row that the user left unmarked (in any of its columns), and a pattern
rule is no catch-all.

The rule writer's prompt (prompts.py) is kept word for word as it was measured, because every stored answer belongs to its exact text.
Two of its phrases need a reading: "a later step judges each match" refers to the check against the checked rows above, and the step
that "shows, for each key, the values found and how many rows have each" is not part of Trau 1.0. The `criterion` that the prompt asks
for is kept with each rule and shown in the saved output (output.py); no check uses it."""
import re
import signal
from contextlib import contextmanager

from . import constants as K
from . import prompts as P

TIME_LIMIT = K.TIME_LIMIT_SECONDS       # seconds one rule's pattern may run over the table (parameter TIME_LIMIT of Detection)


@contextmanager
def time_limit(seconds=None):
    """A pattern written by the model that runs too long raises TimeoutError. Works in the main thread only (elsewhere: no limit)."""
    def stop(*_):
        raise TimeoutError('the pattern took too long')
    try:
        old = signal.signal(signal.SIGALRM, stop)
    except ValueError:
        yield
        return
    signal.setitimer(signal.ITIMER_REAL, TIME_LIMIT if seconds is None else seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def compiles(pattern):
    try:
        re.compile(pattern)
        return True
    except (re.error, TypeError):
        return False


# ----------------------------------------------------------------------------------------------------------------- rule writer
def _rules_of(answer, header):
    rules = []
    for r in (answer or {}).get('rules', [])[:K.MAX_RULES]:
        cols = r.get('columns') or ['*']
        if not isinstance(cols, list):
            cols = [cols]
        criterion = str(r.get('criterion', ''))[:600]
        key = r.get('key')
        if r.get('type') == 'group' or (isinstance(key, str) and key and not r.get('candidate_regex')):
            if isinstance(key, str) and key in header:
                cols = [c for c in header if c != key] if '*' in cols else [c for c in cols if c in header and c != key]
                if cols:
                    rules.append({'type': 'group', 'key': key, 'columns': cols, 'criterion': criterion})
            continue
        cols = header[:] if '*' in cols else [c for c in cols if c in header]
        rx = r.get('candidate_regex') or ''
        if cols and isinstance(rx, str) and rx and compiles(rx):
            rules.append({'type': 'pattern', 'columns': cols, 'candidate_regex': rx, 'criterion': criterion})
    return rules


def _ask_rules(model, dataset, hypotheses, row_ids, said, seed, sampled):
    is_list = lambda a: isinstance(a.get('rules'), list) and all(isinstance(r, dict) for r in a['rules'])     # noqa: E731
    answer, info = model.ask(P.RULE_WRITER_SYSTEM, P.rule_writer_prompt(dataset.name, dataset.header, dataset.rows, hypotheses, row_ids, said), is_list,
                             seed=seed, sampled=sampled)
    return _rules_of(answer, dataset.header), answer is not None, info


def write_rules(model, dataset, hypotheses, row_ids, said):
    """The rule writer: up to 5 rules from the hypotheses, the checked rows and the marks in words. An answer that cannot be read is
    asked once more as a sampled answer. Returns (rules, info); info['error'] marks a server problem."""
    rules, readable, info = _ask_rules(model, dataset, hypotheses, row_ids, said, K.MODEL_SEED, False)
    if readable or info.get('error'):
        return rules, info
    rules, readable, info = _ask_rules(model, dataset, hypotheses, row_ids, said, K.RETRY_SEED, True)
    return rules, dict(info, second_try=True)


# ----------------------------------------------------------------------------------------------------------------- a rule against the checked rows
def catches_a_mark(rule, dataset, marks):
    """True when the rule catches at least one of the user's marks."""
    header, rows, groups = dataset.header, dataset.rows, dataset.groups
    if rule['type'] == 'pattern':
        try:
            rx = re.compile(rule['candidate_regex'])
            with time_limit():
                return any(m.column in rule['columns'] and rx.search(m.value) for m in marks)
        except (re.error, TimeoutError):
            return False
    key = header.index(rule['key'])
    for m in marks:
        if m.column not in rule['columns']:
            continue
        others = [r for r in groups.of(key).get(rows[m.row][key], []) if r != m.row]
        if len(others) >= K.GROUP_MIN_ROWS - 1:
            top, count = groups.most_common(others, m.col)[0]
            if top == m.correct and 2 * count > len(others):
                return True
    return False


def hits_unmarked_cell(rule, dataset, row_ids, marks):
    """True when the rule points at a cell of a checked row that the user did not mark (the checked rows speak against the rule)."""
    header, rows, groups = dataset.header, dataset.rows, dataset.groups
    marked = {m.cell for m in marks}
    cols = [header.index(c) for c in rule['columns'] if c in header]
    if rule['type'] == 'pattern':
        try:
            rx = re.compile(rule['candidate_regex'])
            with time_limit():
                return any((i, j) not in marked and rx.search(rows[i][j]) for i in row_ids for j in cols)
        except (re.error, TimeoutError):
            return True
    key = header.index(rule['key'])
    for i in row_ids:
        others = [r for r in groups.of(key).get(rows[i][key], []) if r != i]
        if len(others) < K.GROUP_MIN_ROWS - 1:
            continue
        for j in cols:
            if (i, j) in marked:
                continue
            top, count = groups.most_common(others, j)[0]
            if top != rows[i][j] and 2 * count > len(others):
                return True
    return False


def is_catch_all(rule, dataset):
    """True when a pattern rule matches more than half of a column."""
    if rule['type'] != 'pattern':
        return False
    header, rows = dataset.header, dataset.rows
    try:
        rx = re.compile(rule['candidate_regex'])
        with time_limit():
            for c in rule['columns']:
                j = header.index(c)
                if sum(1 for row in rows if rx.search(row[j])) > K.CATCH_ALL_SHARE * len(rows):
                    return True
    except (re.error, TimeoutError):
        return True
    return False


def confirmed_columns(rule, dataset, row_ids, marks):
    """The columns in which the user's marks confirm the rule: it catches a mark there, it points at no unmarked checked cell and it is
    no catch-all. [] when the marks do not confirm the rule."""
    if hits_unmarked_cell(rule, dataset, row_ids, marks) or is_catch_all(rule, dataset):
        return []
    return [c for c in rule['columns'] if catches_a_mark(dict(rule, columns=[c]), dataset, marks)]


def cells_of_rule(rule, columns, dataset):
    """Every cell the rule points at in the given columns."""
    header, rows, groups = dataset.header, dataset.rows, dataset.groups
    cols = [header.index(c) for c in columns]
    cells = set()
    if rule['type'] == 'pattern':
        rx = re.compile(rule['candidate_regex'])
        with time_limit():
            for j in cols:
                cells |= {(i, j) for i, row in enumerate(rows) if rx.search(row[j])}
        return cells
    key = header.index(rule['key'])
    for group in groups.of(key).values():
        if len(group) < K.GROUP_MIN_ROWS:
            continue
        for j in cols:
            top, count = groups.most_common(group, j)[0]
            if 2 * count > len(group):
                cells |= {(i, j) for i in group if rows[i][j] != top}
    return cells


def confirmed_rule_cells(rules, dataset, row_ids, marks):
    """{rule index: every cell the rule points at in the columns where the user's marks confirm it}, for the confirmed rules only.
    A rule whose pattern fails or runs too long is left out."""
    out = {}
    for k, r in enumerate(rules):
        try:
            cols = confirmed_columns(r, dataset, row_ids, marks)
            if not cols:
                continue
            got = cells_of_rule(r, cols, dataset)
        except (re.error, TimeoutError):
            continue
        out[k] = got
    return out
