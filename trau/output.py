"""The result of a run for the user: every flagged cell with its sources and the evidence for it, a record of the run, and views for a
notebook.

    flags_table(d)          one row per flagged cell: row_id, line, row_key, column, value, sources, evidence, your_correction
    run_record(d)           what the run used and produced (table and its fingerprint, tuples, seed, model, message, marks, hypotheses,
                            rules, flags per source, time per step)
    save(d, folder)         writes flags.csv and run.json into the folder
    summary(d)              flagged cells per source
    show(d)                 the dirty table with the flagged cells highlighted
    why(d, row, column)     the sources of one cell and the evidence for each

The evidence is read from the run and the dirty table only, never from a clean table."""
import datetime
import hashlib
import json
import os

from . import __version__
from . import constants as K
from . import detectors as D
from .detection import PARTS


def _short(text, n=90):
    text = ' '.join(str(text).split())
    return text if len(text) <= n else text[:n - 1] + '…'


def key_column(dataset):
    """The first column whose values are all filled and all different (a row identifier), or None."""
    for j, name in enumerate(dataset.header):
        col = [r[j] for r in dataset.rows]
        if all(v.strip() for v in col) and len(set(col)) == len(col):
            return j
    return None


# ----------------------------------------------------------------------------------------------------------------- evidence per source
def _typo_partner(rows, j, value, cache):
    """The frequent value of column j that `value` is a typo of (as find_typos decides), with its count."""
    if j not in cache:
        count = {}
        for r in rows:
            k = r[j].strip().lower()
            count[k] = count.get(k, 0) + 1
        cache[j] = (count, [(u, c) for u, c in count.items() if c >= K.TYPO_MIN_COUNT])
    count, frequent = cache[j]
    v = value.strip().lower()
    c = count.get(v, 0)
    for u, cu in sorted(frequent, key=lambda x: -x[1]):
        if u == v or cu < max(K.TYPO_MIN_COUNT, K.TYPO_MIN_RATIO * c) or (D.is_number(u) and D.is_number(v)) or D.differ_in_digit_tokens(v, u):
            continue
        if D.banded_distance(v, u, D.typo_limit(u)) <= D.typo_limit(u):
            return u, cu
    return None, 0


def _reason_text(index, header, i, j, named):
    """The named column that speaks against the cell, as apply_reasons decides."""
    v = index.rows[i][j]
    for a in sorted(named):
        va = index.rows[i][a]
        if va == '' or index.group_size(a, va) - 1 < 3:
            continue
        best, best_count, _ = index.top_two(a, va, j)
        size = index.group_size(a, va) - 1
        if best != v and best_count >= 3 and best_count / size >= .5:
            return 'you said %s follows from %s; %d of the %d other tuples with %s = "%s" hold "%s"' % (
                header[j], header[a], best_count, size, header[a], _short(va, 40), _short(best, 40))
    return 'you said %s follows from %s' % (header[j], ', '.join(header[a] for a in sorted(named)))


def _added_texts(marks):
    """{(column, side, text): the mark that shows it}, as the added-text tool reads the corrections."""
    out = {}
    for m in marks:
        if m.kind != 'extra' or not m.correct or m.correct not in m.value:
            continue
        k = m.value.find(m.correct)
        before, after = m.value[:k], m.value[k + len(m.correct):]
        if before.strip():
            out.setdefault((m.col, 'pre', before), m)
        if after.strip():
            out.setdefault((m.col, 'suf', after), m)
    return out


def evidence(d, cell, cache=None):
    """{source: the evidence in words} for one flagged cell."""
    cache = {} if cache is None else cache
    ds, header, rows = d.dataset, d.dataset.header, d.dataset.rows
    i, j = cell
    value = rows[i][j]
    marks = {m.cell: m for m in d.marks}
    out = {}
    for s in d.sources.get(cell, []):
        if s == 'your correction':
            m, why = marks.get(cell), d.reasons.get(cell)
            out[s] = 'you corrected it to "%s"%s' % (_short(m.correct, 40) if m else '?',
                                                     '; you said it follows from %s' % ', '.join(header[a] for a in why) if why else '')
        elif s == 'rule':
            texts = []
            for k, cells in sorted(d.rule_cells.items()):
                if cell in cells:
                    r = d.rules[k]
                    how = ('pattern %s in %s' % (_short(r['candidate_regex'], 40), ', '.join(r['columns'])) if r['type'] == 'pattern'
                           else 'tuples with the same %s should agree in %s' % (r['key'], ', '.join(r['columns'])))
                    texts.append('rule %d (%s): %s' % (k + 1, how, _short(r.get('criterion', ''), 80)))
            out[s] = '; '.join(texts) or 'a rule the checked tuples confirm'
        elif s == 'missing-value tool':
            m = next((m for m in d.marks if m.kind == 'missing'), None)
            out[s] = '%s counts as a missing value; you named a missing value%s' % ('an empty cell' if not value.strip() else '"%s"' % _short(value, 20),
                                                                                    ' in row %d (%s)' % (m.row, m.column) if m else '')
        elif s == 'added-text tool':
            if 'added' not in cache:
                cache['added'] = _added_texts(d.marks)
            hit = next(((col, side, text, m) for (col, side, text), m in sorted(cache['added'].items(), key=lambda kv: kv[0])
                        if col == j and (value.startswith(text) if side == 'pre' else value.endswith(text))), None)
            out[s] = ('it has "%s" %s the value, the text you took away in row %d (%s)' % (hit[2], 'before' if hit[1] == 'pre' else 'after', hit[3].row, hit[3].column)
                      if hit else 'the same added text as a value you corrected')
        elif s == 'typo detector':
            u, cu = _typo_partner(rows, j, value, cache.setdefault('typos', {}))
            out[s] = 'one or two characters away from "%s", which %d tuples hold' % (_short(u, 40), cu) if u else 'close to a frequent value of the column'
        elif s == 'reason':
            out[s] = _reason_text(d.index, header, i, j, d.reasons_by_column.get(j, set()))
    return out


# ----------------------------------------------------------------------------------------------------------------- tables and files
def flags_table(d):
    """One row per flagged cell, sorted by row and column."""
    import pandas as pd
    ds, header, rows = d.dataset, d.dataset.header, d.dataset.rows
    kc = key_column(ds)
    marks = {m.cell: m for m in d.marks}
    cache, out = {}, []
    for c in sorted(d.flagged_cells):
        i, j = c
        ev = evidence(d, c, cache)
        out.append({'row_id': i, 'line': i + 2, 'row_key': rows[i][kc] if kc is not None else '', 'column': header[j], 'value': rows[i][j],
                    'sources': '; '.join(d.sources[c]), 'evidence': ' | '.join('%s: %s' % (s, ev[s]) for s in d.sources[c]),
                    'your_correction': marks[c].correct if c in marks else ''})
    return pd.DataFrame(out, columns=['row_id', 'line', 'row_key', 'column', 'value', 'sources', 'evidence', 'your_correction'])


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def run_record(d, user=None):
    """What the run used and produced, as one JSON-ready dict."""
    ds, header = d.dataset, d.dataset.header
    kc = key_column(ds)
    only = {p: 0 for p in PARTS}
    for c, s in d.sources.items():
        if len(s) == 1:
            only[s[0]] += 1
    return {'trau': __version__, 'created': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
            'table': ds.name, 'dirty_file': ds.dirty_path, 'dirty_sha256': _sha256(ds.dirty_path), 'rows': ds.n_rows, 'columns': ds.n_columns,
            'row_key_column': header[kc] if kc is not None else None,
            'tuples': d.n_tuples, 'seed': d.seed, 'model': d.model.name, 'model_host': d.model.host or 'replay of the stored answers', 'user': user,
            'checked_rows': d.row_ids, 'rows_given': d.rows_given, 'message': d.user_message,
            'marks': [{'row': m.row, 'column': m.column, 'value': m.value, 'correct': m.correct, 'kind': m.kind,
                       'because': [header[a] for a in d.reasons.get(m.cell, [])]} for m in d.marks],
            'hypotheses': d.hypotheses,
            'rules': [dict(r, confirmed=k in d.rule_cells, cells=len(d.rule_cells.get(k, ()))) for k, r in enumerate(d.rules)],
            'flagged_cells': len(d.flagged_cells), 'flags_per_source': {p: len(d.parts[p]) for p in PARTS}, 'flags_only_from': only,
            'seconds': d.seconds, 'requests': len(d.model.asked), 'sent': d.model.sent, 'not_readable': d.model.not_readable,
            'server_errors': d.model.errors}


def save(d, folder, user=None):
    """Writes <folder>/flags.csv and <folder>/run.json. Returns their paths."""
    os.makedirs(folder, exist_ok=True)
    flags, record = os.path.join(folder, 'flags.csv'), os.path.join(folder, 'run.json')
    flags_table(d).to_csv(flags, index=False)
    with open(record, 'w') as f:
        json.dump(run_record(d, user), f, indent=1, ensure_ascii=False)
    return flags, record


# ----------------------------------------------------------------------------------------------------------------- views for a notebook
def summary(d):
    """Flagged cells per source: all of them, and those that no other source flags."""
    import pandas as pd
    only = {p: 0 for p in PARTS}
    for s in d.sources.values():
        if len(s) == 1:
            only[s[0]] += 1
    return pd.DataFrame({'flagged cells': {p: len(d.parts[p]) for p in PARTS}, 'only from this source': only}).rename_axis('source')


class View:
    """A table for a notebook: shown as HTML in Jupyter (no package beyond the standard library is needed), as plain text elsewhere."""

    def __init__(self, html_text, plain_text):
        self.html_text, self.plain_text = html_text, plain_text

    def _repr_html_(self):
        return self.html_text

    def __repr__(self):
        return self.plain_text


def show(d, rows=None, max_rows=20):
    """The dirty table, its flagged cells highlighted: your corrections in blue, the other flags in red. rows: the rows to show
    (default: the first rows that hold a flag). Plain text marks your corrections with [ ] and the other flags with * *."""
    import html
    ds = d.dataset
    if rows is None:
        rows = sorted({i for i, _ in d.flagged_cells})[:max_rows]
    mine = {m.cell for m in d.marks}
    cell_style = 'padding:2px 6px;border:1px solid #ccc;text-align:left;white-space:pre'
    look = {'mine': 'background:#cfe2ff;color:#000', 'flag': 'background:#f8d7da;color:#000'}
    head = ''.join('<th style="%s">%s</th>' % (cell_style, html.escape(h)) for h in ['row_id'] + ds.header)
    body, plain = [], ['\t'.join(['row_id'] + ds.header)]
    for i in rows:
        tds, txt = ['<th style="%s">%d</th>' % (cell_style, i)], [str(i)]
        for j, v in enumerate(ds.rows[i]):
            kind = 'mine' if (i, j) in mine else 'flag' if (i, j) in d.flagged_cells else None
            tds.append('<td style="%s%s">%s</td>' % (cell_style, ';' + look[kind] if kind else '', html.escape(v)))
            txt.append('[%s]' % v if kind == 'mine' else '*%s*' % v if kind == 'flag' else v)
        body.append('<tr>%s</tr>' % ''.join(tds))
        plain.append('\t'.join(txt))
    legend = ('<p><span style="%s;padding:0 6px">your correction</span> <span style="%s;padding:0 6px">flagged by Trau</span></p>'
              % (look['mine'], look['flag']))
    table = '<table style="border-collapse:collapse;font-size:12px">%s%s</table>' % ('<tr>%s</tr>' % head, ''.join(body))
    return View(legend + '<div style="overflow-x:auto">%s</div>' % table, '\n'.join(plain))


def why(d, row, column):
    """The sources of one cell and the evidence for each, as text."""
    j = d.dataset.header.index(column) if isinstance(column, str) else column
    cell = (row, j)
    if cell not in d.flagged_cells:
        return 'row %d, %s ("%s") is not flagged.' % (row, d.dataset.header[j], d.dataset.rows[row][j])
    ev = evidence(d, cell)
    return 'row %d, %s ("%s") is flagged by %s.\n' % (row, d.dataset.header[j], d.dataset.rows[row][j], ', '.join(d.sources[cell])) + \
        '\n'.join('- %s: %s' % (s, ev[s]) for s in d.sources[cell])
