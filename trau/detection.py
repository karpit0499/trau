"""Trau 1.0: error detection for tables from a few checked tuples and one chat message. Class Detection runs three steps:

    Plan -> Chat -> Generalize -> flagged cells, each with its sources and the evidence for it

    import trau
    detection = trau.Detection()
    detection.LABELING_BUDGET = 10
    dataset = trau.Dataset('hospital', 'datasets/hospital/dirty.csv')
    flagged_cells = detection.run(dataset, user)       # user(dataset, row_ids, seed) -> the user's message about these rows

Plan        the model writes up to five hypotheses about the errors of the table; the hypotheses take turns choosing the tuples to check
Chat        the user writes about the checked tuples in plain words; the mark reader turns the message into marks (cell, correct value,
            reason)
Generalize  rules: the rule writer writes rules from the marks; a rule is kept only where the checked tuples confirm it
            detectors (no model): missing-value tool, added-text tool, typo detector and reasons

Trau reads the dirty table and the user's message. It flags cells; it never changes a value."""
import os
import random
import re
import time
import types
import zlib

from . import chat as C
from . import constants as K
from . import detectors as D
from . import prompts as P
from . import rules as R
from .dataset import ColumnIndex
from .model import Model

ROW_CHOICE_SEED = 'trau_row_choice'       # the seed of the row choice is crc32('<this>|<table>|<tuples>|<seed>')
PLAN_ROWS_SEED = 'trau_plan_rows'          # the rows shown with the column profile: crc32('<this>|<table>')
PROFILE_SEED = 'trau_profile'              # the rare values shown in the column profile: crc32('<this>|<table>')

# The sources of a flagged cell, in the order in which they are listed.
PARTS = ('your correction', 'rule', 'missing-value tool', 'added-text tool', 'typo detector', 'reason')


# ----------------------------------------------------------------------------------------------------------------- Plan
def profile_columns(header, rows, rng):
    """Column profile: per column the number of distinct values, the most frequent values with counts, some values that occur once,
    and the shortest and longest value length."""
    out = []
    for j, name in enumerate(header):
        col = [r[j] for r in rows]
        count = {}
        for v in col:
            count[v] = count.get(v, 0) + 1
        top = sorted(count.items(), key=lambda kv: (-kv[1], kv[0]))[:K.PROFILE_TOP_VALUES]
        single = sorted(v for v, c in count.items() if c == 1)
        rare = rng.sample(single, min(K.PROFILE_RARE_VALUES, len(single))) if single else []
        lengths = [len(v) for v in col]
        out.append({'column': name, 'distinct': len(count), 'top_values': [[v, c] for v, c in top], 'rare_values': rare,
                    'length_min': min(lengths), 'length_max': max(lengths)})
    return out


def _hypotheses_of(answer, header, n_hypotheses):
    out = []
    for k, h in enumerate((answer or {}).get('hypotheses', [])[:n_hypotheses]):
        cols = [c for c in (h.get('columns') or []) if isinstance(c, str) and c in header]
        pattern = h.get('pattern') or ''
        key = h.get('key') if isinstance(h.get('key'), str) and h.get('key') in header else ''
        out.append({'id': str(h.get('id') or 'H%d' % (k + 1))[:20], 'error_type': str(h.get('error_type', ''))[:200], 'columns': cols,
                    'description': str(h.get('description', ''))[:400], 'pattern': pattern if isinstance(pattern, str) and R.compiles(pattern) else '', 'key': key})
    return out


def propose_hypotheses(model, dataset, n_hypotheses=5):
    """Hypotheses: the model reads the column profile and 20 random rows and names up to 5 likely kinds of error, each with its
    columns, a pattern for values that may show it, and a key column when the error is a disagreement between rows about the same thing.
    An answer that cannot be read is asked once more as a sampled answer. Returns (hypotheses, info)."""
    header, rows, table = dataset.header, dataset.rows, dataset.name
    profile = profile_columns(header, rows, random.Random(zlib.crc32(('%s|%s' % (PROFILE_SEED, table)).encode())))
    shown = sorted(random.Random(zlib.crc32(('%s|%s' % (PLAN_ROWS_SEED, table)).encode())).sample(range(len(rows)), min(K.PLAN_SAMPLE_ROWS, len(rows))))
    prompt = P.hypotheses_prompt(table, header, rows, profile, shown, n_hypotheses)
    is_list = lambda a: isinstance(a.get('hypotheses'), list) and all(isinstance(h, dict) for h in a['hypotheses'])     # noqa: E731
    answer, info = model.ask(P.HYPOTHESES_SYSTEM, prompt, is_list)
    if answer is None and not info.get('error'):
        answer, info = model.ask(P.HYPOTHESES_SYSTEM, prompt, is_list, seed=K.RETRY_SEED, sampled=True)
        info = dict(info, second_try=True)
    return _hypotheses_of(answer, header, n_hypotheses), info


def choose_rows(dataset, hypotheses, n_tuples, seed):
    """Row choice: one random row per hypothesis in turn (a row its pattern matches; for a key hypothesis a row whose value disagrees with
    the other rows of the same key) until n_tuples rows are chosen; random rows fill the rest. Returns the row numbers, sorted."""
    header, rows, groups = dataset.header, dataset.rows, dataset.groups
    rng = random.Random(zlib.crc32(('%s|%s|%d|%d' % (ROW_CHOICE_SEED, dataset.name, n_tuples, seed)).encode()))
    pools = []
    for h in hypotheses:
        cols = [header.index(c) for c in h['columns']] or list(range(len(header)))
        match = None
        if h['pattern']:
            rx = re.compile(h['pattern'])
            try:
                with R.time_limit():
                    match = [i for i, r in enumerate(rows) if any(rx.search(r[j]) for j in cols)]
            except TimeoutError:
                match = None
        elif h.get('key'):
            k = header.index(h['key'])
            match = sorted({i for j in cols if j != k for i, _ in groups.disagreeing(k, j)})
        if match is None:
            continue
        rng.shuffle(match)
        pools.append(match)
    chosen, taken = [], set()
    progress = True
    while len(chosen) < n_tuples and progress:
        progress = False
        for pool in pools:
            while pool and pool[-1] in taken:
                pool.pop()
            if pool and len(chosen) < n_tuples:
                i = pool.pop()
                chosen.append(i)
                taken.add(i)
                progress = True
    rest = [i for i in range(len(rows)) if i not in taken]
    rng.shuffle(rest)
    chosen += rest[:n_tuples - len(chosen)]
    return sorted(chosen)


# ----------------------------------------------------------------------------------------------------------------- Generalize: helpers
def outside(cells, row_ids):
    """The cells that are not in the checked tuples (inside them only the user's own corrections count)."""
    ids = set(row_ids)
    return {c for c in cells if c[0] not in ids}


# ----------------------------------------------------------------------------------------------------------------- the steps
class Detection:
    """The parameters of Trau 1.0 and its three steps."""

    def __init__(self):
        self.LABELING_BUDGET = 10          # number of tuples the user checks (5 to 20)
        self.MODEL = 'gemma4:26b-a4b-it-qat'    # the model's tag at the Ollama server
        self.MODEL_HOST = 'http://127.0.0.1:11434'
        self.TEMPERATURE = 0
        self.SEED = 1                      # seed of the row choice
        self.TIME_LIMIT = K.TIME_LIMIT_SECONDS
        self.VERBOSE = False
        self.SAVE_RESULTS = True
        self.N_HYPOTHESES = 5
        self.MAX_TOKENS = {'answer': K.MAX_TOKENS, 'chat_after_cut': K.MAX_TOKENS_AFTER_CUT}
        self._hypotheses = {}              # hypotheses per table and model: written once, by the first run of the table

    def _say(self, *a):
        if self.VERBOSE:
            print(*a, flush=True)

    def model_for(self, stored_answers=None, run=None, exclusive=False):
        """The connection to the model with this object's parameters. stored_answers: a folder of stored answers (a replay reads
        them when MODEL_HOST is None); exclusive: other models are unloaded from the server before each request."""
        return Model(self.MODEL_HOST, self.MODEL, stored_answers, save=self.SAVE_RESULTS, temperature=self.TEMPERATURE,
                     max_tokens=self.MAX_TOKENS['answer'], run=run or '%d_%d' % (self.LABELING_BUDGET, self.SEED), exclusive=exclusive)

    # ---- Plan
    def plan(self, dataset, model, hypotheses=None, row_ids=None):
        """Profiles the columns, lets the model write hypotheses and chooses the rows to check. row_ids: rows given from outside (the
        stored messages talk about the rows of their run, so a run with a stored message checks exactly those rows)."""
        t0 = time.time()
        R.TIME_LIMIT = self.TIME_LIMIT
        d = types.SimpleNamespace(dataset=dataset, model=model, n_tuples=self.LABELING_BUDGET, seed=self.SEED, index=ColumnIndex(dataset.rows),
                                  seconds={}, user_message=None)
        d.hypotheses, d.hypotheses_info = (hypotheses, {'given': True}) if hypotheses is not None else self.hypotheses_of(dataset, model)
        d.rows_given = row_ids is not None
        d.row_ids = sorted(row_ids) if row_ids is not None else choose_rows(dataset, d.hypotheses, d.n_tuples, d.seed)
        d.seconds['plan'] = round(time.time() - t0, 2)
        self._say('Plan: %d hypotheses; rows to check: %s' % (len(d.hypotheses), d.row_ids))
        return d

    def hypotheses_of(self, dataset, model):
        """The hypotheses of a table are written once, by its first run, and kept with the stored answers (<stored_answers>/hypotheses/
        <table>.json); every later run of the table, and a replay, uses them. Returns (hypotheses, info)."""
        import json
        mark = (dataset.name, self.N_HYPOTHESES, model.name)
        if mark not in self._hypotheses:
            path = os.path.join(model.folder, 'hypotheses', dataset.name + '.json') if model.folder else None
            rec = None
            if path and os.path.exists(path):
                with open(path) as f:
                    rec = json.load(f)
                if (rec.get('n_hypotheses'), rec.get('model')) != (self.N_HYPOTHESES, model.name):
                    rec = None
            if rec is not None:
                self._hypotheses[mark] = (rec['hypotheses'], dict(rec.get('info', {}), from_file=True))
            else:
                hypotheses, info = propose_hypotheses(model, dataset, self.N_HYPOTHESES)
                if path and model.save and model.host and 'error' not in info:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path + '.tmp', 'w') as f:
                        json.dump({'table': dataset.name, 'n_hypotheses': self.N_HYPOTHESES, 'model': model.name, 'hypotheses': hypotheses, 'info': info}, f)
                    os.replace(path + '.tmp', path)
                self._hypotheses[mark] = (hypotheses, info)
        return self._hypotheses[mark]

    # ---- Chat
    def chat(self, d, user_message, expect_marks=True):
        """The mark reader reads the user's message: marks (cells with correct values) and reasons."""
        t0 = time.time()
        d.user_message = user_message
        d.corrections, d.reasons, d.chat_notes = C.read_marks(d.model, d.dataset, d.row_ids, user_message, expect_marks, self.MAX_TOKENS['chat_after_cut'])
        d.marks, d.said = C.marks_of(d.dataset, d.row_ids, d.corrections)
        d.marked = {m.cell for m in d.marks}
        d.seconds['chat'] = round(time.time() - t0, 2)
        self._say('Chat: %d marks' % len(d.marks))
        return d

    # ---- Generalize
    def generalize(self, d):
        """From the marks to the whole table: rules that the checked tuples confirm, and the detectors. Sets d.parts (cells per source),
        d.flagged_cells and d.sources (sources per flagged cell)."""
        t0 = time.time()
        ds, ids = d.dataset, d.row_ids
        d.rules, info = R.write_rules(d.model, ds, d.hypotheses, d.row_ids, d.said)
        if info.get('error'):
            raise C.ModelError('server error in the rule writer: %s' % info['error'])
        d.rule_cells = R.confirmed_rule_cells(d.rules, ds, d.row_ids, d.marks)          # {rule index: cells}, confirmed rules only
        pattern = set().union(*(c for k, c in d.rule_cells.items() if d.rules[k]['type'] == 'pattern'))
        group = set().union(*(c for k, c in d.rule_cells.items() if d.rules[k]['type'] != 'pattern'))
        parts = {'your correction': set(d.marked),
                 'rule': outside(pattern | group, ids)}
        d.seconds['generalize_rules'] = round(time.time() - t0, 2)
        t1 = time.time()
        parts['missing-value tool'] = outside(D.spread_missing(ds, d.row_ids, d.marks), ids)
        parts['added-text tool'] = outside(D.spread_added_text(ds, d.row_ids, d.marks), ids)
        parts['typo detector'] = outside(D.find_typos(ds.rows), ids)
        d.reasons_by_column = {}
        for (i, j), cols in d.reasons.items():
            if (i, j) in d.marked:
                d.reasons_by_column.setdefault(j, set()).update(cols)
        parts['reason'] = outside(D.apply_reasons(d.index, d.reasons_by_column), ids)
        d.seconds['generalize_detectors'] = round(time.time() - t1, 2)
        d.parts = parts
        d.flagged_cells = set().union(*parts.values())
        d.sources = {c: [p for p in PARTS if c in parts[p]] for c in d.flagged_cells}
        self._say('Generalize: %d rules (%d confirmed); %d flagged cells' % (len(d.rules), len(d.rule_cells), len(d.flagged_cells)))
        return d

    # ---- all steps
    def run(self, dataset, user, model=None, stored_answers=None, row_ids=None):
        """All steps for one table. user(dataset, row_ids, seed) returns the user's message about the rows, or (message, False) when the
        user says that nothing is wrong. Returns the set of flagged cells (row, column); the run itself is kept in self.last_run."""
        model = model or self.model_for(stored_answers)
        d = self.plan(dataset, model, row_ids=row_ids)
        said = user(dataset, d.row_ids, self.SEED)
        message, expect = said if isinstance(said, tuple) else (said, True)
        self.chat(d, message, expect)
        self.generalize(d)
        model.save_run()
        self.last_run = d
        return d.flagged_cells
