"""The oracle user: the user of the tests.

A language model that is given the true values of the checked tuples and writes the chat message. It knows the truth, as Raha's
oracle does, but its message can contain mistakes. It is the only part beside the scorer that reads the clean table.
What it knows: (1) the wrong cells of the checked tuples with their correct values; (2) for a wrong cell, up to two columns that
fix its column in the clean table (a rule of the whole clean table), which it may give as the reason.
Its model runs on the Ollama server, as the system's model does; its requests have the same form as the system's (trau.model)."""
import json
import os
import urllib.error
import urllib.request
import zlib

from trau import constants as K
from trau.chat import marks_of
from trau.model import Model, post_json, unload_others
from trau.prompts import rows_as_csv

ORACLE_MODEL = 'hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M'   # the model that plays the user: Gemma 4 12B (Q4_K_M), its tag at the Ollama server
ORACLE_TEMPERATURE = 0.7
ORACLE_TOP_P = 0.95
ORACLE_MAX_TOKENS = 4096
SEED_NAME = 'trau_oracle_user'                # the seed of a message is crc32('<SEED_NAME>|<table>|<tuples>|<seed>')

SYSTEM = ('You are checking a few rows of a table, in a chat with an assistant that will clean the whole table for you. You know the correct '
          'value of every cell in these rows.')
NOTHING_WRONG = 'I went through these rows and every value looks right to me.'
_WHY = (' Where a note in brackets says that the right value follows from another column, say this in your message for that value in a few words '
        '(for example "because of its zip code").')


def oracle_prompt(table, header, rows, row_ids, marks, reasons):
    lines = []
    for m in marks:
        cols = reasons.get(m.cell, [])
        note = '' if not cols else ' (the right value follows from the column%s %s)' % ('s' if len(cols) > 1 else '', ' and '.join('"%s"' % header[a] for a in cols))
        lines.append('- row_id %d, %s: "%s" should be "%s"%s' % (m.row, m.column, m.value, m.correct, note))
    return ('The assistant showed you these %d rows of the table "%s":\n%s\n\nThese values in them are wrong (row_id, column: wrong value, then '
            'the correct value):\n%s\n\nReply to the assistant in your own words, the way a person types in a chat. Tell it every wrong value in '
            'these rows and what it should be, saying which row (by its row_id) and which column. You may group values that have the same '
            'problem, but leave none out, and do not mention values that are fine.%s Plain sentences, no bullet points, no table. Answer with '
            'your message only.' % (len(row_ids), table, rows_as_csv(header, rows, row_ids), '\n'.join(lines), _WHY))


def oracle_request(system, user, seed, model=None):
    """The request in the form of Ollama's /api/chat, as the system's requests: thinking off, and a prompt that does not fit the context
    gives an error, never a cut prompt. top_k and min_p as in the system's sampled requests."""
    options = {'seed': seed, 'temperature': ORACLE_TEMPERATURE, 'top_p': ORACLE_TOP_P, 'top_k': K.SAMPLED_TOP_K, 'min_p': K.SAMPLED_MIN_P,
               'num_predict': ORACLE_MAX_TOKENS, 'num_ctx': K.CONTEXT_TOKENS}
    return {'model': model or ORACLE_MODEL, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}], 'stream': False,
            'think': False, 'truncate': False, 'shift': False, 'keep_alive': -1, 'options': options}


def clean_table_rules(clean, n_columns):
    """{(a, j): purity} for the rules "column a fixes column j" that hold in the clean table, and the rows grouped by value per column."""
    groups = [{} for _ in range(n_columns)]
    for i, r in enumerate(clean):
        for a in range(n_columns):
            groups[a].setdefault(r[a].strip(), []).append(i)
    out = {}
    for a in range(n_columns):
        big = [rows for v, rows in groups[a].items() if v != '' and len(rows) >= 2]
        covered = sum(len(r) for r in big)
        if covered * 2 < len(clean):
            continue
        for j in range(n_columns):
            if j == a:
                continue
            agree, all_counts = 0, {}
            for rows in big:
                c = {}
                for k in rows:
                    v = clean[k][j].strip()
                    c[v] = c.get(v, 0) + 1
                    all_counts[v] = all_counts.get(v, 0) + 1
                agree += max(c.values())
            purity = agree / covered
            base = max(all_counts.values()) / covered
            if purity >= .99 and (1 - purity) <= .2 * (1 - base):
                out[(a, j)] = purity
    return out, groups


class OracleUser:
    """oracle = OracleUser(dataset, host='http://127.0.0.1:11434', stored_answers='stored_answers/hospital')
    flagged_cells = Detection().run(dataset, oracle)

    model: the model that plays the user (default ORACLE_MODEL, the model of the evaluation; its stored messages are found only with it).
    exclusive: the server's other models are unloaded before each message (one model in memory at a time)."""

    def __init__(self, dataset, host=None, stored_answers=None, timeout=900, model=None, exclusive=False):
        self.dataset, self.host, self.folder, self.timeout = dataset, host, stored_answers, timeout
        self.model, self.exclusive = model or ORACLE_MODEL, exclusive
        self._rules = None
        self.missing = 0
        self.asked = []

    def true_marks(self, row_ids):
        """The wrong cells of the checked tuples, with their correct values (from the clean table)."""
        clean = self.dataset.clean_rows()
        corrections = {(i, j): clean[i][j] for i in row_ids for j in range(self.dataset.n_columns)}
        marks, _ = marks_of(self.dataset, row_ids, corrections)
        return marks

    def reasons(self, marks):
        """{cell: [columns]}: for a wrong cell, up to two columns that fix its column in the clean table and have a repeated value in this row."""
        clean = self.dataset.clean_rows()
        if self._rules is None:
            self._rules = clean_table_rules(clean, self.dataset.n_columns)
        fixes, groups = self._rules
        out = {}
        for m in marks:
            i, j = m.cell
            cand = sorted(((p, a) for (a, jj), p in fixes.items() if jj == j and clean[i][a].strip() != '' and len(groups[a][clean[i][a].strip()]) >= 2), reverse=True)[:2]
            if cand:
                out[(i, j)] = [a for _, a in cand]
        return out

    def message(self, row_ids, n_tuples, seed):
        """The chat message for the checked tuples. Returns (message or None, true marks, what the oracle user was told as reasons)."""
        d = self.dataset
        marks = self.true_marks(row_ids)
        reasons = self.reasons(marks)
        if not marks:
            return NOTHING_WRONG, marks, reasons
        prompt = oracle_prompt(d.name, d.header, d.rows, row_ids, marks, reasons)
        return self._say(SYSTEM, prompt, zlib.crc32(('%s|%s|%d|%d' % (SEED_NAME, d.name, n_tuples, seed)).encode())), marks, reasons

    def __call__(self, dataset, row_ids, seed):
        """The form in which Detection.run asks its user: the message, or (message, False) when no value in the tuples is wrong."""
        message, marks, _ = self.message(row_ids, len(row_ids), seed)
        if message is None:
            raise RuntimeError('the oracle user gave no message (no stored message and no model server)')
        return message if marks else (message, False)

    # ---- the model call, with stored messages
    def _say(self, system, user, seed):
        request = oracle_request(system, user, seed, self.model)
        key = Model.key(request)
        self.asked.append(key)
        path = os.path.join(self.folder, key[:2], key + '.json') if self.folder else None
        if path and os.path.exists(path):
            with open(path) as f:
                return json.load(f)['answer']
        if not self.host:
            self.missing += 1
            return None
        for attempt in range(3):
            try:
                if self.exclusive:
                    unload_others(self.host, self.model)
                body = dict(request, options=dict(request['options'], seed=seed + attempt))
                try:
                    rep = post_json(self.host + '/api/chat', body, self.timeout)
                except urllib.error.HTTPError as e:          # a model that does not take the field `think`: the same request without it
                    if e.code == 400 and 'think' in e.read().decode('utf-8', 'replace').lower():
                        rep = post_json(self.host + '/api/chat', {k: v for k, v in body.items() if k != 'think'}, self.timeout)
                    else:
                        raise
                text = ((rep.get('message') or {}).get('content') or '').strip()
                cut_off = rep.get('done_reason') == 'length'
                info = {'prompt_tokens': rep.get('prompt_eval_count', 0), 'completion_tokens': rep.get('eval_count', 0), 'attempt': attempt, 'cut_off': cut_off}
                if text and (not cut_off or attempt == 2):                                  # a message cut off at the limit is kept on the last try
                    if path:
                        os.makedirs(os.path.dirname(path), exist_ok=True)
                        with open(path, 'w') as f:
                            json.dump({'request': request, 'answer': text, 'info': info}, f)
                    return text
            except Exception:                                                              # server or network error: try again
                pass
        return None
