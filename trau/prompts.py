"""Every prompt text of Trau, in one place. A change of one character here changes the model's answers."""
import json

from . import constants as K


def rows_as_csv(header, rows, row_ids):
    """Some rows as CSV text with a first column row_id. A value with a comma or a double quote is put in double quotes."""
    lines = ['row_id,' + ','.join(header)]
    for i in row_ids:
        lines.append(str(i) + ',' + ','.join('"%s"' % v.replace('"', "'") if (',' in v or '"' in v) else v for v in rows[i]))
    return '\n'.join(lines)


# ----------------------------------------------------------------------------------------------------------------- Plan: hypotheses
HYPOTHESES_SYSTEM = ('You are a data-quality analyst. You look at a table and state hypotheses about the most common kinds of '
                     'errors in it, so that someone can check a few rows for them.')


def hypotheses_prompt(table, header, rows, profile, shown_rows, n_hypotheses=5):
    return ('Table "%s": %d rows, %d columns.\nColumn profiles (distinct values, most frequent values with counts, some '
            'values that occur once, value lengths):\n%s\n\n20 random rows:\n%s\n\n'
            'State up to %d hypotheses about the most common error types in THIS table. For each give: an id (H1, H2, ...), '
            'the error type, the columns it affects (exact column names), a one-sentence description, "pattern": a Python '
            'regular expression that matches values that MAY show this error (it may over-match; "" if no pattern fits), and '
            '"key": if the error is a value that disagrees with other rows about the same thing, the column that identifies '
            'that thing (else ""). Answer with one JSON object only, no other text: '
            '{"hypotheses": [{"id": "H1", "error_type": "...", "columns": ["..."], "description": "...", "pattern": "...", '
            '"key": ""}]}'
            % (table, len(rows), len(header), json.dumps(profile, ensure_ascii=False), rows_as_csv(header, rows, shown_rows), n_hypotheses))


# ----------------------------------------------------------------------------------------------------------------- Chat: mark reader
MARK_READER_SYSTEM = ('You are an assistant that cleans tables. A user checked some rows for you and told you in a chat which values are wrong. You '
                      'write down exactly the cells the user named.')
_BECAUSE = (' If the user says that a wrong value follows from another column (the user gives that column as the reason), add "because": ["<column name>"] '
            'to that mark, with the exact column name from the header above; if the user gives no such reason for a value, leave "because" out.')


def mark_reader_prompt(table, header, rows, row_ids, user_message):
    return ('Table "%s". The rows you showed the user:\n%s\n\nThe user wrote:\n"""\n%s\n"""\n\nList every cell the user says is wrong, with the '
            'value the user says it should have ("" if it should be empty). Use the row_id and the exact column name from the header above. Do not '
            'add cells the user did not name.%s Answer with one JSON object only, no other text: {"marks": [{"row_id": <row_id>, "column": "<column '
            'name>", "correct": "<value>", "because": ["<column name>"]}]}' % (table, rows_as_csv(header, rows, row_ids), user_message, _BECAUSE))


def value_repeated_prompt(table, header, rows, row_ids, user_message, cells):
    """The follow-up question for cells that the chatbot named with the value they hold now."""
    listed = '\n'.join('- row_id %d, %s: the cell holds "%s"' % (i, header[j], rows[i][j]) for i, j in cells)
    return ('Table "%s". Some of the rows you showed the user:\n%s\n\nThe user wrote about all the rows they checked:\n"""\n%s\n"""\n\nThe user '
            'says these cells are wrong:\n%s\n\nRead the user\'s message again. For each of these cells give the value the user says it should '
            'have, written exactly as the user wrote it ("" if it should be empty). If the user gives no value for a cell, leave the cell out. '
            'Answer with one JSON object only, no other text: {"marks": [{"row_id": <row_id>, "column": "<column name>", "correct": "<value>"}]}'
            % (table, rows_as_csv(header, rows, row_ids), user_message, listed))


# ----------------------------------------------------------------------------------------------------------------- the marks in words
# What the rule writer reads as "what the user said": a short text that the code writes from the marks.
KIND_TEXT = {'missing': 'the value is missing, but there should be one',
             'null_text': "an empty value is written as text (for example '%(ex)s'); it should simply be empty",
             'x': "a letter was replaced by 'x' (the 'x' does not belong in the word or number)",
             'extra': 'extra text was added to the value (%(ex)s)',
             'cut': 'part of the value is missing',
             'format': 'the value is written in a different format (capital letters, spaces or punctuation)',
             'number': 'the number is written differently (the same number, other digits or signs)',
             'conflict': 'the value disagrees with the other rows that have the same %(key)s; most of those rows have the '
                         'right value',
             'typo': 'a small typo (one or two characters wrong, missing or extra)',
             'other': 'the value is simply wrong (a different value)'}
NO_MARKS_TEXT = 'I looked at these %d rows carefully and found no errors in them.'
MARKS_FIRST = 'I looked at these %d rows and found %d wrong cells.'
MARKS_KIND = '%d of them: %s, in %s; for example in %s "%s" should be "%s".'
MARKS_LAST = 'Please mark every cell in the whole table that has the same kind of error, and nothing else.'


# ----------------------------------------------------------------------------------------------------------------- Generalize: rule writer
RULE_WRITER_SYSTEM = ('You help a user clean a table. From the error hypotheses, the rows the user checked and what the user said, '
                      'you write rules that find the erroneous cells in the whole table.')


def rule_writer_prompt(table, header, rows, hypotheses, row_ids, said):
    said = said if said else '(The user gave no feedback; rely on the hypotheses and the rows.)'
    return ('Table "%s" has %d rows and these columns: %s.\nError hypotheses:\n%s\n\nRows the user checked:\n%s\n\n'
            'What the user said:\n%s\n\nWrite up to 5 rules that find the erroneous cells in the whole table. A rule has one '
            'of two types.\n'
            '- "pattern": "columns" (exact names, or ["*"] for all columns), "candidate_regex" (a Python regular expression '
            'that matches EVERY value that might have this error; it may over-match, a later step judges each match) and '
            '"criterion" (one or two sentences: when is a matching value really an error).\n'
            '- "group": for values that must agree across rows about the same thing: "key" (the column that identifies the '
            'thing), "columns" (the columns whose values must agree for the same key) and "criterion" (which of the '
            'disagreeing values are errors). A later step shows, for each key, the values found and how many rows have each.\n'
            'Answer with one JSON object only, no other text: {"rules": [{"type": "pattern", "columns": ["..."], '
            '"candidate_regex": "...", "criterion": "..."}, {"type": "group", "key": "...", "columns": ["..."], '
            '"criterion": "..."}]}'
            % (table, len(rows), ', '.join(header), json.dumps(hypotheses, ensure_ascii=False), rows_as_csv(header, rows, row_ids), said))
