"""The kind of a wrong cell, for the analysis "recall by error kind" in comparison.ipynb (not a part of Trau). A wrong cell gets its kind
from its dirty and its clean value:

  missing   the dirty value is empty or a placeholder such as "n/a"
  range     in a column of numbers: the dirty value is a number outside the column's usual range, or not a number, and the clean value
            is inside it
  format    the same letters and digits in another form
  typo      one or two characters off (one for a value of up to five characters)
  replaced  any other value

    kinds = ErrorKinds(trau.dataset.ColumnIndex(dataset.rows))
    kinds.error_kind(column, dirty_value, clean_value)"""
import math
import re
import statistics

from trau import constants as K
from trau.detectors import banded_distance, differ_in_digit_tokens

PLACEHOLDERS = {'', 'nan', 'null', 'none', 'n/a', 'na', 'n.a.', '-', '--', '?', '??', 'unknown', 'missing', 'empty', 'not available', 'tbd',
                'xxx', '#n/a', '0000-00-00'}


def _letters_and_digits(v):
    return re.sub(r'[\W_]+', '', v.lower())


def _number(v):
    try:
        x = float(v.replace(',', ''))
        return x if math.isfinite(x) else None
    except ValueError:
        return None


class ErrorKinds:
    """The kind of error of a cell: missing, range, format, typo or replaced."""

    def __init__(self, index):
        self.index = index
        self._stats = {}

    def _column_stats(self, j):
        """(share of numbers among the filled cells, the usual range [Q1 - 3 IQR, Q3 + 3 IQR] or None under 20 numbers)."""
        if j not in self._stats:
            numbers, total = [], 0
            for v, c in self.index.count[j].items():
                if v.lower() in PLACEHOLDERS:
                    continue
                total += c
                x = _number(v)
                if x is not None:
                    numbers += [x] * c
            usual = None
            if len(numbers) >= 20:
                q = statistics.quantiles(numbers, n=4)
                iqr = q[2] - q[0]
                usual = (q[0] - 3 * iqr, q[2] + 3 * iqr)
            self._stats[j] = (len(numbers) / total if total else 0.0, usual)
        return self._stats[j]

    def out_of_range(self, j, v):
        share, usual = self._column_stats(j)
        if usual is None or v.lower() in PLACEHOLDERS:
            return False
        x = _number(v)
        if x is None:
            return share >= .9
        return x < usual[0] or x > usual[1]

    def error_kind(self, j, value, correct):
        """The kind of error of a cell of column j: its dirty value and its correct value."""
        if value.lower() in PLACEHOLDERS:
            return 'missing'
        xv, xc = _number(value), _number(correct)
        if xc is not None and (xv is not None or self._column_stats(j)[0] >= .9):
            return 'range' if self.out_of_range(j, value) and not self.out_of_range(j, correct) else 'replaced'
        if _letters_and_digits(value) == _letters_and_digits(correct):
            return 'format'
        k = 1 if len(correct) <= 5 else K.TYPO_MAX_DISTANCE
        if not differ_in_digit_tokens(value, correct) and banded_distance(value.lower(), correct.lower(), k) <= k:
            return 'typo'
        return 'replaced'
