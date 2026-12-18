"""The table: reading, groups of rows, scoring.

A cell is a pair (row, column): row counts the data rows from 0 (the header is not a row), column counts from 0.
Trau reads only the dirty table. The clean table is read by the oracle user (tests) and by the scorer, never by a step of Trau."""
import csv
from collections import Counter

from . import constants as K


def read_csv(path):
    with open(path, newline='', encoding='utf-8') as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def is_null(value):
    return value.strip().lower() in K.NULLS


class RowGroups:
    """Rows grouped by the value of one column (the key): the rows about the same thing, for example the same flight."""

    def __init__(self, header, rows):
        self.header, self.rows, self._by_key = header, rows, {}

    def of(self, key_col):
        """{key value: [rows]} for one key column; rows without a key value are left out."""
        if key_col not in self._by_key:
            g = {}
            for i, r in enumerate(self.rows):
                if not is_null(r[key_col]):
                    g.setdefault(r[key_col], []).append(i)
            self._by_key[key_col] = g
        return self._by_key[key_col]

    def most_common(self, rows, col):
        """[(value, count)] of a column over some rows, most frequent first."""
        return sorted(Counter(self.rows[i][col] for i in rows).items(), key=lambda x: (-x[1], x[0]))

    def disagreeing(self, key_col, col):
        """Cells of col whose value differs from the most frequent value among the rows with the same key."""
        out = set()
        for rows in self.of(key_col).values():
            if len(rows) >= K.GROUP_MIN_ROWS:
                top = self.most_common(rows, col)[0][0]
                out |= {(i, col) for i in rows if self.rows[i][col] != top}
        return out


class Dataset:
    """One table. `name` is shown to the model and is part of the seed of the row choice.

    dataset = Dataset('hospital', 'datasets/hospital/dirty.csv', 'datasets/hospital/clean.csv')"""

    def __init__(self, name, dirty_path, clean_path=None):
        self.name, self.dirty_path, self.clean_path = name, dirty_path, clean_path
        self.header, self.rows = read_csv(dirty_path)
        assert all(len(r) == len(self.header) for r in self.rows), 'a row of the dirty table has another number of columns than the header'
        self.groups = RowGroups(self.header, self.rows)
        self._clean = None

    @property
    def n_rows(self):
        return len(self.rows)

    @property
    def n_columns(self):
        return len(self.header)

    # ---- the clean table: for the oracle user and the scorer only
    def clean_rows(self):
        if self._clean is None:
            assert self.clean_path, 'this dataset has no clean table'
            _, clean = read_csv(self.clean_path)
            assert len(clean) == len(self.rows) and all(len(r) == len(self.header) for r in clean), 'dirty and clean tables do not align'
            self._clean = clean
        return self._clean

    def wrong_cells(self):
        """The cells whose dirty and clean strings differ."""
        return {(i, j) for i, (d, c) in enumerate(zip(self.rows, self.clean_rows())) for j, (x, y) in enumerate(zip(d, c)) if x != y}

    def score(self, flagged_cells):
        """Precision, recall and F1 of a set of flagged cells over the whole table."""
        truth, flagged = self.wrong_cells(), set(flagged_cells)
        tp = len(flagged & truth)
        p = tp / len(flagged) if flagged else 0.0
        r = tp / len(truth) if truth else 0.0
        return {'precision': p, 'recall': r, 'f1': 2 * p * r / (p + r) if p + r else 0.0, 'flagged_cells': len(flagged), 'true_positives': tp}


class ColumnIndex:
    """The dirty table with every value stripped of outer spaces, and counts that the detectors use."""

    def __init__(self, rows):
        self.rows = [[v.strip() for v in r] for r in rows]
        self.n_rows, self.n_columns = len(self.rows), len(self.rows[0]) if self.rows else 0
        self.count = [{} for _ in range(self.n_columns)]             # per column: value -> number of rows
        self._rows_with = [{} for _ in range(self.n_columns)]        # per column: value (not empty) -> rows, in order
        for i, r in enumerate(self.rows):
            for j, v in enumerate(r):
                self.count[j][v] = self.count[j].get(v, 0) + 1
                if v != '':
                    self._rows_with[j].setdefault(v, []).append(i)
        self._top = {}

    def group_size(self, col, value):
        """Number of rows that hold the value in the column."""
        return len(self._rows_with[col][value])

    def top_two(self, col, value, other):
        """Among the rows that hold `value` in `col`: (most frequent value of column `other`, its rows, rows of the second value).
        Ties go to the value that comes first in the table."""
        key = (col, value, other)
        if key not in self._top:
            counts = {}
            for i in self._rows_with[col][value]:
                v = self.rows[i][other]
                counts[v] = counts.get(v, 0) + 1
            two = sorted(counts.items(), key=lambda x: -x[1])[:2]
            self._top[key] = (two[0][0], two[0][1], two[1][1] if len(two) > 1 else 0)
        return self._top[key]
