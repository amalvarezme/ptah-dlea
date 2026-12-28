"""The forecasts of fitted gradient-boosted trees, the same bit for bit as `predict` of scikit-learn and many times faster on small blocks of rows.

scikit-learn walks one tree at a time through Python, and an explanation asks for hundreds of thousands of rows in small blocks.  Here each tree has at
most 64 leaves, so the leaves that a row can still reach are the bits of one number: each split clears the bits of the side the row does not take, and the
lowest bit left is its leaf.  The values are added in the order of scikit-learn.  Without a C compiler `fast` returns the `predict` of the model."""
import ctypes
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

CODE = r"""
#include <stdint.h>
void add(const double *x, long n, long trees, const long *first, const int *col, const double *cut, const uint8_t *miss, const uint64_t *right, const long *leaf, const double *value, double *out)
{   /* x by columns; out holds the baseline */
    enum { B = 256 };
    uint64_t on[B];
    for (long s = 0; s < n; s += B) {
        long m = n - s < B ? n - s : B;
        for (long t = 0; t < trees; t++) {
            for (long i = 0; i < m; i++) on[i] = ~0ULL;
            for (long k = first[t]; k < first[t + 1]; k++) {
                const double *v = x + (long)col[k] * n + s, c = cut[k];
                const uint64_t r = right[k], l = miss[k];   /* r: leaves that stay when the row goes right */
                for (long i = 0; i < m; i++) { uint64_t left = (v[i] <= c) | ((v[i] != v[i]) & l); on[i] &= r | (0 - left); }
            }
            const double *w = value + leaf[t];
            for (long i = 0; i < m; i++) out[s + i] += w[__builtin_ctzll(on[i])];
        }
    }
}
"""


def library():
    """The compiled routine, kept by its text in the temporary folder, or None."""
    file = Path(tempfile.gettempdir()) / f"fast-trees-{os.getuid()}-{hashlib.sha256(CODE.encode()).hexdigest()[:12]}.so"
    try:
        if not file.exists():
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / "t.c").write_text(CODE)
                subprocess.run(["cc", "-O3", "-march=native", "-shared", "-fPIC", "-o", f"{d}/t.so", f"{d}/t.c"], check=True, capture_output=True)
                part = Path(f"{file}.{os.getpid()}")
                part.write_bytes(Path(f"{d}/t.so").read_bytes())
                os.replace(part, file)
        return ctypes.CDLL(str(file)).add
    except (OSError, subprocess.CalledProcessError):
        return None


def table(model):
    """Splits and leaves of every tree: leaves are numbered from left to right."""
    first, col, cut, miss, right, leaf, value = [0], [], [], [], [], [], []
    for (tree,) in model._predictors:
        n = tree.nodes
        leaf.append(len(value))
        start = len(value)

        def walk(k):
            """Leaves below node `k`, as the bits of a number."""
            if n["is_leaf"][k]:
                value.append(n["value"][k])
                return 1 << (len(value) - 1 - start)
            assert not n["is_categorical"][k]
            at = len(col)
            col.append(int(n["feature_idx"][k]))
            cut.append(n["num_threshold"][k])
            miss.append(n["missing_go_to_left"][k])
            right.append(0)
            left = walk(int(n["left"][k]))
            below = left | walk(int(n["right"][k]))
            right[at] = ~left & (2 ** 64 - 1)
            return below
        walk(0)
        assert len(value) - start <= 64
        first.append(len(col))
    return [np.array(first, np.int64), np.array(col, np.int32), np.array(cut, float), np.array(miss, np.uint8), np.array(right, np.uint64), np.array(leaf, np.int64), np.array(value, float)]


def fast(model):
    """`model.predict` for a regressor whose link is the identity."""
    add = library()
    if add is None:
        return model.predict
    given, base = table(model), float(np.ravel(model._baseline_prediction)[0])
    point = lambda a: a.ctypes.data_as(ctypes.c_void_p)

    def predict(x):
        x, out = np.asfortranarray(x, dtype=float), np.full(len(x), base)
        add(point(x), ctypes.c_long(len(x)), ctypes.c_long(len(given[5])), *map(point, given), point(out))
        return out
    return predict
