# Exact witnesses and checks for the period-four orbits and the interval test

Run every program from this folder, with assertions enabled (never `python -O`). References are to the text in `../paper`.

| Program | Verifies | Arithmetic | Needs |
| --- | --- | --- | --- |
| `replay.py` | The three rational economies of Section 4.4, from the `.json` files alone: supply, positivity, every price equation at all four dates, four distinct prices | exact | standard library |
| `negative_tests.py` | The checker rejects a rounded step, an altered taste weight and exchanged dates | exact | standard library |
| `rational.py` | Builds the three `.json` files (writes into the current folder) | exact | standard library |
| `direct.py` | Three economies with primary groups only (64, 64 and 32 households); `--export` writes the `.hex` files into the current folder | exact | standard library |
| `rectangle.py` | Lemma 3 (101 matrix checks) and the constants of Section 4.7 | exact | standard library |
| `certificates.py` | Data: price tables and descriptors | | |
| `discovery.py` | Repeats the linear programming step of the search; not part of a proof | floating point | NumPy, SciPy |
| `interval_lists.py` | The lists of Definition 2 for small sizes (`--demo`, or `--list A B M D`); does not exhaust Theorem 2 | exact | standard library |
| `verify.py` | Parameter identities (exact) and random tests of the bounds of Section 6 (floating point) | mixed | standard library |
| `rotating.py` | Three examples for Proposition 2 | floating point | NumPy, SciPy |
| `run_all.py` | Runs everything and compares the regenerated data files byte for byte, in a temporary folder | | NumPy, SciPy |

`results.txt` is a saved output of `run_all.py`. Solver diagnostics may differ between platforms.

In `interval_lists.py`, "(1)" in a comment is the moment condition (23) of the text.

## Changes from the original files

- `rational.py` and `direct.py` write their data files with Unix line endings (`newline='\n'`). Before this change `run_all.py` reported a difference on Windows, because of line endings only.
- `interval_lists.py`: the first comment names Theorem 2 (it said Theorem 1).
- `rotating.py`: the first comment names Proposition 2 and Section 6.2 (it cited a page of an earlier draft).

No computation was changed. `results.txt`, the `.json` and the `.hex` files are the original ones.
