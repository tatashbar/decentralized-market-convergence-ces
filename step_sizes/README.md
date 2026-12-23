# Numerical tests and symbolic checks for the local theory, two goods and Lyapunov functions

Run every program from this folder. They need NumPy, SciPy, SymPy and mpmath, print to the screen and write no files. References are to the text in `../paper`.

| Program | What it does | Arithmetic | Saved output |
| --- | --- | --- | --- |
| `ces_core.py` | The model: shares, update, derivative, solver, random economies | floating point | |
| `replicate.py` | Tests of Lemma 7, Theorem 3, Theorem 6(b) and the norm example of Section 8.2; simulations with two, three and five goods | floating point | `replication_output.txt` |
| `two_goods.py` | Tests of Proposition 3 and Theorem 5(i); a linear program on orbits of period two; symbolic identities in the proof of Proposition 3 | symbolic and floating point | `two_goods_output.txt` |
| `lyapunov_candidate.py` | Block formulas in the proof of Theorem 10 (symbolic); tests of the quadratic form for different elasticities and of the function W of Section 8.3 | symbolic and floating point | `lyapunov_candidate_output.txt` |

The floating-point parts are tests and evidence. They are not part of a proof.

## Changes from the original files

In `replicate.py`, `two_goods.py` and `lyapunov_candidate.py` comments now use the theorem and section numbers of the text, and three comment lines in `replicate.py` describe its last two parts anew. `ces_core.py` is unchanged. No computation and no printed line was changed, so the saved outputs still apply.

The printed headings and the saved outputs use an older numbering:

| In the programs | In the text |
| --- | --- |
| eta*(b), F_eta | U(b), T_eta |
| Theorem 2, Lemma 3 | Theorem 4, Lemma 7 |
| Theorem 4 | Theorem 6(b) |
| Theorem 5 | Theorem 10 |
| Proposition 1 | Proposition 3 |
| "conjectured region" | the locally admissible set; the conjecture is refuted on the range of Corollary 1 and undecided elsewhere |

The simulations found no failure for steps up to U(b). Theorem 1 shows that failures exist there, for elasticities near 3/2.
