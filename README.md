# Necessary and Sufficient Conditions for Decentralized Market Convergence: An Infinite Characterization and Exact Counterexamples in CES Exchange Economies

Tohid Atashbar. Version 1.0, 23 December 2026. Not yet peer reviewed.

DOI (all versions): [10.5281/zenodo.25549768](https://doi.org/10.5281/zenodo.25549768). Version 1.0: [10.5281/zenodo.25549769](https://doi.org/10.5281/zenodo.25549769).

In a decentralized market each price moves in proportion to the excess demand for its own good, and all prices move at once. We ask which step sizes eta in (0,1] lead to one market-clearing price from every positive start in every finite exchange economy whose households have CES preferences with elasticities in [a,b]. For a below 1/2 no step works. For a at least 1/2 the clearing price is unique, and it is locally attracting in every such economy exactly when eta is at most U(b), where U(b)=1 for b up to 3/2 and U(b)=8(b-1)/(2b-1)^2 above. With two goods the steps up to U(b) are exactly those that work. With many goods this can fail. For every common elasticity in [1+log_4(99/50), 3/2] and every step in [1-2^(-128), 1] there is an economy with 16 goods, strictly positive endowments and a unique, locally attracting clearing price that has an exact price orbit of least period four. This proof is computer-assisted and uses exact arithmetic. We give necessary and sufficient conditions on the step for the whole class: a countable family of finite lists of rational intervals. The characterization is infinite, and it gives no terminating decision procedure. We also prove global convergence for a at least 1 and eta at most (2b-1)/b^2, exclude orbits of period two up to U(b), and give explicit steps for bounded classes. Whether every step up to U(b) works at other elasticities, for example at b=2, is open. Not yet peer reviewed.

## Contents

- `paper/`: the text (`decentralized_market_convergence_ces.pdf`) and its source.
- `replication/`: exact witnesses of the period-four orbits, the checks of Theorem 1, and the interval test of Theorem 2. See its README.
- `step_sizes/`: numerical tests and symbolic checks for the other results. See its README.
- `SHA256SUMS`: checksums of all files.

## The shortest check

```
cd replication
python3 replay.py
```

This needs only Python 3.10 or later. It verifies three complete economies and their four price vectors in exact arithmetic.

To rebuild the PDF, run `pdflatex` three times on `paper/decentralized_market_convergence_ces.tex`.

## What is checked exactly and what is not

Three complete economies, the 101 matrix checks of Lemma 3 and the constants of Section 4.7 are checked with integers and fractions. Symbolic identities in the proofs of Proposition 3 and Theorem 10 are checked with SymPy. The other programs give tests and floating-point evidence. All theorems other than Theorem 1 rest on written proofs. No proof has been formally verified. The characterization in Theorem 2 is an infinite test, and no finite run decides it.

## How this work was carried out

The modeling work in this text was carried out by the author with the use of two AI systems, Astra 6.3 (OpenAI) and Claude Fable 5.2 (Anthropic), along with his own AI modeling tool, Economic Modeling Studio ("The Studio"), https://github.com/tatashbar/Economic-Modeling-Studio, under the author's direction and step-by-step guidance. The author chose the problem, directed the work at each stage, decided which results to pursue and set the standards of verification. Under that direction the results, their proofs, the programs and the first version of the text were obtained with Astra. Separate checks were then made with Claude Fable 5.2. They went through the proofs in separate readings, one for each part of the text, and reran the programs. The author has read the statements of the results and followed the overall structure of the proofs, but has not checked every argument line by line. The line-by-line verification was delegated to a second AI system, Claude Fable 5.2, which checked the arguments in separate readings and corrected them where needed. The author is responsible for the content and for any errors. The results have not yet been peer reviewed.

See the section of that name in the text for the checks that were made and the corrections that followed.

The views expressed in this text are those of the author and do not necessarily represent the views of the IMF, its Executive Board, or IMF management.

## Licence

Text, certificate files and saved outputs: CC BY 4.0. Programs: MIT. See `LICENSE`.

## How to cite

Atashbar, T. (2026). *Necessary and Sufficient Conditions for Decentralized Market Convergence. An Infinite Characterization and Exact Counterexamples in CES Exchange Economies.* Version 1.0, 23 December 2026. https://doi.org/10.5281/zenodo.25549768 (all versions); https://github.com/tatashbar/decentralized-market-convergence-ces. See `CITATION.cff`.
