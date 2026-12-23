"""Replication script.  Run:  python3 replicate.py  [seed]

Sections
  1  Local spectrum: Lemma 7 / Theorem 4 bounds on random economies (numerical check of a proved statement)
  2  Counterexample A (a < 1/2): three equilibria              (numerical illustration of Theorem 3(a))
  3  Counterexample B (b > 3/2, eta > eta*): repelling equilibrium, persistent oscillation  (Theorem 3(b))
  4  Theorem 6(b) (a >= 1, eta <= 1/b): min_j p_j/p*_j is non-decreasing along orbits
  5  Barrier: the Fisher / chi-square norm at p* is expanded although the spectral radius is < 1
  6  NUMERICAL TEST of Theorem 5: exhaustive 2-cycle scan with two goods
  7  NUMERICAL EXPLORATION (not proof): long simulations with n >= 3 goods
Sections 6-7 prove nothing. Section 7 did not find the failures that Theorem 1 establishes.
"""
import sys
import numpy as np
from ces_core import *

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
rng = np.random.default_rng(seed)
np.set_printoptions(precision=6, linewidth=160)


def header(s):
    print("\n" + "=" * 100 + "\n" + s + "\n" + "=" * 100, flush=True)


# ---------------------------------------------------------------------------------------------- 1
header("1. Local spectrum at equilibrium (checks Lemma 3 and Theorem 2 on random economies)")
print("   a     b    eta*     min Re z   (bound -rho)   max Re z (<1)   max |1-eta*+eta* z| (<1)")
for a, b in [(0.5, 0.5), (0.5, 1.0), (0.5, 1.5), (1.0, 2.0), (0.5, 3.0), (2.0, 5.0), (0.7, 12.0)]:
    lo, hi, worst, es = 9.0, -9.0, 0.0, eta_star(b)
    for _ in range(1200):
        H, n = int(rng.integers(1, 5)), int(rng.integers(2, 6))
        W, A, sig = random_economy(rng, H, n, a, b, floor=1e-6)
        p = equilibrium(W, A, sig)
        if np.abs(T(p, W, A, sig) - p).max() > 1e-11:
            continue
        ev = tangent_eigs(p, W, A, sig)
        lo, hi = min(lo, ev.real.min()), max(hi, ev.real.max())
        worst = max(worst, np.abs(1 - es + es * ev).max())
    print(f" {a:4.2f} {b:5.2f}  {es:6.4f}   {lo:9.5f}   ({-rho(b):9.5f})   {hi:9.6f}      {worst:9.6f}")

# ---------------------------------------------------------------------------------------------- 2
header("2. Counterexample A: a < 1/2  ->  three equilibria (so no step size works)")
for a in [0.05, 0.25, 0.4, 0.49]:
    mu = 1.0 / (2.0 * (1.0 - a))
    z0 = (1 - a) + 1.0 / (4 * (1 - a))
    delta = min(0.25, (z0 - 1.0) / (4.0 * mu))          # any 0 < delta < (z0-1)/(2 mu) works
    W, A, sig = symmetric_economy(a, mu, delta)
    phi = lambda q: T(np.array([q, 1 - q]), W, A, sig)[0] - q
    z = tangent_eigs(np.array([.5, .5]), W, A, sig)[0].real
    # phi(1/2)=0, phi'(1/2)=z-1>0, phi<0 near 1  -> root in (1/2,1) by bisection
    lo_, hi_ = 0.5 + 1e-6, 1 - 1e-13
    assert phi(lo_) > 0 and phi(hi_) < 0
    for _ in range(200):
        mid = 0.5 * (lo_ + hi_)
        if phi(mid) > 0: lo_ = mid
        else: hi_ = mid
    print(f" a={a:4.2f}: mu={mu:.4f} delta={delta:.5f} tangent eigenvalue z={z:.5f} (>1);"
          f" equilibria p1 = {1-lo_:.10f}, 0.5, {lo_:.10f};  residual {abs(phi(lo_)):.1e}")

# ---------------------------------------------------------------------------------------------- 3
header("3. Counterexample B: b > 3/2 and eta > eta*(b)  ->  repelling unique equilibrium")
for b, fac in [(1.6, 1.002), (2.0, 1.01), (2.0, 1.10), (4.0, 1.01), (10.0, 1.01)]:
    es = eta_star(b); eta = min(1.0, fac * es)
    mu = -1.0 / (2.0 * (b - 1.0))
    dmax = ((2 * b - 1) ** 2 - 8 * (b - 1) / eta) / 4.0
    delta = min(0.25, dmax / 2.0)
    W, A, sig = symmetric_economy(b, mu, delta)
    z = tangent_eigs(np.array([.5, .5]), W, A, sig)[0].real
    mult = 1 - eta + eta * z
    p = np.array([0.5 + 1e-9, 0.5 - 1e-9])
    for _ in range(200000):
        p = F(p, W, A, sig, eta)
    q = F(p, W, A, sig, eta); q2 = F(q, W, A, sig, eta)
    print(f" b={b:5.2f}: eta*={es:.5f} eta={eta:.5f} delta={delta:.5f}  F'(1/2)={mult:.6f} (<-1);"
          f" orbit from 0.5+1e-9 settles on 2-cycle p1 = {p[0]:.6f} <-> {q[0]:.6f} (|F^2(p)-p|={abs(q2[0]-p[0]):.1e})")

# ---------------------------------------------------------------------------------------------- 4
header("4. Theorem 4: a >= 1 and eta <= 1/b  ->  min_j p_j/p*_j never decreases")
for a, b in [(1.0, 1.0), (1.0, 1.5), (1.0, 3.0), (2.0, 8.0)]:
    eta = 1.0 / b; viol = 0; steps = 0; maxres = 0.0
    for _ in range(300):
        H, n = int(rng.integers(1, 5)), int(rng.integers(2, 6))
        W, A, sig = random_economy(rng, H, n, a, b, floor=1e-4)
        ps = equilibrium(W, A, sig)
        p = rng.dirichlet(np.ones(n) * rng.choice([0.05, 0.5, 2.0])); p = np.maximum(p, 1e-10); p /= p.sum()
        v0 = (p / ps).min()
        for k in range(3000):
            p = F(p, W, A, sig, eta); v1 = (p / ps).min(); steps += 1
            if v1 < v0 * (1 - 1e-12): viol += 1
            v0 = v1
        maxres = max(maxres, 1 - v0)
    print(f" a={a} b={b} eta=1/b={eta:.4f}: {steps} steps, violations of monotonicity: {viol}, largest final 1 - min_j p_j/p*_j = {maxres:.1e}")

# ---------------------------------------------------------------------------------------------- 5
header("5. Barrier: chi-square (Fisher) norm at p* expands, spectral radius < 1  (4 goods, 2 consumer types)")
def barrier(sigma, Aval, theta, eta):
    s = np.array([[(1 + Aval) / 2, 0, (1 - Aval) / 2, 0], [0, (1 - Aval) / 2, 0, (1 + Aval) / 2]])
    w = np.array([[1, 1, 0, 0], [0, 0, 1, 1.0]])
    s = (1 - theta) * s + theta / 4; w = (1 - theta) * w + theta / 2
    ev, vec = np.linalg.eig(s.T @ w); p = np.real(vec[:, np.argmax(ev.real)]); p /= p.sum()
    A = s * p[None, :] ** (sigma - 1); A /= A.sum(1, keepdims=True)
    sig = np.array([sigma, sigma])
    assert np.abs(T(p, w, A, sig) - p).max() < 1e-12
    M = (1 - eta) * np.eye(4) + eta * jac_T(p, w, A, sig)
    Mh = np.diag(1 / np.sqrt(p)) @ M @ np.diag(np.sqrt(p))
    u = np.sqrt(p); Pr = np.eye(4) - np.outer(u, u)
    return np.linalg.norm(Pr @ Mh @ Pr, 2), np.abs(np.linalg.eigvals(Pr @ Mh @ Pr)).max()
for sigma, Aval, eta in [(0.5, 0.9, 1.0), (0.5, 0.97, 0.2), (0.75, 0.8, 1.0), (1.25, 0.8, 1.0), (2.0, 0.5, eta_star(2.0)), (1.0, 0.5, 1.0)]:
    nrm, sr = barrier(sigma, Aval, 1e-3, eta)
    print(f" sigma={sigma:4.2f} eta={eta:.4f}: operator norm in L2(p*) = {nrm:.5f}, spectral radius = {sr:.5f}")

# ---------------------------------------------------------------------------------------------- 6
header("6. EVIDENCE ONLY: two goods, exhaustive scan for extra fixed points / 2-cycles (logit grid)")
L = np.linspace(-60, 60, 6001)
def sg(x):
    e = np.exp(-np.abs(x)); return np.where(x >= 0, 1 / (1 + e), e / (1 + e))
def Flogit(l, W, A, sig, eta):
    p1, p2 = sg(l), sg(-l); y1, y2 = (1 - eta) * p1, (1 - eta) * p2
    for h in range(len(sig)):
        d = np.log(A[h, 0] / A[h, 1]) + (1 - sig[h]) * l
        m = W[h, 0] * p1 + W[h, 1] * p2
        y1 = y1 + eta * m * sg(d); y2 = y2 + eta * m * sg(-d)
    return np.log(y1) - np.log(y2)
def nsc(g, tol=1e-7):
    s = np.sign(np.where(np.abs(g) < tol, 0, g)); s = s[s != 0]
    return int((s[1:] != s[:-1]).sum())
print("   a     b     eta      economies   >1 fixed point   2-cycles     (inside = conjectured region)")
for a, b, eta, tag in [(0.5, 0.5, 1.0, "inside"), (0.5, 1.0, 1.0, "inside"), (0.5, 1.5, 1.0, "inside"), (1.5, 1.5, 1.0, "inside"),
                       (0.5, 2.0, eta_star(2.0), "inside"), (2.0, 2.0, eta_star(2.0), "inside"), (0.5, 6.0, eta_star(6.0), "inside"),
                       (0.5, 20.0, eta_star(20.0), "inside"),
                       (1.0, 1.6, 1.0, "OUTSIDE"), (2.0, 2.0, 0.93, "OUTSIDE")]:
    nfb = n2b = 0; N = 4000
    for _ in range(N):
        W, A, sig = random_economy(rng, int(rng.integers(1, 5)), 2, a, b, floor=1e-6)
        f = Flogit(L, W, A, sig, eta)
        nfb += nsc(f - L) != 1
        n2b += nsc(Flogit(f, W, A, sig, eta) - L) != 1
    print(f" {a:4.2f} {b:5.2f}  {eta:6.4f}   {N:6d}      {nfb:6d}        {n2b:6d}       {tag}")

# ---------------------------------------------------------------------------------------------- 7
header("7. EVIDENCE ONLY: n >= 3 goods, long simulations at the boundary step size")
def bshares(lp, lA, sig):
    X = lA + (1.0 - sig)[:, :, None] * lp[:, None, :]; X -= X.max(axis=2, keepdims=True)
    E = np.exp(X); return E / E.sum(axis=2, keepdims=True)
def bT(p, W, lA, sig):
    return np.einsum('bh,bhn->bn', np.einsum('bhn,bn->bh', W, p), bshares(np.log(p), lA, sig))
def gen(B, H, n, a, b, floor=1e-3):
    A = rng.gamma(rng.choice([0.05, 0.3, 1.0, 3.0], size=(B, 1, 1)) * np.ones((B, H, n))) + 1e-300
    A /= A.sum(axis=2, keepdims=True); A = np.maximum(A, floor); A /= A.sum(axis=2, keepdims=True)
    W = rng.gamma(rng.choice([0.05, 0.3, 1.0, 3.0], size=(B, 1, 1)) * np.ones((B, H, n))) + 1e-300
    W /= W.sum(axis=1, keepdims=True); W = np.maximum(W, floor); W /= W.sum(axis=1, keepdims=True)
    mode = rng.integers(0, 4, size=(B, 1)); u = rng.uniform(size=(B, H))
    sig = np.where(mode == 0, b, np.where(mode == 1, a, np.where(mode == 2, np.where(u < 0.5, a, b), a + (b - a) * u)))
    return W, np.log(A), sig
print("   a     b     eta    n  H   economies  not converged after 20000 steps (|D_j-1|>1e-8)   worst residual")
for a, b, eta, tag in [(0.5, 0.5, 1.0, ""), (0.5, 1.0, 1.0, ""), (0.5, 1.5, 1.0, ""), (1.5, 1.5, 1.0, ""), (0.5, 3.0, eta_star(3.0), ""),
                       (3.0, 3.0, eta_star(3.0), ""), (0.5, 8.0, eta_star(8.0), ""),
                       (3.0, 3.0, 1.08 * eta_star(3.0), "OUTSIDE"), (1.7, 1.7, 1.0, "OUTSIDE")]:
    for n, H in [(3, 3), (5, 4)]:
        B = 600
        W, lA, sig = gen(B, H, n, a, b)
        p = rng.gamma(rng.choice([0.02, 0.2, 1.0], size=(B, 1)) * np.ones((B, n))) + 1e-200
        p /= p.sum(axis=1, keepdims=True); p = np.maximum(p, 1e-12); p /= p.sum(axis=1, keepdims=True)
        for _ in range(20000):
            p = (1 - eta) * p + eta * bT(p, W, lA, sig)
        res = np.abs(bT(p, W, lA, sig) / p - 1).max(axis=1)
        print(f" {a:4.2f} {b:5.2f}  {eta:6.4f}  {n}  {H}     {B:5d}        {int((res > 1e-8).sum()):5d}"
              f"                                        {res.max():.1e}  {tag}", flush=True)
print("\nDone.")
