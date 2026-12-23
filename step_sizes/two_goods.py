"""Checks for Section 7.3 (two goods: no 2-cycles, hence global convergence).

  A  symbolic verification of every algebraic identity used in the proof of Proposition 3
  B  brute-force numerical test of Proposition 3 (the key inequality) at eta = eta*(b)
  C  economy-level test of its consequence:  F(p) > p  =>  F(F(p)) > p   (and the mirror statement)
  D  EVIDENCE ONLY for n = 3: linear programme over all consumer types; a 2-cycle of F_eta through (p,q)
     exists in some (closure) economy iff 1/eta <= s_max(p,q); we report sup s_max against 1/eta*.
"""
import sys, itertools
import numpy as np
import sympy as sp
from scipy.optimize import linprog, minimize
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
def eta_star(b): return 1.0 if b <= 1.5 else 8 * (b - 1) / (2 * b - 1) ** 2
def header(s): print("\n" + "=" * 100 + "\n" + s + "\n" + "=" * 100, flush=True)

# ---------------------------------------------------------------------------------------------- A
header("A. Symbolic identities (each line must print 0 or True)")
g, rho, th, E = sp.symbols('g rho theta E', positive=True)
p = g / (rho + g); q = g * rho / (1 + g * rho)                    # parametrisation: R = q(1-p)/(p(1-q)) = rho^2
print(" R - rho^2                          :", sp.simplify(q * (1 - p) / (p * (1 - q)) - rho ** 2))
d = sp.simplify(q - p)
B2 = (sp.sqrt(p * q) + sp.sqrt((1 - p) * (1 - q))) ** 2
print(" B^2 - (1 - d (rho-1)/(rho+1))      :", sp.simplify(B2 - (1 - d * (rho - 1) / (rho + 1))))
X = p + th * d; Y = q - th * d; eps = E - 1; Th = 2 * th - 1
G = E * B2 - (1 + eps * (1 - X)) * (1 + eps * Y)
a = rho / (rho ** 2 - 1); u = g / (1 + g * rho); w = 1 / (rho + g)
h = (rho / a) * (a - th * u) * (a - th * w)
print(" (1-X) Y - d h                      :", sp.simplify((1 - X) * Y - d * h))
print(" G - d[-(1+eps)t + eps Theta - eps^2 h]:", sp.simplify(G - d * (-(1 + eps) * (rho - 1) / (rho + 1) + eps * Th - eps ** 2 * h)))
z = sp.symbols('z', positive=True)
hz = (rho / a) * (a ** 2 - th * (a * (z + 2 * rho) - th) / (rho * z + 1 + rho ** 2))        # h as a function of z = g + 1/g
print(" h(g) - h(z = g + 1/g)              :", sp.simplify(h - hz.subs(z, g + 1 / g)))
print(" dh/dz (must be <= 0 for theta >= 1) :", sp.factor(sp.simplify(sp.diff(hz, z))))
h1 = sp.simplify(h.subs(g, 1))
print(" h(g=1) - (rho - theta(rho-1))^2/(rho^2-1):", sp.simplify(h1 - (rho - th * (rho - 1)) ** 2 / (rho ** 2 - 1)))
mu, kap = sp.symbols('mu kappa', positive=True)
Theta = (kap ** 2 + 1) / (2 * kap)
Psi = sp.cosh(mu) * sp.cosh(kap * mu) - Theta * sp.sinh(mu) * sp.sinh(kap * mu)
dPsi = (kap ** 2 - 1) / 2 * (sp.cosh(mu) * sp.sinh(kap * mu) / kap - sp.sinh(mu) * sp.cosh(kap * mu))
print(" Psi'(mu) - claimed formula         :", sp.simplify(sp.diff(Psi, mu) - dPsi))
# G at g = 1 in terms of Psi:  G = E B^2 - (1 + eps Y1)^2,  sqrt(E) = exp(kappa mu), rho = exp(2 mu)
rr = sp.exp(2 * mu); EE = sp.exp(2 * kap * mu); thk = (kap + 1) ** 2 / (4 * kap)          # theta = 1/eta* with kappa = 2c
Y1 = (rr - thk * (rr - 1)) / (rr + 1)
lhs = sp.exp(kap * mu) / sp.cosh(mu) - (1 + (EE - 1) * Y1)                                 # sqrt(E) B1 - (1 + eps Y1)
print(" [sqrt(E)B1-(1+eps Y1)] - e^{k mu}(1-Psi)/cosh(mu):", sp.simplify((lhs - sp.exp(kap * mu) * (1 - Psi) / sp.cosh(mu)).rewrite(sp.exp)))
print(" 2 theta - 1 - Theta (theta = 1/eta*, kappa = 2c) :", sp.simplify(2 * thk - 1 - Theta))

# ---------------------------------------------------------------------------------------------- B
header("B. Proposition 1, brute force: min over (p,q,x1) of  q lo(x1) + (1-q) lo(x2) - Y  at eta = eta*(b)")
print("     b     eta*      samples (feasible)    min of [phi - Y]/(q-p)")
for b in [0.6, 1.0, 1.2, 1.5, 1.6, 2.0, 3.0, 6.0, 15.0]:
    c = max(b - 1, 0.0); eta = eta_star(b); N = 400000
    lp_ = rng.normal(0, rng.choice([0.5, 2, 5], N)); dl = np.abs(rng.normal(0, rng.choice([0.05, 0.5, 3], N))) + 1e-4
    pp = 1 / (1 + np.exp(-lp_)); qq = 1 / (1 + np.exp(-(lp_ + dl)))
    Xv = pp + (qq - pp) / eta; Yv = qq - (qq - pp) / eta
    x1lo = np.maximum(0, (Xv - (1 - pp)) / pp); x1hi = np.minimum(1, Xv / pp)
    ok = (Xv <= 1) & (x1hi >= x1lo)
    x1 = x1lo + (x1hi - x1lo) * rng.beta(0.5, 0.5, N); x2 = np.clip((Xv - pp * x1) / (1 - pp), 0, 1)
    Ev = np.exp(c * dl)
    lo = lambda x: x / (x + (1 - x) * Ev)
    val = (qq * lo(x1) + (1 - qq) * lo(x2) - Yv) / (qq - pp)
    print(f"   {b:5.2f}  {eta:7.5f}   {int(ok.sum()):8d}              {val[ok].min():.3e}")

# ---------------------------------------------------------------------------------------------- C
header("C. Random two-good economies at eta = eta*(b):  sign[F(F(p)) - p] = sign[F(p) - p]  on a logit grid?")
L = np.linspace(-40, 40, 4001)
def sg(x):
    e = np.exp(-np.abs(x)); return np.where(x >= 0, 1 / (1 + e), e / (1 + e))
def Flogit(l, W, A, sig, eta):
    p1, p2 = sg(l), sg(-l); y1, y2 = (1 - eta) * p1, (1 - eta) * p2
    for h in range(len(sig)):
        dd = np.log(A[h, 0] / A[h, 1]) + (1 - sig[h]) * l
        m = W[h, 0] * p1 + W[h, 1] * p2
        y1 = y1 + eta * m * sg(dd); y2 = y2 + eta * m * sg(-dd)
    return np.log(y1) - np.log(y2)
print("     a     b     eta       economies   violations")
for a_, b_ in [(0.5, 1.5), (0.2, 1.5), (1.0, 1.5), (0.5, 2.0), (0.5, 5.0), (1.0, 1.6)]:
    eta = eta_star(b_) if (a_, b_) != (1.0, 1.6) else 1.0
    bad = 0; Nn = 3000
    for _ in range(Nn):
        H = int(rng.integers(1, 5))
        A = rng.dirichlet(np.ones(2) * rng.choice([0.05, 0.3, 1.0, 5.0]), size=H); A = np.maximum(A, 1e-6); A /= A.sum(1, keepdims=True)
        W = rng.dirichlet(np.ones(H) * rng.choice([0.05, 0.3, 1.0, 5.0]), size=2).T; W = np.maximum(W, 1e-6); W /= W.sum(0, keepdims=True)
        sig = [np.full(H, a_), np.full(H, b_), rng.choice([a_, b_], H), rng.uniform(a_, b_, H)][int(rng.integers(4))]
        f = Flogit(L, W, A, sig, eta); f2 = Flogit(f, W, A, sig, eta)
        s1 = f - L; s2 = f2 - L
        mask = (np.abs(s1) > 1e-7) & (np.abs(s2) > 1e-9)
        bad += bool(np.any(np.sign(s1[mask]) != np.sign(s2[mask])))
    print(f"   {a_:4.2f}  {b_:4.2f}  {eta:7.5f}     {Nn:5d}       {bad}" + ("   (eta > eta*: violations expected)" if (a_, b_) == (1.0, 1.6) else ""), flush=True)

# ---------------------------------------------------------------------------------------------- D
header("D. EVIDENCE ONLY (n = 2 check and n = 3): sup over pairs (p,q) of s_max(p,q), to compare with 1/eta*(b)")
def tgrid(n, N):
    return np.array([np.array(cc) / N for cc in itertools.product(range(N + 1), repeat=n) if sum(cc) == N])
def smax(pv, qv, sigs, U):
    n = len(pv); r = qv / pv
    Uall = np.vstack([U for _ in sigs]); Vall = np.vstack([(U * r[None, :] ** (1 - s_)) / (U * r[None, :] ** (1 - s_)).sum(1, keepdims=True) for s_ in sigs])
    K = len(Uall); nv = n * K + 1; Aeq = []; beq = []
    for k in range(n):
        row = np.zeros(nv); row[k * K:(k + 1) * K] = 1; Aeq.append(row); beq.append(1.0)
    for j in range(n - 1):
        row = np.zeros(nv)
        for k in range(n): row[k * K:(k + 1) * K] = pv[k] * Uall[:, j]
        row[-1] = -(qv[j] - pv[j]); Aeq.append(row); beq.append(pv[j])
        row = np.zeros(nv)
        for k in range(n): row[k * K:(k + 1) * K] = qv[k] * Vall[:, j]
        row[-1] = -(pv[j] - qv[j]); Aeq.append(row); beq.append(qv[j])
    cvec = np.zeros(nv); cvec[-1] = -1
    res = linprog(cvec, A_eq=np.array(Aeq), b_eq=np.array(beq), bounds=[(0, None)] * (n * K) + [(0, 50)], method='highs')
    return res.x[-1] if res.status == 0 else np.nan
print("   n    a     b     1/eta*    largest s_max found   (pairs tried, 6 refined by Nelder-Mead)")
for n, N in [(2, 60), (3, 12)]:
    U = tgrid(n, N)
    for (a_, b_) in [(0.5, 1.5), (1.0, 1.5), (0.5, 1.0), (1.0, 2.0), (0.5, 3.0)]:
        sigs = sorted(set([a_, b_, min(max(1.0, a_), b_)])); best = -np.inf
        def f(zv):
            pv = np.exp(zv[:n] - zv[:n].max()); pv /= pv.sum(); qv = np.exp(zv[n:] - zv[n:].max()); qv /= qv.sum()
            if np.abs(pv - qv).max() < 1e-3: return 0.0
            s_ = smax(pv, qv, sigs, U); return -s_ if np.isfinite(s_) else 0.0
        ntry = 30
        for trial in range(ntry):
            z0 = rng.normal(0, rng.choice([0.3, 1.5, 4]), 2 * n); v0 = -f(z0)
            if trial < 6:
                r_ = minimize(f, z0, method='Nelder-Mead', options={'maxiter': 120, 'xatol': 1e-3, 'fatol': 1e-6}); v0 = -r_.fun
            best = max(best, v0)
        print(f"   {n}   {a_:4.2f}  {b_:4.2f}   {1/eta_star(b_):7.5f}      {best:7.5f}                ({ntry})", flush=True)
print("\nDone.")
