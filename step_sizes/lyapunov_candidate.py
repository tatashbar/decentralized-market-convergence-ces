"""Checks for Section 8 (quadratic Lyapunov form of Theorem 10, and the nonlinear candidate W).

  A  symbolic: the 2x2 certificate behind Theorem 10 (rigorous part)
  B  linear level, heterogeneous sigma_h: the Hessian form of W is non-increasing     (numerical)
  C  the candidate W along F_eta from random states: no increase found                (numerical)
  D  adversarial maximisation of W(F(p))/W(p): no increase found                      (numerical)
  E  beyond 3/2: how far Phi = sum_h m_h log(1/M_h) stays monotone                    (numerical)
  F  STRESS TEST that breaks W: nearly-permutation economies, far from equilibrium    (numerical)
Conclusion of C-F: W is not a global Lyapunov function on the whole range; see Section 8.3 of the text.

Economies are generated directly from equilibrium data (m, S, Om):
  m[h] equilibrium incomes, S[h,j] equilibrium expenditure shares, Om[h,j] endowment-value shares,
  with  sum_h m_h S[h,:] = sum_h m_h Om[h,:] = p*.   In relative prices r = p/p*:
  F_eta(r)_j = (1-eta) r_j + eta * sum_h lam[h,j] * (Om r)_h * r_j^(1-sig_h) / (S r^(1-sig_h))_h .
"""
import sys, warnings
import numpy as np
from scipy.optimize import minimize
warnings.filterwarnings("ignore")
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)


def sinkhorn(K, r, c, it=20000):
    u = np.ones_like(r); v = np.ones_like(c)
    for i in range(it):
        u = r / (K @ v); v = c / (K.T @ u)
        if i % 50 == 0 and np.abs(u * (K @ v) - r).max() < 1e-13: break
    return u[:, None] * K * v[None, :]

def sample(H, n):
    S = rng.gamma(rng.choice([0.03, 0.1, 0.3, 1.0, 3.0]), size=(H, n)) + 1e-8; S /= S.sum(1, keepdims=True)
    m = rng.dirichlet(np.ones(H) * rng.choice([0.3, 1, 5])); p = m @ S
    Pi = sinkhorn(rng.gamma(rng.choice([0.03, 0.1, 0.3, 1.0, 3.0]), size=(H, n)) + 1e-5, m, p)
    return m, S, Pi / Pi.sum(1, keepdims=True)

def barrier(A, th):                      # the 4-good economy of Section 8.2, perturbed to positive weights
    S = np.array([[(1 + A) / 2, 0, (1 - A) / 2, 0], [0, (1 - A) / 2, 0, (1 + A) / 2]])
    w = np.array([[1, 1, 0, 0], [0, 0, 1, 1.0]])
    S = (1 - th) * S + th / 4; w = (1 - th) * w + th / 2
    ev, vec = np.linalg.eig(S.T @ w); p = np.real(vec[:, np.argmax(ev.real)]); p /= p.sum()
    m = w @ p
    return m, S, w * p[None, :] / m[:, None]

def sym2(mu, delta):                     # the two-good family of Section 6.1
    x = (1 - mu) / 2
    return np.array([.5, .5]), np.array([[1 - x, x], [x, 1 - x]]), np.array([[1 - delta, delta], [delta, 1 - delta]])

def economy(k):
    if k % 5 == 0: return barrier(rng.uniform(0.05, 0.99), 10 ** rng.uniform(-4, -1))
    if k % 5 == 1: return sym2(rng.uniform(-0.99, 0.99), 10 ** rng.uniform(-4, -0.5))
    return sample(int(rng.integers(1, 6)), int(rng.integers(2, 8)))

def step(r, m, S, Om, sig, eta):
    p = m @ S; lam = (m[:, None] * S) / p[None, :]; b = Om @ r; out = (1 - eta) * r
    for h in range(len(m)):
        x = r ** (1 - sig[h]); out = out + eta * lam[h] * b[h] * x / (S[h] @ x)
    return out

def W(r, m, S, sig):
    """W = KL(p*||p) + sum_h m_h | log M_h - E_{s_h} log r |,  M_h = CES price index relative to equilibrium."""
    lr = np.log(r); tot = 0.0
    for h in range(len(m)):
        q = 1 - sig[h]; g = S[h] @ lr
        logM = g if abs(q) < 1e-12 else np.log(S[h] @ r ** q) / q
        tot += m[h] * (-g + abs(logM - g))
    return tot

def sig_draw(H, lo=0.5, hi=1.5):
    return [np.full(H, lo), np.full(H, hi), rng.choice([lo, hi], H), rng.uniform(lo, hi, H)][int(rng.integers(4))]

def header(s): print("\n" + "=" * 96 + "\n" + s + "\n" + "=" * 96, flush=True)

# ------------------------------------------------------------------------------------------- A
header("A. Symbolic certificate for Theorem 5 (common sigma = 1 +- c, eta = 1, gamma = c/(1+c))")
import sympy as sp
c, k = sp.symbols('c kappa', positive=True)
for sgn in (1, -1):
    cc = sgn * c; sigma = 1 + cc; al = 1 - sigma; gam = c / (1 + c)
    theta = 1 - (1 - gam) / (sigma * (2 - sigma))
    A = (1 - al ** 2) * (theta / k - gam) - (1 - gam * k) * (2 * al * cc + k * cc ** 2)
    B = (1 - al ** 2) * (1 - theta) - k * (1 - gam * k)
    C = -(1 - gam * k) * (al + k * cc)
    print(f" sigma = 1 {'+' if sgn > 0 else '-'} c:")
    print("   theta      =", sp.factor(theta))
    print("   A_kappa    =", sp.factor(sp.simplify(A)))
    print("   B_kappa    =", sp.factor(sp.simplify(B)))
    print("   A B - C^2  =", sp.factor(sp.simplify(A * B - C ** 2)))
print(" -> A, B >= 0 and A B - C^2 >= 0 on 0 < kappa <= 1 exactly when c <= 1/2 (last bracket at kappa = 1 is 1 - 2c).")

# ------------------------------------------------------------------------------------------- B
header("B. Linear level, heterogeneous sigma_h in [1/2,3/2]:  G = I + sum_h |sigma_h-1| (L_h - Q_h),  M'GM <= G ?")
bad = tot = 0; mx = -np.inf
for t in range(3000):
    m, S, Om = economy(t); H, n = S.shape; p = m @ S; sig = sig_draw(H)
    X = (np.sqrt(m)[None, :] * S.T) / np.sqrt(p)[:, None]; Oh = (np.sqrt(m)[:, None] * Om) / np.sqrt(p)[None, :]
    lam = (m[None, :] * S.T) / p[:, None]; J = X @ Oh; G = np.eye(n)
    for h in range(H):
        Vh = np.diag(lam[:, h]) - np.outer(X[:, h], X[:, h]); J -= (sig[h] - 1) * Vh; G += abs(sig[h] - 1) * Vh
    u = np.sqrt(p); E = np.linalg.svd(np.eye(n) - np.outer(u, u))[0][:, : n - 1]
    for eta in (1.0, 0.6):
        M = (1 - eta) * np.eye(n) + eta * J; Dm = E.T @ (G - M.T @ G @ M) @ E
        ev = np.linalg.eigvalsh((Dm + Dm.T) / 2)[0]; tot += 1; mx = max(mx, -ev); bad += ev < -1e-9
print(f" {tot} cases: violations {bad}; largest value of lambda_max(M'GM - G) = {mx:.2e}  (negative = strict decrease)")

# ------------------------------------------------------------------------------------------- C
header("C. One-step change of W along F_eta from random (including extreme) prices")
ecos = [economy(t) for t in range(2500)]
print("   elasticities                eta     steps   increases of W")
for eta in (1.0, 0.7, 0.3):
    for label, draw in [("sigma = 0.5", lambda H: np.full(H, 0.5)), ("sigma = 1.5", lambda H: np.full(H, 1.5)),
                        ("sigma_h in {0.5, 1.5}", lambda H: rng.choice([0.5, 1.5], H)), ("sigma_h ~ U[0.5, 1.5]", lambda H: rng.uniform(0.5, 1.5, H))]:
        v = cnt = 0
        for (m, S, Om) in ecos:
            H, n = S.shape; p = m @ S; sig = draw(H)
            for rep in range(3):
                r = np.exp(rng.normal(0, rng.choice([0.01, 0.1, 0.5, 2, 5]), n)); r /= p @ r
                for it in range(3):
                    r2 = step(r, m, S, Om, sig, eta); cnt += 1
                    w0, w1 = W(r, m, S, sig), W(r2, m, S, sig)
                    v += (w0 > 1e-9) and (w1 > w0 * (1 + 1e-7)); r = r2
        print(f"   {label:24s}  {eta:4.1f}   {cnt:6d}   {v}", flush=True)
for label, s0 in [("sigma = 0.45  (OUTSIDE)", 0.45), ("sigma = 1.60  (OUTSIDE)", 1.60)]:
    v = cnt = 0
    for (m, S, Om) in ecos:
        H, n = S.shape; p = m @ S; sig = np.full(H, s0)
        for rep in range(3):
            r = np.exp(rng.normal(0, rng.choice([0.01, 0.1, 0.5, 2, 5]), n)); r /= p @ r
            r2 = step(r, m, S, Om, sig, 1.0); cnt += 1
            w0, w1 = W(r, m, S, sig), W(r2, m, S, sig); v += (w0 > 1e-9) and (w1 > w0 * (1 + 1e-7))
    print(f"   {label:24s}  {1.0:4.1f}   {cnt:6d}   {v}", flush=True)

# ------------------------------------------------------------------------------------------- D
header("D. Adversarial search, maximise W(F_eta(p))/W(p) - 1 over p (Nelder-Mead in log prices)")
nopt = nviol = 0; worst = -np.inf
for t in range(400):
    m, S, Om = economy(t) if t % 5 < 2 else sample(int(rng.integers(2, 5)), int(rng.integers(2, 6)))
    H, n = S.shape; p = m @ S; sig = sig_draw(H); eta = rng.choice([1.0, 1.0, 0.8, 0.5])
    def vals(lr):
        r = np.exp(np.clip(lr, -30, 30)); r = r / (p @ r)
        return W(r, m, S, sig), W(step(r, m, S, Om, sig, eta), m, S, sig)
    def neg(lr):
        w0, w1 = vals(lr); return -(w1 - w0) / (w0 + 1e-6)
    for st in range(3):
        res = minimize(neg, rng.normal(0, rng.choice([0.05, 1, 4]), n), method='Nelder-Mead', options={'maxiter': 2500, 'xatol': 1e-10, 'fatol': 1e-14})
        w0, w1 = vals(res.x); nopt += 1
        if w0 > 1e-9:
            worst = max(worst, w1 / w0 - 1); nviol += w1 > w0 * (1 + 1e-7)
print(f" {nopt} optimisations: increases found {nviol}; largest W(F(p))/W(p) - 1 found = {worst:.3e}")

# ------------------------------------------------------------------------------------------- E
header("E. Beyond 3/2 (common sigma): is Phi = sum_h m_h log(1/M_h) still monotone?  eta* = 8(s-1)/(2s-1)^2")
print("   sigma    eta     1/sigma   eta*     samples   increases of Phi")
for s0, etas in [(2.0, [0.5, 0.8, 0.8889]), (3.0, [0.3333, 0.4, 0.5556, 0.64]), (5.0, [0.2, 0.25, 0.3, 0.3951])]:
    for eta in etas:
        v = cnt = 0
        for (m, S, Om) in ecos:
            H, n = S.shape; p = m @ S; sig = np.full(H, s0)
            for rep in range(3):
                r = np.exp(rng.normal(0, rng.choice([0.01, 0.1, 0.5, 2, 5]), n)); r /= p @ r
                r2 = step(r, m, S, Om, sig, eta); cnt += 1
                w0, w1 = W(r, m, S, sig), W(r2, m, S, sig); v += (w0 > 1e-9) and (w1 > w0 * (1 + 1e-7))
        print(f"   {s0:4.1f}   {eta:6.4f}   {1/s0:6.4f}   {8*(s0-1)/(2*s0-1)**2:6.4f}   {cnt:6d}    {v}", flush=True)

# ------------------------------------------------------------------------------------------- F
header("F. STRESS TEST: nearly-permutation economies (each consumer owns ~one good and buys ~one good), extreme prices")
def near_perm():
    k = int(rng.integers(3))
    if k == 0: return sym2(rng.choice([-1, 1]) * (1 - 10 ** rng.uniform(-4, -0.3)), 10 ** rng.uniform(-6, -0.5))
    if k == 1: return barrier(rng.uniform(0.05, 0.9999), 10 ** rng.uniform(-6, -1))
    n = int(rng.integers(2, 5)); e1 = 10 ** rng.uniform(-5, -0.5); e2 = 10 ** rng.uniform(-6, -0.5)
    S = np.eye(n)[rng.permutation(n)] * (1 - e1) + e1 * rng.dirichlet(np.ones(n), n); S /= S.sum(1, keepdims=True)
    Wm = np.eye(n) * (1 - e2) + e2 / n
    ev, vec = np.linalg.eig(S.T @ Wm); p = np.real(vec[:, np.argmax(ev.real)]); p /= p.sum()
    m = Wm @ p
    return m, S, Wm * p[None, :] / m[:, None]
stress = [near_perm() for _ in range(6000)]
print("   elasticities            eta     steps   increases of W   largest W(F(p))/W(p) - 1")
for label, draw, etas in [("sigma = 1.25", lambda H: np.full(H, 1.25), [1.0]), ("sigma = 1.45", lambda H: np.full(H, 1.45), [1.0]),
                          ("sigma = 1.48", lambda H: np.full(H, 1.48), [1.0]), ("sigma = 1.50", lambda H: np.full(H, 1.5), [1.0, 0.8]),
                          ("sigma = 0.75", lambda H: np.full(H, 0.75), [1.0, 0.5]), ("sigma = 0.60", lambda H: np.full(H, 0.6), [1.0, 0.5]),
                          ("sigma = 0.50", lambda H: np.full(H, 0.5), [1.0, 0.5]),
                          ("sigma_h in {1, 1.5}", lambda H: rng.choice([1.0, 1.5], H), [1.0, 0.8]),
                          ("sigma_h in {0.5, 1.5}", lambda H: rng.choice([0.5, 1.5], H), [1.0, 0.5])]:
    for eta in etas:
        v = cnt = 0; worst = -np.inf
        for (m, S, Om) in stress:
            H, n = S.shape; p = m @ S; sig = draw(H)
            for rep in range(3):
                r = np.exp(rng.normal(0, rng.choice([0.1, 1, 3, 6]), n)); r /= p @ r
                for it in range(3):
                    r2 = step(r, m, S, Om, sig, eta); cnt += 1
                    w0, w1 = W(r, m, S, sig), W(r2, m, S, sig)
                    if w0 > 1e-9:
                        worst = max(worst, w1 / w0 - 1); v += w1 > w0 * (1 + 1e-7)
                    r = r2
        print(f"   {label:22s}  {eta:4.1f}   {cnt:6d}   {v:6d}           {worst:10.2e}", flush=True)
print("\nDone.")
