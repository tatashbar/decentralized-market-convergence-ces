"""Core routines for the simultaneous price-update map in CES exchange economies.

Economy: H consumers, n goods, unit supply of every good.
  W[h,j]  endowments   (every column sums to 1, all entries > 0)
  A[h,j]  CES weights  (every row sums to 1, all entries > 0)
  sig[h]  elasticities of substitution
On the simplex sum_j p_j = 1 (which the update preserves):
  s[h,j] = A[h,j] p_j^(1-sig_h) / sum_k A[h,k] p_k^(1-sig_h)
  T_j(p) = sum_h (p.w_h) s[h,j]                 (= p_j D_j)
  F_eta(p) = (1-eta) p + eta T(p)               (= p_j [1 + eta (D_j - 1)])
"""
import numpy as np


def shares(p, A, sig):
    X = np.log(A) + (1.0 - sig)[:, None] * np.log(p)[None, :]
    X -= X.max(axis=1, keepdims=True)
    E = np.exp(X)
    return E / E.sum(axis=1, keepdims=True)


def T(p, W, A, sig):
    return (W @ p) @ shares(p, A, sig)


def F(p, W, A, sig, eta):
    return (1.0 - eta) * p + eta * T(p, W, A, sig)


def jac_T(p, W, A, sig):
    """Jacobian dT_j/dp_k."""
    s = shares(p, A, sig)
    m = W @ p
    J = s.T @ W
    for h in range(len(sig)):
        J += (1.0 - sig[h]) * m[h] * (np.diag(s[h]) - np.outer(s[h], s[h])) / p[None, :]
    return J


def tangent_eigs(p, W, A, sig):
    """Eigenvalues of DT(p) restricted to the tangent space {sum dp = 0}."""
    n = len(p)
    B = np.linalg.qr(np.eye(n) - np.ones((n, n)) / n)[0][:, : n - 1]
    return np.linalg.eigvals(B.T @ jac_T(p, W, A, sig) @ B)


def equilibrium(W, A, sig, tol=1e-15, maxit=400000):
    """Equilibrium by a heavily damped iteration followed by Newton polishing on the simplex
    (used only for economies with sigma_h >= 1/2, where the equilibrium is unique)."""
    n = W.shape[1]
    p = np.ones(n) / n
    eta = 0.3 / max(1.0, float(np.max(sig)))
    for _ in range(maxit):
        q = F(p, W, A, sig, eta)
        done = np.abs(q / p - 1).max() < 1e-13
        p = q
        if done:
            break
    for _ in range(30):                      # Newton on  T(p) - p = 0,  sum p = 1
        g = T(p, W, A, sig) - p
        M = np.vstack([jac_T(p, W, A, sig) - np.eye(n), np.ones((1, n))])
        dp = np.linalg.lstsq(M, np.concatenate([-g, [1.0 - p.sum()]]), rcond=None)[0]
        if not np.all(p + dp > 0):
            break
        p = p + dp
        if np.abs(dp / p).max() < 1e-15:
            break
    return p


def eta_star(b):
    """Threshold step size: 1 for b <= 3/2, 8(b-1)/(2b-1)^2 for b > 3/2."""
    return 1.0 if b <= 1.5 else 8.0 * (b - 1.0) / (2.0 * b - 1.0) ** 2


def rho(b):
    """-inf of the real parts of the tangent eigenvalues of DT at equilibrium over the class."""
    return 1.0 if b <= 1.5 else (b - 1.0) + 1.0 / (4.0 * (b - 1.0))


def random_economy(rng, H, n, a, b, floor=1e-12):
    A = rng.dirichlet(np.ones(n) * rng.choice([0.05, 0.3, 1.0, 5.0]), size=H)
    A = np.maximum(A, floor); A /= A.sum(axis=1, keepdims=True)
    W = rng.dirichlet(np.ones(H) * rng.choice([0.05, 0.3, 1.0, 5.0]), size=n).T
    W = np.maximum(W, floor); W /= W.sum(axis=0, keepdims=True)
    mode = rng.integers(4)
    if mode == 0:
        sig = np.full(H, float(b))
    elif mode == 1:
        sig = np.full(H, float(a))
    elif mode == 2:
        sig = rng.choice([float(a), float(b)], size=H)
    else:
        sig = rng.uniform(a, b, size=H)
    return W, A, sig


def symmetric_economy(sigma, mu, delta):
    """Two goods, two consumers:  w_1=(1-delta,delta), alpha_1=(1-x,x), mirror image for consumer 2,
    x=(1-mu)/2.  p*=(1/2,1/2) is an equilibrium and the tangent eigenvalue of DT(p*) is
    (1-sigma)(1-mu^2) + mu(1-2 delta)."""
    x = (1.0 - mu) / 2.0
    W = np.array([[1 - delta, delta], [delta, 1 - delta]])
    A = np.array([[1 - x, x], [x, 1 - x]])
    return W, A, np.array([sigma, sigma], dtype=float)
