"""Finite, exact construction in Theorem 2 (Definition 2). Standard library, Python 3.10+.

All input endpoints for this implementation are rational. For real endpoints
the paper gives the two comparisons against rational labels. The enumerator
is exhaustive and is meant for small tests only. No orbit is iterated.
"""
import argparse
from fractions import Fraction as Q
from itertools import product
from math import prod


def compositions(total, length, minimum=0):
    """Integer vectors of a given total with a componentwise lower bound."""
    if length == 1:
        if total >= minimum:
            yield (total,)
        return
    for first in range(minimum, total - (length-1)*minimum + 1):
        for rest in compositions(total-first, length-1, minimum):
            yield (first,) + rest


def simplexes(length, m, N):
    assert N % m == 0
    for parts in compositions(N, length, N//m):
        yield tuple(Q(y, N) for y in parts)


def floor_root_rational(x, den, scale):
    """Return floor(scale * x**(1/den)) by exact integer comparison."""
    assert x > 0 and den >= 1 and scale >= 1
    z = (x.numerator * pow(scale, den)) // x.denominator
    if den == 1:
        return z
    lo, hi = 0, 1 << ((z.bit_length() + den - 1)//den)
    while hi-lo > 1:
        mid = (hi+lo)//2
        if pow(mid, den) <= z:
            lo = mid
        else:
            hi = mid
    return lo


def grid_spending(p, w, alpha, sigma, m, N):
    """w is in household-major order, with each column summing to 1."""
    n = len(p)
    scale = N * m**(m+1)
    F = [Q(0)] * n
    for h, sh in enumerate(sigma):
        u = sum(a*b for a, b in zip(w[h], p))
        r = 1-Q(sh)
        den, num = r.denominator, r.numerator
        # Common scale cancels upon normalization.
        a = [floor_root_rational(Q(alpha[h][j])**den * Q(p[j])**num,
                                 den, scale) for j in range(n)]
        assert min(a) > 0
        F = [f + u*Q(y, sum(a)) for f, y in zip(F, a)]
    assert sum(F) == 1
    return tuple(F)


def monom(p, exponent):
    return prod(x**i for x, i in zip(p, exponent))


def moment_rows(nodes, degree):
    """One row per nonconstant monomial, one column per price."""
    for k in range(1, degree+1):
        for nu in compositions(k, len(nodes[0][0])):
            yield tuple(monom(y, nu)-monom(p, nu) for p, y in nodes)


def linear_feasible(inequalities, variables):
    """Exact Fourier-Motzkin elimination of rows dot(a,x)<=b."""
    inequalities = list(inequalities)
    for _ in range(variables):
        pos, neg, zero = [], [], []
        for a, b in inequalities:
            t = a[-1]
            if t == 0:
                zero.append((a[:-1], b))
            else:
                z = abs(t)
                (pos if t > 0 else neg).append((tuple(x/z for x in a[:-1]), b/z))
        def reduced():
            yield from zero
            for a, b in pos:
                for c, d in neg:
                    yield tuple(i+j for i, j in zip(a, c)), b+d
        best = {}
        for a, b in reduced():
            if not any(a):
                if b < 0:
                    return False
                continue
            norm = abs(next(x for x in a if x))
            key = tuple(x/norm for x in a)
            bound = b/norm
            if key not in best or bound < best[key]:
                best[key] = bound
        inequalities = list(best.items())
    return all(b >= 0 for a, b in inequalities)


def moment_feasible(nodes, degree, tol):
    """Determine (1) on a nonnegative tolerance; nodes are (p,y) pairs."""
    if not nodes:
        return False
    assert tol >= 0
    if tol >= 1:
        return True
    n = len(nodes)
    rows = []
    for a in moment_rows(nodes, degree):
        if min(a) > tol or max(a) < -tol:
            return False
        if max(a) > tol:
            rows.append((a, tol))
        if min(a) < -tol:
            rows.append((tuple(-x for x in a), tol))
    if not rows:
        return True
    for i in range(n):
        rows.append((tuple(Q(-int(j == i)) for j in range(n)), Q(0)))
    for sign in (-1, 1):
        rows.append(((Q(sign),)*n, Q(sign)))
    return linear_feasible(rows, n)


def merge(intervals):
    out = []
    for lo, hi in sorted(intervals):
        if out and out[-1][1] >= lo:
            out[-1] = out[-1][0], max(out[-1][1], hi)
        else:
            out.append((lo, hi))
    return out


def intersect(I, J):
    return merge((max(a,c), min(b,d)) for a,b in I for c,d in J
                 if max(a,c) <= min(b,d))


def interval_list(a, b, m, depth, shortcuts=True):
    """Return the closed interval list B[m,depth] for rational a,b."""
    a, b = Q(a), Q(b)
    assert 0 < a <= b and m >= 2 and depth >= 1
    N = m * 2**depth
    e = Q(32*m*m, N)
    low = max(N//m, -(-(N*a-1)//1))
    high = min(N*m, (N*b+1)//1)
    sig = tuple(Q(i,N) for i in range(low, high+1))
    if not sig:
        return []
    if shortcuts and e >= 1:
        # n=2,H=1 has nodes. Filters and all moments are vacuous.
        return [(Q(0),Q(1))]
    if shortcuts and m==2 and e<Q(1,2):
        # Every spending row and every price is uniform in this class.
        return []
    remaining = set(range(N+1))
    for n in range(2, m+1):
        prices = tuple(simplexes(n, m, N))
        for H in range(1, m+1):
            cols = tuple(simplexes(H, m, N))
            for wc in product(cols, repeat=n):
                w = tuple(zip(*wc))
                for al in product(prices, repeat=H):
                    for s in product(sig, repeat=H):
                        good = []
                        for p in prices:
                            F = grid_spending(p, w, al, s, m, N)
                            if max(abs(f-x) for x, f in zip(p, F)) >= Q(1,m)-e:
                                good.append((p, F))
                        if not good:
                            continue
                        for i in sorted(remaining):
                            t = Q(i, N)
                            nodes = [(p, tuple(x+t*(f-x) for x, f in zip(p,F)))
                                     for p,F in good]
                            if moment_feasible(nodes, depth, depth*e):
                                remaining.remove(i)
                        if not remaining:
                            return [(Q(0),Q(1))]
    return merge((Q(max(0,i-1),N),Q(min(i+1,N),N))
                 for i in range(N+1) if i not in remaining)


def rational_cycle():
    x, y = (Q(3,4),Q(1,4)), (Q(1,4),Q(3,4))
    alpha = ((Q(1,2),Q(1,2)),)
    # p^(-2) is rational. Compute the unrounded values explicitly.
    out = []
    for p in (x,y):
        a = [s*t**(-2) for s,t in zip(alpha[0],p)]
        F = [s/sum(a) for s in a]
        q = tuple(t+Q(10,13)*(f-t) for t,f in zip(p,F))
        out.append((p,q))
    assert out == [(x,y),(y,x)]
    return out


def demo():
    for a,b,m,d in [('1','1',2,1),('1/2','3/2',2,3),('4','5',2,2),('1','1',2,8)]:
        result = interval_list(a,b,m,d,shortcuts=(d>=8))
        print(f'[{a},{b}] m={m} d={d} intervals:',
              [(str(l),str(h)) for l,h in result])
    nodes = rational_cycle()
    for depth in [1,3,8,16]:
        print('exact 2-cycle, degree',depth, 'tolerance 0:',
              moment_feasible(nodes,depth,Q(0)))
    print('Deleting one cycle node gives feasibility:',
          moment_feasible(nodes[:1],2,Q(0)))
    print('These are finite diagnostics only.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--demo',action='store_true')
    ap.add_argument('--list',nargs=4,metavar=('A','B','M','D'))
    args = ap.parse_args()
    if args.list:
        a,b,m,d = args.list
        for l,h in interval_list(a,b,int(m),int(d)):
            print(f'[{l}, {h}]')
    elif args.demo:
        demo()
    else:
        ap.print_help()
