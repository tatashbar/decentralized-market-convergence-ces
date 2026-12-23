"""Exact interval certificate. Requires only the Python standard library.

All decisions are integer or rational. No rounding is used for certification.
"""
from fractions import Fraction as Q
from math import gcd
from certificates import UNIFORM


def require(condition, msg):
    if not condition:
        raise ArithmeticError(msg)


def adjugate(A):
    """Return integer J and positive d with J A = d I.

    Fraction-free elimination with row exchanges. The product identity
    is checked independently by the caller for every grid point.
    """
    n = len(A)
    B = [row.copy()+[int(i==j) for j in range(n)] for i,row in enumerate(A)]
    last = 1
    for j in range(n):
        k = next(i for i in range(j,n) if B[i][j])
        B[j],B[k] = B[k],B[j]
        pivot = B[j][j]
        for i in range(n):
            if i==j:
                continue
            u = B[i][j]
            for k in range(j+1,2*n):
                val, rem = divmod(B[i][k]*pivot-u*B[j][k],last)
                require(rem == 0, 'nonintegral elimination')
                B[i][k] = val
            B[i][j] = 0
        last = pivot
    sg = 1 if last>0 else -1
    factor = gcd(last,*(u for row in B for u in row[n:]))
    return [[sg*v//factor for v in row[n:]] for row in B],abs(last)//factor


def center(c):
    E, edges = UNIFORM
    n = 16
    omit = 5                    # at the largest price exponent
    D = (c.numerator*c.denominator)**31 * 2**30
    A = [[0 for e in edges] for j in range(n)]
    moves = []
    for e,(i,h,d,s) in enumerate(edges):
        require(s==-1,'wrong exponent sign')
        for t in range(4):
            a, b = 4*i+t, 4*h+(t+d)%4
            power = E[i][t-1]-E[h][(t+d-1)%4]
            g = (1<<(30+2*E[i][t])) * c.numerator**(31+power) * c.denominator**(31-power)
            A[a][e] -= g
            A[b][e] += g
            moves.append((e,a,b,g))
    require(all(sum(col)==0 for col in zip(*A)), 'missing conservation')
    A[omit] = [D]*n
    inverse_rows,det = adjugate(A)
    w = [row[omit] for row in inverse_rows]
    require(min(w)>0 and sum(w)*D==det,'positivity or normalization failed')
    # Verify the inverse independently with a sparse matrix product.
    # Set its normalization column to zero to act on residuals.
    amp, norm = Q(0), Q(0)
    for j, row in enumerate(inverse_rows):
        r = row.copy()
        r[omit] = 0
        check = [row[omit]*D]*n
        total = 0
        for e,a,b,g in moves:
            z = g*(r[b]-r[a])
            check[e] += z
            total += w[e]*abs(z)
        require(all(v==det*int(e==j) for e,v in enumerate(check)), 'wrong inverse')
        amp = max(amp,Q(total,w[j]*det))
        norm = max(norm,Q(sum(map(abs,r)),w[j]))
    require(amp < 256 and norm < 2**33, 'weighted matrix test failed')
    return amp,norm,Q(min(w)*D,det)


def main():
    E,edges = UNIFORM
    require(min(map(min,E))==-15 and max(map(max,E))==16, 'wrong price range')
    require(len(edges)==16 and len(E)==4,'wrong dimensions')
    # A center lies at distance <=1/10000, both arguments >= 99/50.
    require((1+Q(1,19800))**31-1 < Q(1,600),'power error')
    delta = Q(1,2**48)
    bg = delta**4
    require(Q(1,600)+(1+Q(1,600))*delta*2**31 < Q(1,590),'leak error')
    # Income, taste, and target perturbations in a single divided column.
    inc = 16*bg*2**32
    taste = 16*bg*2**31
    target = 4*bg*2**32 + (1+4*bg)*Q(1,2**127)*2**32
    error = (4*(inc+2**32*taste)+target)/delta
    require(error < Q(1,2**45), 'additive error')
    require(Q(256,590)+10*Q(2**33,2**45)<Q(1,2), 'inverse perturbation')
    # 4**0.495 > 99/50 follows after taking the 200th power.
    require(Q(4)**99>Q(99,50)**200,'elasticity interval')
    vals = [center(Q(j,5000)) for j in range(9900,10001)]
    amp = max(r[0] for r in vals)
    norm = max(r[1] for r in vals)
    # Output integer ceilings obtained directly from the exact rational numbers.
    print('PASS: 101/101 positive centers, exact inverse products and rational bounds')
    print('ceil(max amplification) =', -(-amp//1))
    print('ceil(max weighted inverse norm) =',-(-norm//1))
    print('PASS: uniform rectangle 1+log_4(99/50) <= sigma <= 1.5, 1-2^(-128) <= eta <= 1')


if __name__=='__main__':
    main()
