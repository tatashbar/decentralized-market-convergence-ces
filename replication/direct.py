"""Stand-alone, exact, finite verification of the positive CES economies.

This checker shares only the integer data with the interval proof. It builds
the full 4-phase household population, solves for the orbit masses and checks
the simultaneous equations at every date. The change of units in the paper
cancels powers of the unknown group masses. All remaining quantities are
rational. No root finder or floating point comparison is used.
"""
import argparse
from fractions import Fraction as Q
from math import gcd, lcm
from hashlib import sha256
from certificates import UNIFORM, MIXED


def require(condition, msg):
    if not condition:
        raise ArithmeticError(msg)


def positive_kernel(columns):
    """Clear denominators, eliminate with integer pivots and back substitute."""
    n = len(columns)
    denominators = [lcm(*(x.denominator for x in col)) for col in columns]
    rows = [[int(columns[j][i]*denominators[j]) for j in range(n)]
            for i in range(n-1)]
    previous = 1
    for i in range(n-1):
        p = next(r for r in range(i,n-1) if rows[r][i])
        rows[i],rows[p]=rows[p],rows[i]
        pivot = rows[i][i]
        for r in range(i+1,n-1):
            for j in range(i+1,n):
                num = rows[r][j]*pivot-rows[i][j]*rows[r][i]
                rows[r][j],rem = divmod(num,previous)
                require(rem==0,'elimination error')
            rows[r][i]=0
        previous = pivot
    v = [0]*n
    v[-1] = abs(previous)
    for i in range(n-2,-1,-1):
        num = -sum(rows[i][j]*v[j] for j in range(i+1,n))
        v[i],rem = divmod(num,rows[i][i])
        require(not rem,'back substitution error')
    w = [a*b for a,b in zip(v,denominators)]
    g = gcd(*w)
    w = [a//g for a in w]
    require(min(w)>0,'nonpositive kernel')
    # Include the omitted last equation.
    for row in zip(*columns):
        require(sum(x*a for x,a in zip(row,w))==0,'kernel residual')
    return w


def dot(x,y):
    return sum(a*b for a,b in zip(x,y))


def inputs(case,y,delta):
    E,edges = case
    n = 4*len(E)
    require(len(edges)==n and all(len(row)==4 for row in E),'shape error')
    goods = [(i,j) for i in range(len(E)) for j in range(4)]
    # D[date][j] gives the price in units of the class mass.
    D = [[Q(4)**E[i][(j+t-1)%4] for i,j in goods] for t in range(4)]
    agents = []
    for e,(i,h,d,s) in enumerate(edges):
        require(s in (-1,1),'exponent sign')
        for l in range(4):
            source = (i,(l+1)%4)
            base = (i,l)
            other = (h,(l+d)%4)
            endow = [delta**4 + int(g==source) for g in goods]
            taste = [delta**4 + int(g==base) + delta*int(g==other) for g in goods]
            require(min(taste)>0 and min(endow)>0,'positivity of primitives')
            shares = []
            for t in range(4):
                raw = [a*y**(s*E[c][(u+t-1)%4]) for a,(c,u) in zip(taste,goods)]
                S = [x/sum(raw) for x in raw]
                require(min(S)>0 and sum(S)==1,'share checks')
                shares.append(S)
            agents.append((e,endow,taste,s,shares))
    return n,D,agents


def make(case,y,eta,delta):
    """Build columns by summing actual endowment and purchase contributions."""
    n,D,agents = inputs(case,y,delta)
    cols = [[Q(0)]*n for _ in range(n)]
    for e,b,_,_,shares in agents:
        budget = dot(b,D[0])
        for j in range(n):
            cols[e][j] += eta*budget*shares[0][j]+b[j]*((1-eta)*D[0][j]-D[1][j])
    require(all(sum(c)==0 for c in cols),'Walras identity')
    return positive_kernel(cols),D,agents


def check(case,y,eta,delta):
    weights,D,agents = make(case,y,eta,delta)
    n = len(weights)
    # Full market check. M is the sum of the nominal endowment columns.
    M = [sum(weights[e]*b[j] for e,b,_,_,_ in agents) for j in range(n)]
    require(min(M)>0,'positive masses')
    for j in range(n):
        require(M[j]==M[j-j%4],'phase-dependent mass')
        # Each physical endowment equals weights[e] * b[j] / M[j].
        require(sum(weights[e]*b[j] for e,b,_,_,_ in agents)==M[j],'unit supply')
    prices = [[a*b for a,b in zip(M,row)] for row in D]
    total = sum(prices[0])
    require(all(min(p)>0 and sum(p)==total for p in prices),'normalization')
    require(len(set(map(tuple,prices)))==4,'shorter period')
    for t in range(4):
        spending = [Q(0)]*n
        for e,b,_,_,ss in agents:
            # p[j] * w[e,l,j] = D[t][j] * weights[e] * b[j].
            I = dot(D[t],b)
            for j,s in enumerate(ss[t]):
                spending[j] += weights[e]*(I*s)
        require(sum(spending)==total,'budget balance')
        for j,x in enumerate(prices[t]):
            require((1-eta)*x+eta*spending[j]==prices[(t+1)%4][j],
                    'nonzero simultaneous update residual')
    encoding = ('\n'.join(format(w,'x') for w in weights)+'\n').encode('ascii')
    return weights, sha256(encoding).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',action='store_true',
                        help='write the primitive positive integer kernels in hexadecimal')
    args = parser.parse_args()
    for label,case,y,eta,delta in [
        ('uniform_full',UNIFORM,Q(2),Q(1),Q(1,2**48)),
        ('uniform_damped',UNIFORM,Q(99,50),1-Q(1,2**128),Q(1,2**48)),
        ('mixed_full',MIXED,Q(2),Q(1),Q(1,2**64))]:
        w,h = check(case,y,eta,delta)
        print(f'PASS: {label}, {len(w)} goods, {4*len(w)} households, '
              f'{4*len(w)} exact coordinate equations, period 4')
        print('max kernel bit length',max(w).bit_length(),'SHA-256',h)
        if args.export:
            with open(label+'.hex','w',encoding='ascii',newline='\n') as fp:
                for v in w:
                    fp.write(format(v,'x')+'\n')


if __name__=='__main__':
    main()
