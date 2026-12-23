"""Make an all-rational proof witness, including normalized endowments and tastes.

The separate replay.py has no dependencies on this construction.
"""
from fractions import Fraction as Q
from math import lcm,gcd
from pathlib import Path
import json
from certificates import UNIFORM, MIXED


def solve(columns, rhs):
    """Unique solution of a square rational linear system."""
    n = len(rhs)
    cols = list(columns)+[rhs]
    scales = [lcm(*(v.denominator for v in col)) for col in cols]
    C = [[int(scale*col[j]) for scale,col in zip(scales,cols)] for j in range(n)]
    prev = 1
    for k in range(n):
        r = next(r for r in range(k,n) if C[r][k])
        C[k],C[r] = C[r],C[k]
        for i in range(k+1,n):
            for j in range(k+1,n+1):
                C[i][j],rem=divmod(C[k][k]*C[i][j]-C[k][j]*C[i][k],prev)
                if rem:
                    raise ArithmeticError('exact division failed')
        prev=C[k][k]
    x = [0]*n
    for k in reversed(range(n)):
        x[k],rem=divmod(prev*C[k][n]-sum(C[k][j]*x[j] for j in range(k+1,n)),C[k][k])
        if rem:
            raise ArithmeticError('back substitution failed')
    v = [Q(num*scale,prev*scales[-1]) for num,scale in zip(x,scales)]
    if min(v)<=0:
        raise ArithmeticError('not strictly positive')
    return v


def primitive(x):
    d = lcm(*(a.denominator for a in x))
    y = [int(a*d) for a in x]
    g = gcd(*y)
    return [a//g for a in y]


def make(case, delta, eta, name):
    E,edges = case
    m,n = len(E),len(edges)
    # Use unnormalized prices which are integer squares at every date.
    low = min(map(min,E))
    root = [2**(x-low) for row in E for x in row[-1:]+row[:-1]]
    p = [x*x for x in root]
    q = [p[4*(j//4)+(j+1)%4] for j in range(n)]
    eps = delta**4
    groups = []
    columns = []
    for e,(i,h,d,s) in enumerate(list(edges)+[(j,j,0,-1) for j in range(m)]):
        demand = [Q(0)]*n
        raw = []
        supply = [Q(0)]*n
        for r in range(4):
            b = [eps]*n
            b[4*i+(r+1)%4] += 1
            a = [eps]*n
            a[4*i+r] += 1
            if e<n:
                a[4*h+(r+d)%4] += delta
            budget = sum(v*x for v,x in zip(b,p))
            raw_shares = [v*Q(x)**s for v,x in zip(a,root)]
            denom = sum(raw_shares)
            for j in range(n):
                supply[j] += b[j]
                demand[j] += budget*raw_shares[j]/denom
            raw.append((b,primitive(a),1 if s==1 else 3))
        groups.append(raw)
        columns.append([eta*x for x in demand[:-1]]+supply[::4]+[int(e<n)])
    rhs = [q[j]-(1-eta)*p[j] for j in range(n-1)]+[1]*m+[Q(1,2)]
    weights = solve(columns,rhs)
    # Every physical endowment column has common denominator W.
    W = lcm(*(x.denominator for x in weights))*eps.denominator
    # w entries are stored by row as a repeated minimum plus a single spike.
    agents = []
    for mass,group in zip(weights,groups):
        for b,a,sig in group:
            v = [x*mass*W for x in b]
            if any(x.denominator!=1 for x in v):
                raise ArithmeticError('invalid endowment scale')
            lo,hi = min(v),max(v)
            if v.count(lo)!=n-1:
                raise ArithmeticError('endowment encoding')
            agents.append([sig,v.index(hi),format(int(lo),'x'),format(int(hi),'x'),a])
    doc = dict(eta=[eta.numerator,eta.denominator],
               prices=[p,q,[q[4*(j//4)+(j+1)%4] for j in range(n)],
                       [p[4*(j//4)+(j-1)%4] for j in range(n)]],
               W=format(W,'x'),agents=agents)
    Path(name+'.json').write_text(json.dumps(doc,separators=(',',':'))+'\n',newline='\n')
    print('Wrote',name+'.json','goods',n,'households',len(agents),'W bits',W.bit_length())


if __name__=='__main__':
    make(UNIFORM,Q(1,2**48),Q(1),'rational_full')
    make(UNIFORM,Q(1,2**48),1-Q(1,2**128),'rational_damped')
    make(MIXED,Q(1,2**64),Q(1),'rational_mixed')
