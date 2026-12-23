"""Standalone exact proof checker for the three JSON market files.

No solver, floating point numbers, phase rules, or other Python files are used.
Each price row is normalized by its sum. Each taste row is normalized likewise.
"""
import json
from fractions import Fraction as Q
from math import isqrt
from pathlib import Path


def check(ok):
    if not ok:
        raise ValueError('invalid market certificate')


def replay(path, n, H, eta, sigma2):
    data = json.loads(Path(path).read_text())
    check(Q(*data['eta']) == eta)
    P = data['prices']
    check(len(P)==4 and len(set(map(tuple,P)))==4)
    check(all(len(p)==n and all(type(x)==int and x>0 for x in p) for p in P))
    check(len(set(map(sum,P)))==1)
    W = int(data['W'],16)
    check(W>0 and len(data['agents'])==H)
    agents = []
    for k,j,b,c,a in data['agents']:
        check(type(k)==int and k in (1,3) and type(j)==int and 0<=j<n)
        w = [int(b,16)]*n
        w[j] = int(c,16)
        check(min(w)>0 and len(a)==n and all(type(x)==int and x>0 for x in a))
        agents.append((k,w,a))
    check(set(k for k,w,a in agents)==sigma2)
    check(all(sum(col)==W for col in zip(*(w for k,w,a in agents))))
    for p,q in zip(P,P[1:]+P[:1]):
        # All prices are squares up to common normalization, which cancels.
        u = list(map(isqrt,p))
        check([x*x for x in u]==p)
        F = [Q(0)]*n
        for k,w,a in agents:
            budget = Q(sum(x*y for x,y in zip(p,w)),W)
            raw = [Q(v*z) if k==1 else Q(v,z) for v,z in zip(a,u)]
            den = sum(raw)
            for j in range(n):
                F[j] += budget*(raw[j]/den)
        check(sum(F)==sum(p))
        for j in range(n):
            D = F[j]/p[j]
            check(p[j]*(1+eta*(D-1))==q[j])
    print('PASS',path,'goods',n,'households',H,'exact period 4,',
          4*n,'price equations, all supplies and positivity verified')


if __name__=='__main__':
    replay('rational_full.json',16,80,Q(1),{3})
    replay('rational_damped.json',16,80,1-Q(1,2**128),{3})
    replay('rational_mixed.json',8,40,Q(1),{1,3})
