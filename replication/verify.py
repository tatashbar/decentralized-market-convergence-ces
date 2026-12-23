"""Reproducible checks. Use Python without -O so assertions are enabled."""
from fractions import Fraction as Q
from itertools import product
from math import exp, fsum
import random
from interval_lists import (floor_root_rational, grid_spending, interval_list,
                            linear_feasible, simplexes, intersect, merge,
                            moment_feasible, moment_rows, rational_cycle)


def grid_checks():
    for i, j, a, b, N in product(range(1,5),range(1,6),range(-3,4),range(1,5),(3,16)):
        x = Q(i,j)**a
        k = floor_root_rational(x,b,N)
        assert Q(k,N)**b <= x < Q(k+1,N)**b
    assert len(list(simplexes(3,4,16))) == 15
    assert merge([(0,1),(1,2),(3,4)]) == [(0,2),(3,4)]
    assert intersect([(0,1)],[(1,3)]) == [(1,1)]
    for a,b,m,d in [(1,1,2,1),(Q(1,2),Q(3,2),2,3),(4,5,2,2)]:
        assert interval_list(a,b,m,d) == interval_list(a,b,m,d,shortcuts=False)
    assert interval_list(4,5,2,2) == []
    assert interval_list(1,1,2,1) == [(0,1)]
    # A heterogeneous, nontrivial rounded row.
    p = Q(3,4),Q(1,4)
    w = ((Q(1,4),Q(1,2)),(Q(3,4),Q(1,2)))
    al = ((Q(3,4),Q(1,4)),(Q(1,2),Q(1,2)))
    s = Q(1,2),Q(3,2)
    for N in [4,16,64,256]:
        g = grid_spending(p,w,al,s,4,N)
        assert sum(g)==1 and min(g)>0
        r = 0
        for h in range(2):
            u = sum(x*y for x,y in zip(p,w[h]))
            c = [float(a)*float(x)**float(1-s[h]) for a,x in zip(al[h],p)]
            r += float(u)*c[0]/sum(c)
        assert abs(float(g[0])-r)<2/N
    print('PASS: exact floors, simplex enumeration, rounding and interval unions')


def moment_checks():
    orbit = rational_cycle()
    for row in moment_rows(orbit,20):
        assert sum(row) == 0
    assert moment_feasible(orbit,12,Q(0))
    assert not moment_feasible(orbit[:1],3,Q(0))
    p = (Q(1,2),Q(1,2))
    # Both nodes map to the midpoint. First moments alone do not suffice.
    merged = [(x,p) for x,_ in orbit]
    assert moment_feasible(merged,1,Q(0))
    assert not moment_feasible(merged,2,Q(0))
    assert moment_feasible(merged,2,Q(1,16))
    assert not moment_feasible(merged,2,Q(1,17))
    test = [((Q(1),Q(-1)),Q(0)), ((Q(-1),Q(0)),Q(-1))]
    assert linear_feasible(test,2)
    assert not linear_feasible(test+[((Q(0),Q(1)),Q(1,2))],2)
    print('PASS: rational 2-cycle, moment identities and exact feasibility')


def identities():
    for i in range(1,100):
        v = Q(i,100)
        b = 1/(1-v)
        k = 3*b-2
        eta = 1-v*v
        assert eta == (2*b-1)/b**2
        assert k*(1-v)==1+2*v
        assert (k+1)*(1-v)==2+v
        assert (k+2)*(1-v)==3
        assert (3+3*v)/(k+2)==eta
        assert (k+1-2-3*v)/(k+2)==v*v
        assert (k+1-2-2*v)*eta==v*(1+v)*(1+2*v)
        if b>Q(3,2):
            c = b-1
            U = 2/(b+1/(4*c))
            t = U/(2-U)
            K = 2*c
            assert eta<U
            assert t*(K*K+1)==2*K
            assert (1+t)*(K-1)**2 == (1-t)*(K+1)**2
            assert 1/(2*c)<1
    for r in (Q(j,100) for j in range(-50,51)):
        a = [1/(3*(1-r))-r**k/(1-r**3) for k in (1,2,3)]
        assert min(a)>=0 and sum(a)==1
        for ell in [1,2,3]:
            # Coefficient of S^(-ell) in P (rI + J - S).
            assert r*a[ell-1]+Q(1,3)-a[ell%3] == (r if ell==3 else 0)
    print('PASS: exact parameter, AM-GM and period matrix identities')


def norm(x):
    return [i/fsum(x) for i in x]


def diagnostic():
    rng = random.Random(831057)
    count = 0
    for b in [1.,1.05,1.5,2.,3.,5.]:
        k = 3*b-2
        u0 = (2*b-1)/b**2
        for _ in range(100):
            n,H = rng.randrange(2,8),rng.randrange(1,7)
            draw = lambda n: norm([exp(rng.uniform(-2,2)) for j in range(n)])
            q,p = draw(n),draw(n)
            w = list(zip(*(draw(H) for j in range(n))))
            i = [fsum(v*y for v,y in zip(r,q)) for r in w]
            # Generate positive spending flows with column q, row i.
            flow = [[v*y for v,y in zip(r,q)] for r in w]
            if H>=2:
                for j in range(20):
                    h,l = rng.sample(range(H),2)
                    r,s = rng.sample(range(n),2)
                    delta = rng.uniform(-0.8,0.8)*min(flow[t][a] for t in (h,l) for a in (r,s))
                    flow[h][r]+=delta; flow[h][s]-=delta
                    flow[l][r]-=delta; flow[l][s]+=delta
            sig = [b]+[rng.uniform(1,b) for h in range(H-1)]
            al = [norm([v*y**(s-1) for v,y in zip(r,q)]) for r,s in zip(flow,sig)]
            def spend(p):
                F = [0.]*n
                for h in range(H):
                    u = fsum(a*x for a,x in zip(w[h],p))
                    shares = norm([a*x**(1-sig[h]) for a,x in zip(al[h],p)])
                    F = [v+u*y for v,y in zip(F,shares)]
                return F
            assert max(abs(x-y) for x,y in zip(q,spend(q)))<1e-12
            def phi(p):
                return fsum(v*(x/v)**(-k) for x,v in zip(p,q))
            F = spend(p)
            for eta in [u0,0.3*u0]:
                nxt = [x+eta*(y-x) for x,y in zip(p,F)]
                assert phi(nxt)<phi(p)
                count += 1
        # Scalar bound at random exponents, including the endpoint.
        for _ in range(400):
            s = rng.choice([1.,b,rng.uniform(1,b)])
            v = 1-1/s
            d = exp(rng.uniform(-6,6))
            lower = (1-u0+u0*d)**(-k)
            upper = 1-u0+u0*((k+1)*d**(-k*(1-v))-k*d**(-k*(1-v)+v))
            assert lower<=upper+1e-10*max(1,lower)
    print(f'PASS: {count} numerical Lyapunov drops and 2400 scalar diagnostics')



def mixed_checks():
    rng = random.Random(57701)
    for _ in range(500):
        n,H = 6,5
        q = norm([exp(rng.uniform(-2,2)) for _ in range(n)])
        p = norm([exp(rng.uniform(-2,2)) for _ in range(n)])
        w = list(zip(*(norm([exp(rng.uniform(-2,2)) for _ in range(H)]) for _ in range(n))))
        income = lambda r,p: fsum(x*y for x,y in zip(r,p))
        i = [income(r,q) for r in w]
        u = [income(r,p) for r in w]
        sig = [0.5, 1., 1.5, rng.uniform(.5,1.),rng.uniform(1.,5.)]
        # Marginals i,q. Independent spending at the clearing vector.
        z = [(x/y)**0.5 for x,y in zip(p,q)]
        F = [0.]*n
        for h in range(H):
            flow = norm([a*b**(2-2*sig[h]) for a,b in zip(q,z)])
            F = [a+u[h]*b for a,b in zip(F,flow)]
        slope = 0.5*fsum((f-x)/zj for f,x,zj in zip(F,p,z))
        gap = fsum((a*b)**0.5 for a,b in zip(u,i))-fsum(a*b for a,b in zip(q,z))
        M = 1/min(min(min(r) for r in w),1/n,1/H)
        kappa = min(q)
        bound = kappa**1.5*sum((x-y)**2 for x,y in zip(p,q))/(8*M)
        assert slope+1e-13>=gap and gap+1e-13>=bound>0
    print('PASS: 500 mixed-elasticity checks of the square-root drift bound')


def upper_examples():
    for b,eta in [(1.75,1.), (2.,.95), (3.,.70), (5.,.50)]:
        t = 1/(2*(b-1))
        u = (1+max(0,(2/eta-b-(1-b)*t*t)/t))/2
        assert 0<u<1 and eta*(b+(1-b)*t*t+t*u)>2
        def f(x):
            income = .5*(1-u)*x+.5*(1+u)*(1-x)
            def share(t):
                return 1/(1+(1-t)/(1+t)*(x/(1-x))**(b-1))
            y = income*share(t)+(1-income)*share(-t)
            return (1-eta)*x+eta*y
        lo,hi = 0.50001,1-1e-12
        assert f(lo)+lo<1<f(hi)+hi
        for _ in range(51):
            x = (lo+hi)/2
            if f(x)+x>1:
                hi=x
            else:
                lo=x
        x = (lo+hi)/2
        assert abs(f(f(x))-x)<1e-10 and abs(f(x)-x)>1e-5
        print(f'Numerical swap check b={b:g}, eta={eta:g}, x={x:.9f}, f(x)={f(x):.9f}')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    grid_checks()
    moment_checks()
    identities()
    diagnostic()
    mixed_checks()
    upper_examples()
