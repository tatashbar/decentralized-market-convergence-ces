"""Numerical check of the exact rotating-wave proof (Proposition 2, Section 6.2).

Work in real Fourier coordinates. n is chosen for strict positivity; the
proof allows it to grow without bound as the input parameters change.
"""
import numpy as np
from scipy.optimize import root


def example(sig=0.05, eta=1.0, eps=0.016):
    t = np.sqrt(sig/(1-sig))
    delta = sig+(1-sig)*t*t
    c = delta/t
    bound = (1-c)/(1+c)
    K = 2
    while 2*c**(K+1)/(1-c) >= bound/2:
        K += 1
    n = max(2*K+4, int(np.floor(8*np.pi/(eta*t*bound)))+2)
    if n % 2:
        n += 1
    # 2*|omega-1|/(eta*t) <= 4*pi/(n*eta*t).
    om = np.exp(2j*np.pi/n)
    z0 = c+(om-1)/(eta*t)
    j = np.arange(n)
    alpha = t*np.eye(n) + (1-t)/n
    tail = sum(c**ell*om**(-ell*j) for ell in range(2,K+1))

    def unpack(vector):
        z = complex(vector[0], vector[1])
        f = np.zeros(n//2+1,complex)
        f[1] = 1
        f[2:-1] = vector[2:-1:2]+1j*vector[3:-1:2]
        f[-1] = vector[-1]
        p = (1+eps*n*np.fft.irfft(f,n=n))/n
        row = (1+2*(z*om**(-j)+tail).real)/n
        w = row[(j[None,:]-j[:,None])%n]
        return z,p,w

    def update(p,w):
        numer = alpha*p[None,:]**(1-sig)
        shares = numer/numer.sum(axis=1,keepdims=True)
        return (1-eta)*p+eta*((w@p)@shares)

    def residual(vector):
        _,p,w = unpack(vector)
        e = np.fft.rfft((update(p,w)-np.roll(p,-1))/eps)
        out = np.empty(n-1)
        out[:-1:2] = e[1:-1].real
        out[1:-1:2] = e[1:-1].imag
        out[-1] = e[-1].real
        return out

    v0 = np.zeros(n-1)
    v0[:2] = z0.real, z0.imag
    # Start with the inverse of the linear system at zero amplitude.
    def inverse_at_zero(res):
        r = res.copy()
        r[:2] /= eta*t
        for ell in range(2,n//2):
            z = (1-eta*delta)+eta*t*(c**ell if ell <= K else 0)-om**ell
            i = 2*ell-2
            u = complex(res[i],res[i+1])/z
            r[i:i+2] = u.real,u.imag
        r[-1] /= (2-eta*delta)
        return r

    v = v0.copy()
    for _ in range(18):
        r = residual(v)
        if max(abs(r)) < 2e-13:
            break
        v -= inverse_at_zero(r)
    if max(abs(residual(v))) > 1e-10:
        v = root(residual,v,method='hybr',tol=1e-11).x
    z,p,w = unpack(v)
    one_step = max(abs(update(p,w)-np.roll(p,-1)))
    assert min(p)>0 and w.min()>0 and alpha.min()>0
    assert max(abs(w.sum(axis=0)-1))<1e-11
    assert max(abs(alpha.sum(axis=1)-1))<1e-11
    assert abs(sum(p)-1)<1e-11 and one_step<1e-11
    assert abs(np.fft.rfft(p)[1]-eps)<1e-11
    print(f'sigma={sig:g}, eta={eta:g}, n={n}, K={K}, amplitude={eps:g}')
    print(f'z={z:.10f}, min(p)={min(p):.7g}, min(w)={w.min():.7g}')
    print(f'min(alpha)={alpha.min():.7g}, rotation residual={one_step:.4e}')
    return p,w,alpha


if __name__ == '__main__':
    for s,e in [(0.05,1.),(0.1,0.75),(0.05,0.5)]:
        example(s,e)
