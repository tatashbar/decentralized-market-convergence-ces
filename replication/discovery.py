"""Optional numerical search on the two selected exponent tables.

The exact verification does not import this file. Use the sparse transfer
columns and a normalized nonnegative LP to test for positive spanning, then
apply the exact checks in the other files to the saved supports.
"""
from itertools import product
import numpy as np
from scipy.optimize import linprog
from certificates import UNIFORM, MIXED


def search(case):
    E,chosen = case
    signs = sorted(set(s for i,h,d,s in chosen))
    n = len(E)*4
    edges = [(i,h,d,s) for i,h,d,s in product(range(len(E)),range(len(E)),range(4),signs)
             if (i,h,d)!=(i,i,0)]
    X = 4.**np.array(E)
    A = np.zeros((n,len(edges)))
    for e,(i,h,d,s) in enumerate(edges):
        for t in range(4):
            r = (X[h,(t+d-1)%4]/X[i,t-1])**(s/2)
            g = X[i,t]*r
            A[4*i+t,e] -= g
            A[4*h+(t+d)%4,e] += g
    # Diagonal scaling for floating-point discovery only.
    A /= X.ravel()[:,None]
    A /= np.max(np.abs(A),axis=0)[None,:]
    omit = np.argmax(X)
    C = np.delete(A,omit,axis=0)
    # A x = 0 with every component x_e >= 1.
    res = linprog(np.ones(len(edges)),A_eq=C,b_eq=np.zeros(n-1),
                  bounds=(1,None),method='highs')
    if not res.success:
        raise ArithmeticError(res.message)
    # Recover the kernel from the retained n descriptors using floating point.
    B = A[:,[edges.index(row) for row in chosen]]
    B[omit] = 1
    v = np.linalg.solve(B,np.eye(n)[omit])
    if min(v)<=0:
        raise ArithmeticError('bad scaled weights')
    print('numerical discovery:',n,'goods,',len(edges),'candidates,',
          n,'retained, positive normalized kernel')


if __name__=='__main__':
    search(UNIFORM)
    search(MIXED)
