import numpy as np
from numba import njit
import scipy.sparse as sp          
import apxchol                     
from numba import njit
import warnings 



# This method is GPT generated and it samples max weight spanning trees. You can change it to any other method that samples trees
@njit
def scan_trees(order, n, k):
    used = np.zeros(order.size, np.uint8)
    out = np.empty(k * (2*n - 1), np.int64)
    p = 0
    for tree in range(k):
        parent = np.arange(2*n)
        size = np.ones(2*n, np.int64)
        count = 0
        for s in range(order.size):
            if used[s]:
                continue
            e = order[s]
            a = e // n
            b = n + e % n
            ra = a
            while parent[ra] != ra:
                parent[ra] = parent[parent[ra]]
                ra = parent[ra]
            rb = b
            while parent[rb] != rb:
                parent[rb] = parent[parent[rb]]
                rb = parent[rb]
            if ra != rb:
                if size[ra] < size[rb]:
                    ra, rb = rb, ra
                parent[rb] = ra
                size[ra] += size[rb]
                used[s] = 1
                out[p] = e
                p += 1
                count += 1
                if count == 2*n - 1:
                    break
        if count < 2*n - 1:
            return out[:p], tree
    return out[:p], k

def mwsts(W, k, oversample=8):
    n = W.shape[0]
    w = W.ravel()
    m = min(w.size, max(10000, oversample * k * (2*n - 1)))
    while True:
        idx = np.arange(w.size, dtype=np.int64) if m == w.size else np.argpartition(w, w.size - m)[-m:].astype(np.int64)
        order = idx[np.argsort(w[idx])[::-1]]
        edges, done = scan_trees(order, n, k)
        if done == k:
            return edges
        if m == w.size:                      
            if done == 0:
                raise RuntimeError("mwsts: graph is disconnected, no spanning tree exists")
            warnings.warn(f"mwsts: only {done} of {k} edge-disjoint spanning trees exist "
                          f"(greedy packing); using {done} trees + a partial forest.")
            return edges
        m = min(w.size, 2*m)

def preconditioner(W, edges):
    n = W.shape[0]
    r, c = edges // n, edges % n
    Ws = sp.csr_matrix((W[r, c], (r, c)), shape=W.shape)
    P = sp.bmat([
        [sp.diags(np.asarray(Ws.sum(1)).ravel()), -Ws],
        [-Ws.T, sp.diags(np.asarray(Ws.sum(0)).ravel())]
    ], format="csc")[:-1, :-1]
    return apxchol.factorize(P, seed=0, keep_factor=False).aspreconditioner()




