#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
from scipy.sparse.linalg import cg, LinearOperator, spilu
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from abc import ABC, abstractmethod
from typing import Optional, Tuple, Dict, Any
import warnings 
from mwst import mwsts
from mwst import preconditioner
import apxchol
import scipy.sparse as sp
import time




# In[6]:


class LaplacianSolver(ABC):
    
    @abstractmethod
    def solve(self, L, b, x0 = None, tol = 1e-10, maxiter = 1000):
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @staticmethod
    def _project_kernel(b):
        n = b.shape[0]
        return b - (np.sum(b) / n) * np.ones(n)

    @staticmethod
    def _project_solution(x):
        n = x.shape[0]
        return x - (np.sum(x) / n) * np.ones(n)


# In[7]:


class ConjugateGradientSolver(LaplacianSolver):

    def __init__(self, preconditioner = None, mwst_n_trees=10, mwst_oversample=8, mwst_floor = 1e-14, deflation = None, deflation_tol = 1e-8,deflation_max_dim=64,
                 deflation_kernel_tol=1e-13):
        valid = (None, 'jacobi', 'incomplete_cholesky', 'apxchol')
        if preconditioner not in valid:
            raise ValueError(f"Unknown preconditionner : {preconditioner}. Valid : {valid}")
        self.preconditioner = preconditioner
        self.mwst_n_trees = mwst_n_trees
        self.mwst_oversample = mwst_oversample
        self.mwst_floor = mwst_floor 
        self.last_setup_time = 0.0
        if deflation not in (None, 'components'):
            raise ValueError(f"Unknown deflation : {deflation}. Valid : (None, 'components')")
        self.deflation = deflation
        self.deflation_tol = deflation_tol                  # edges with W <= tol*max(W) define the components
        self.deflation_max_dim = deflation_max_dim          # more components than this: deflation is skipped
        self.deflation_kernel_tol = deflation_kernel_tol    # eigenvalues of E below this*||J|| are treated as kernel
        self.last_deflation = {}
        self._name = f"CG({preconditioner or 'none'}{'+defl' if deflation else ''})"

    @property
    def name(self) -> str:
        return self._name

    def solve(self, L, b, x0=None, tol=1e-10, maxiter=1000, kernel=None):
        """Dense (or sparse) matrix L, as before."""
        def make_M(kern):
            M = self._build_preconditioner(L, kern)
            self.last_deflation = {}
            if self.deflation:
                M = self._two_level(L, kern, M)
            return M
        return self._cg_run(L, L.shape[0], b, x0, tol, maxiter, kernel, make_M)

    def solve_plan(self, P, a_k, b_k, eps, rhs, x0=None, tol=1e-10, maxiter=1000, kernel=None):
        """Same linear system as solve(J, rhs) with J = [[diag(a_k), P], [P^T, diag(b_k)]] / eps,
        but J is never built: CG only needs J @ x = (a_k*x1 + P x2 , b_k*x2 + P^T x1) / eps.
        Same iterates as solve() up to round-off; saves the 4n^2 matrix (allocation, copies, scaling)
        and halves the work and the memory traffic of every CG iteration."""
        n, m = P.shape
        N = n + m
        if self.preconditioner == 'incomplete_cholesky':      # needs the explicit matrix: old path
            J = np.empty((N, N))
            J[:n, :n] = 0.0
            J[n:, n:] = 0.0
            J[:n, n:] = P
            J[n:, :n] = P.T
            J[np.arange(n), np.arange(n)] = a_k
            J[n + np.arange(m), n + np.arange(m)] = b_k
            J /= eps
            return self.solve(J, rhs, x0=x0, tol=tol, maxiter=maxiter, kernel=kernel)

        def matvec(x):
            x = np.asarray(x, dtype=float).ravel()
            x1, x2 = x[:n], x[n:]
            y = np.empty(N)
            y[:n] = a_k * x1 + P @ x2
            y[n:] = b_k * x2 + x1 @ P                          # = P^T x1, no transposed copy
            y /= eps
            return y
        A = LinearOperator((N, N), matvec=matvec, rmatvec=matvec, dtype=float)

        def make_M(kern):
            self.last_deflation = {}
            M = self._build_preconditioner_plan(P, a_k, b_k, eps, kern)
            if self.deflation:
                M = self._two_level_plan(P, a_k, b_k, eps, kern, M)
            return M
        return self._cg_run(A, N, rhs, x0, tol, maxiter, kernel, make_M)

    def _cg_run(self, A, n, b, x0, tol, maxiter, kernel, make_M):
        """CG driver shared by solve() and solve_plan(); A is a matrix or a LinearOperator."""
        if kernel is None:
            kernel = np.ones(n) / np.sqrt(n)
        kernel = kernel / np.linalg.norm(kernel)

        b_proj = b - np.dot(kernel, b) * kernel
        b_norm = np.linalg.norm(b_proj)
        if b_norm < 1e-300:
            return np.zeros(n), {
                'iterations': 0, 'residual': 0.0, 'converged': True,
                'solver': self.name, 'note': 'b in kernel, x = 0',
            }

        if x0 is not None:
            x0 = x0 - np.dot(kernel, x0) * kernel

        t0 = time.perf_counter()
        M = make_M(kernel)
        self.last_setup_time = time.perf_counter() - t0

        iter_count = [0]
        def callback(xk):
            iter_count[0] += 1

        x, info = cg(A, b_proj, x0=x0, rtol=tol, maxiter=maxiter, M=M, callback=callback)

        x = x - np.dot(kernel, x) * kernel

        residual = np.linalg.norm(A @ x - b_proj) / (b_norm + 1e-300)

        return x, {
            'iterations': int(iter_count[0]),
            'residual': float(residual),
            'converged': bool(info == 0),
            'solver': self.name,
            'scipy_info': int(info),
            'setup_time': self.last_setup_time,
            **(self.last_deflation if self.deflation else {}),
        }

    def _build_preconditioner_plan(self, P, a_k, b_k, eps, kernel):
        """Preconditioners from (P, a_k, b_k, eps) without the matrix J (same objects as _build_preconditioner)."""
        N = P.shape[0] + P.shape[1]
        if self.preconditioner is None:
            return None
        if self.preconditioner == 'jacobi':
            diag = np.concatenate([a_k, b_k]) / eps
            diag[np.abs(diag) < 1e-300] = 1.0
            return LinearOperator((N, N), matvec=lambda v: v / diag)
        if self.preconditioner == 'apxchol':
            sgn, n = self._bipartite_sign(kernel, N, "apxchol")
            if sgn is None:
                return None
            return self._apxchol_from_W(P / eps, sgn, N)       # new array: it is floored in place
        return None

    @staticmethod
    def _bipartite_sign(kernel, N, who, tail="CG without preconditioner."):
        if kernel is None:
            warnings.warn(f"{who}: kernel (sign pattern) required. {tail}")
            return None, 0
        sgn = np.where(kernel >= 0, 1.0, -1.0)
        n = int(np.sum(sgn > 0))
        if 2 * n != N or not (np.all(sgn[:n] > 0) and np.all(sgn[n:] < 0)):
            warnings.warn(f"{who}: needs a square bipartite problem (n == m) with kernel "
                          f"[1,..,1,-1,..,-1]. {tail}")
            return None, 0
        return sgn, n

    def _build_preconditioner(self, L, kernel = None):
        n = L.shape[0]

        if self.preconditioner is None:
            return None
            
        if self.preconditioner == 'jacobi':
            diag = np.diag(L).astype(float).copy()
            diag[np.abs(diag) < 1e-300] = 1.0
            return LinearOperator((n, n), matvec=lambda v: v / diag)

        if self.preconditioner == 'incomplete_cholesky':
            try:
                Lc = sp.csc_matrix(L)
                scale = float(abs(Lc).max()) if Lc.nnz else 1.0
                shift = 1e-10 * max(1.0, scale)
                ilu = spilu(Lc + shift * sp.identity(n, format='csc'))
                return LinearOperator((n, n), matvec=ilu.solve, dtype=float)
            except Exception as e:
                warnings.warn(f"Preconditioner 'incomplete_cholesky' unavailable "
                              f"({type(e).__name__}: {e}). CG without preconditioner.")
                return None
                
        if self.preconditioner == 'apxchol':
            return self._build_apxchol(L, kernel)
                
        return None

    def _build_apxchol(self, L, kernel):

        N = L.shape[0]
        if kernel is None:
            warnings.warn("apxchol: kernel (sign pattern) required. CG without preconditioner.")
            return None
        sgn = np.where(kernel >= 0, 1.0, -1.0)
        n = int(np.sum(sgn > 0))
        if 2 * n != N or not (np.all(sgn[:n] > 0) and np.all(sgn[n:] < 0)):
            warnings.warn("apxchol: needs a square bipartite problem (n == m) with kernel "
                          "[1,..,1,-1,..,-1]. CG without preconditioner.")
            return None
 
        Ld = L.toarray() if sp.issparse(L) else np.asarray(L)
        W = np.array(Ld[:n, n:], dtype=np.float64, order='C')
 
        # ---- sanity checks: this must really be S*Laplacian*S with a positive weight block
        dmax = max(float(np.abs(np.diag(Ld)).max()), 1e-300)
        ok = (W.min() >= 0
              and np.allclose(np.diag(Ld)[:n], W.sum(axis=1), rtol=1e-6, atol=1e-10 * dmax)
              and np.allclose(np.diag(Ld)[n:], W.sum(axis=0), rtol=1e-6, atol=1e-10 * dmax))
        if not ok:
            warnings.warn("apxchol: matrix is not of the form S*Laplacian*S (weights<0 or "
                          "degrees != row sums). CG without preconditioner.")
            return None
 
        return self._apxchol_from_W(W, sgn, N)

    def _get_edges(self, W):
        """Spanning-tree edges used by apxchol (CG_Solver_reuse.py overrides this)."""
        return mwsts(W, self.mwst_n_trees, self.mwst_oversample)

    def _apxchol_from_W(self, W, sgn, N):
        """apxchol preconditioner from the weight block W (n x n, modified in place by the floor)."""
        # Make sure that the graph is connected : a non-existing edge becomes an edge with mwst-floor weight
        floor = self.mwst_floor * float(W.max())
        np.maximum(W, floor, out=W)                    # in place (W is our own array)
 
        try:
            edges = self._get_edges(W)
            M_red = preconditioner(W, edges)      # apxchol on the grounded tree-union Laplacian
        except Exception as e:
            warnings.warn(f"Preconditioner 'apxchol' unavailable ({type(e).__name__}: {e}). "
                          f"CG without preconditioner.")
            return None
 
        apply_red = M_red.matvec if hasattr(M_red, 'matvec') else (lambda v: M_red @ v)
 
        def matvec(v):
            u = sgn * np.asarray(v, dtype=float).ravel()   # to Laplacian space
            u = u - u.mean()                               # project on range(L)
            z = np.zeros(N)
            z[:-1] = apply_red(u[:-1])                     # grounded solve
            z -= z.mean()                                  # = pseudo-inverse of the sparsifier
            return sgn * z                                 # back to signless space
 
        return LinearOperator((N, N), matvec=matvec, rmatvec=matvec, dtype=float)

    def _two_level(self, L, kernel, M0):
        N = L.shape[0]
        info = dict(n_components=1, deflation_dim=0)
        self.last_deflation = info
        if kernel is None:
            return M0
        sgn = np.where(kernel >= 0, 1.0, -1.0)
        n = int(np.sum(sgn > 0))
        if 2 * n != N or not (np.all(sgn[:n] > 0) and np.all(sgn[n:] < 0)):
            warnings.warn("deflation: needs a square bipartite problem with kernel [1,..,1,-1,..,-1]. Skipped.")
            return M0
        Ld = L.toarray() if sp.issparse(L) else np.asarray(L)
        W = Ld[:n, n:]                                              # view, no copy
        if W.min() < 0:
            warnings.warn("deflation: negative off-diagonal block (not a signless Laplacian). Skipped.")
            return M0

        return self._two_level_core(W, 1.0, float(np.max(np.diag(Ld))), sgn, n, N, M0, info)

    def _two_level_plan(self, P, a_k, b_k, eps, kernel, M0):
        """Same as _two_level but from (P, a_k, b_k, eps): no matrix J, no copy of P."""
        N = P.shape[0] + P.shape[1]
        info = dict(n_components=1, deflation_dim=0)
        self.last_deflation = info
        sgn, n = self._bipartite_sign(kernel, N, "deflation", tail="Skipped.")
        if sgn is None:
            return M0
        if P.min() < 0:
            warnings.warn("deflation: negative off-diagonal block (not a signless Laplacian). Skipped.")
            return M0
        maxdiag = float(max(a_k.max(), b_k.max())) / eps
        return self._two_level_core(P, 1.0 / eps, maxdiag, sgn, n, N, M0, info)

    def _two_level_core(self, W, wscale, maxdiag, sgn, n, N, M0, info):
        """Two-level correction from the weight block W (J's off-diagonal block is wscale * W)."""
        # ---- components of the graph with edges W > deflation_tol * max(W)
        B = sp.csr_matrix(W > self.deflation_tol * float(W.max()))
        ncomp, lab = connected_components(sp.bmat([[None, B], [B.T, None]], format='csr'), directed=False)
        info['n_components'] = int(ncomp)
        if ncomp == 1 or ncomp > self.deflation_max_dim:
            return M0
        ls, lt = lab[:n], lab[n:]
        Nc = np.bincount(lab, minlength=ncomp).astype(float)          # number of nodes (rows + columns) of each component

        # ---- coarse matrix: Laplacian of the quotient graph (cross-component weights), scaled by 1/sqrt(Nc)
        Hs = np.zeros((n, ncomp)); Hs[np.arange(n), ls] = 1.0
        Ht = np.zeros((n, ncomp)); Ht[np.arange(n), lt] = 1.0
        w = Hs.T @ (W @ Ht)                                         # w[c, c'] = sum of W over rows in c, columns in c'
        q = w + w.T
        np.fill_diagonal(q, 0.0)                                    # inside a component: not part of E
        E = np.diag(q.sum(axis=1)) - q
        sqN = np.sqrt(Nc)
        E = E / sqN[:, None] / sqN[None, :]
        if wscale != 1.0:
            E = E * wscale                                          # W given unscaled (plan path): J = W-blocks * wscale
        lam, U = np.linalg.eigh(E)
        scale = 2.0 * maxdiag                                       # >= ||J||
        keep = lam > max(1e-12 * float(lam[-1]), self.deflation_kernel_tol * scale)
        info['deflation_dim'] = int(keep.sum())
        Uk = U[:, keep]
        inv = 1.0 / lam[keep]

        def Vt(r):                                                  # V^T r
            return np.bincount(lab, weights=sgn * r, minlength=ncomp) / sqN

        def V(y):                                                   # V y
            return sgn * (y / sqN)[lab]

        def matvec(r):
            r = np.asarray(r, dtype=float).ravel()
            qv = Vt(r)
            u = r - V(qv)                                           # P r
            if M0 is not None:
                u = np.asarray(M0.matvec(u), dtype=float).ravel()
            u = u - V(Vt(u))                                        # P M0^-1 P r
            return u + V(Uk @ (inv * (Uk.T @ qv)))                  # + V E^+ V^T r

        return LinearOperator((N, N), matvec=matvec, rmatvec=matvec, dtype=float)
