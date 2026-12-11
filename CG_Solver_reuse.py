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


from CG_Solver import LaplacianSolver          # the base class stays in your original CG_Solver.py (both files are kept)


# In[7]:


class ConjugateGradientSolver(LaplacianSolver):

    def __init__(self, preconditioner = None, mwst_n_trees=10, mwst_oversample=8, mwst_floor = 1e-14, deflation = None, deflation_tol = 1e-8,deflation_max_dim=64,
                 deflation_kernel_tol=1e-13, mwst_reuse=None):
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
        # ---- NEW: reuse of the spanning trees between linear solves (apxchol only)
        #   None    : trees recomputed at every build (unchanged behaviour)
        #   'stage' : trees computed at the first build of every epsilon stage, reused for the other Newton iterations
        #             of that stage. SinkhornNewton announces every new stage with solver.start_stage(eps).
        #   'first' : trees computed at the first build, then reused forever (only the weights W[edges] are updated)
        #   R (int) : trees recomputed every R-th build
        if not (mwst_reuse is None or mwst_reuse in ('first', 'stage')
                or (isinstance(mwst_reuse, int) and not isinstance(mwst_reuse, bool) and mwst_reuse >= 1)):
            raise ValueError(f"Unknown mwst_reuse : {mwst_reuse}. Valid : None, 'first', or an integer >= 1")
        self.mwst_reuse = mwst_reuse
        self._stage_id = 0                         # incremented by start_stage()
        self._stage_hook_used = False              # has SinkhornNewton ever called start_stage ?
        self._edges_stage = None                   # stage in which the cached trees were computed
        self.stage_eps = None
        self._edges = None
        self._edges_n = None
        self._edges_builds = 0
        self.last_trees_reused = False
        self._name = f"CG({preconditioner or 'none'}{'+defl' if deflation else ''}{'+reuse' if mwst_reuse is not None else ''})"

    @property
    def name(self) -> str:
        return self._name

    def solve(self, L, b, x0=None, tol=1e-10, maxiter=1000, kernel=None):
        n = L.shape[0]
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
        M = self._build_preconditioner(L, kernel)
        self.last_deflation = {}
        if self.deflation:                                 
            M = self._two_level(L, kernel, M)
        self.last_setup_time = time.perf_counter() - t0
    
        iter_count = [0]
        def callback(xk):
            iter_count[0] += 1
    
        x, info = cg(L, b_proj, x0=x0, rtol=tol, maxiter=maxiter, M=M, callback=callback)
    
        x = x - np.dot(kernel, x) * kernel
    
        residual = np.linalg.norm(L @ x - b_proj) / (b_norm + 1e-300)
    
        return x, {
            'iterations': int(iter_count[0]),
            'residual': float(residual),
            'converged': bool(info == 0),
            'solver': self.name,
            'scipy_info': int(info),
            'setup_time': self.last_setup_time,
            **(self.last_deflation if self.deflation else {}),           
        }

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

    def reset_trees(self):
        """Forget the cached spanning trees (call this before using the same solver object on a new problem)."""
        self._edges = None
        self._edges_n = None
        self._edges_builds = 0
        self._edges_stage = None

    def start_stage(self, eps=None):
        """Called by SinkhornNewton at the start of every epsilon stage (and so at the start of every solve):
        the spanning trees of the previous stage are no longer used when mwst_reuse='stage'."""
        self._stage_id += 1
        self._stage_hook_used = True
        self.stage_eps = eps

    def _get_edges(self, W):
        """Edges (flat indices into W) of the spanning trees used by apxchol.
        mwst_reuse=None  : mwsts is called at every build (default, unchanged).
        mwst_reuse='first': mwsts is called once; afterwards the same edges are reused, and preconditioner(W, edges)
                            simply reads the NEW weights W[edges] (the tree structure is fixed, the weights follow the plan).
        mwst_reuse='stage': the trees are computed at the first build of each epsilon stage (start_stage() was called by
                            SinkhornNewton) and reused for the remaining Newton iterations of that stage.
        mwst_reuse=R     : the trees are recomputed every R-th build."""
        reuse = self.mwst_reuse
        if reuse == 'stage':
            if not self._stage_hook_used:                 # SinkhornNewton does not announce the stages: do not reuse silently
                warnings.warn("mwst_reuse='stage' needs SinkhornNewton to call solver.start_stage(eps) at every new epsilon "
                              "(see the 2-line change in SinkhornNewton.solve). Trees are recomputed at every build.")
                self.last_trees_reused = False
                return mwsts(W, self.mwst_n_trees, self.mwst_oversample)
            if self._edges is not None and self._edges_n == W.shape[0] and self._edges_stage == self._stage_id:
                self.last_trees_reused = True
                return self._edges
            edges = mwsts(W, self.mwst_n_trees, self.mwst_oversample)
            self.last_trees_reused = False
            self._edges, self._edges_n, self._edges_stage = edges, W.shape[0], self._stage_id
            return edges
        if (reuse is not None and self._edges is not None and self._edges_n == W.shape[0]
                and (reuse == 'first' or self._edges_builds < reuse)):
            self._edges_builds += 1
            self.last_trees_reused = True
            return self._edges
        edges = mwsts(W, self.mwst_n_trees, self.mwst_oversample)
        self.last_trees_reused = False
        if reuse is not None:
            self._edges, self._edges_n, self._edges_builds = edges, W.shape[0], 1
        return edges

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
 
        # Make sure that the graph is connected : a non-existing edge becomes an edge with mwst-floor weight
        floor = self.mwst_floor * float(W.max())
        W = np.maximum(W, floor)
 
        try:
            edges = self._get_edges(W)                 # was: mwsts(W, self.mwst_n_trees, self.mwst_oversample)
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
        lam, U = np.linalg.eigh(E)
        scale = 2.0 * float(np.max(np.diag(Ld)))                    # >= ||J||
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