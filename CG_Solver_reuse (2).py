#!/usr/bin/env python
# coding: utf-8
# CG solver with spanning-tree reuse for apxchol. Everything else (matrix-free solve_plan, deflation, ...) is inherited
# from CG_Solver.py, which must be in the same folder.
import warnings
from CG_Solver import ConjugateGradientSolver as _BaseCG
from mwst import mwsts


class ConjugateGradientSolver(_BaseCG):

    def __init__(self, preconditioner=None, mwst_n_trees=10, mwst_oversample=8, mwst_floor=1e-14, deflation=None,
                 deflation_tol=1e-8, deflation_max_dim=64, deflation_kernel_tol=1e-13, mwst_reuse=None):
        super().__init__(preconditioner, mwst_n_trees, mwst_oversample, mwst_floor, deflation, deflation_tol,
                         deflation_max_dim, deflation_kernel_tol)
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
