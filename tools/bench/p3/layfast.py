"""layfast.py: laysolve.c (bin/laysolve.so, or the file named in LAYSOLVE) for laysheet.py, levels.py and bridge.py. FAST is None where it is not built: they do the same in numpy and scipy then"""
import os, ctypes, threading, numpy as np
from scipy.sparse import csr_matrix, diags, tril, triu
from scipy.sparse.linalg import splu
LIB = os.environ.get("LAYSOLVE", "bin/laysolve.so"); FAST = ctypes.CDLL(os.path.abspath(LIB)) if os.path.exists(LIB) else None; Ptr, I8 = ctypes.c_void_p, ctypes.c_int64
if FAST and not hasattr(FAST, "team"): print(f"{LIB} is older than laysolve.c: build it anew; without it from here", flush=True); FAST = None
if FAST: FAST.begin.restype = FAST.team.restype = Ptr; FAST.last.restype = FAST.told.restype = I8
at_ = lambda v: None if v is None else v.ctypes.data_as(Ptr)
def together(s, nt, f, *a): t = [threading.Thread(target=f, args=(s, i) + a) for i in range(nt)]; [v.start() for v in t]; [v.join() for v in t]   # f by nt threads at once: ctypes lets go of Python's lock
class Solver:   # laysolve.c's levels and steps by nt threads: two columns with the holds e, or one of complex numbers with the diagonal d. x, a, b, w: points and links (w complex: what a's row says of b)
    def __init__(s, x, a, b, w, e=None, d=None, nt=1):
        cx = d is not None; s.nt = nt; x, a, b, w, e, d = (None if v is None else np.ascontiguousarray(v, t) for v, t in ((x, "f8"), (a, "i4"), (b, "i4"), (w, "c8" if cx else "f4"), (e, "f8"), (d, "f8"))); s.s = Ptr(FAST.begin(nt, int(cx), ctypes.c_int64(len(x)), at_(x), at_(e), at_(d))); s.all(FAST.links, ctypes.c_int64(len(a)), at_(a), at_(b), at_(w)); s.all(FAST.levels)
        q = [Ptr() for _ in range(5)]; m = FAST.last(s.s, *map(ctypes.byref, q)); g = lambda i, t, k: np.ctypeslib.as_array(ctypes.cast(q[i], ctypes.POINTER(t)), (max(k, 1),))[:k]; P = g(0, ctypes.c_uint32, m + 1).astype("i8"); k = int(P[-1]); V = g(2, ctypes.c_float, k << cx).astype("f8"); W = csr_matrix((V.view("c16") if cx else V, g(1, ctypes.c_int32, k), P), (m, m)); s.keep = []; o = (ctypes.c_double * 2)(); s.lv = [(FAST.told(s.s, i, o), int(o[1]), round(o[0], 2)) for i in range(10) if FAST.told(s.s, i, o)]
        for c in range((1 if cx else 2) if m < 30000 else 0):   # the last level's factors; too many lots: more steps instead
            h = g(3, ctypes.c_double, m) + (0 if cx else g(4, ctypes.c_float, 2 * m)[c::2]); f = splu((diags(h + 1e-13 * h.max()) - W).tocsc()); L, U = tril(f.L, -1, "csr"), triu(f.U, 1, "csr"); r = [f.perm_r.astype("i4"), f.perm_c.astype("i4")] + [v.astype(t) for M in (L, U) for v, t in ((M.indptr, "i8"), (M.indices, "i4"), (M.data, V.dtype if not cx else "c16"))] + [1 / f.U.diagonal()]; s.keep += r; FAST.factors(s.s, c, ctypes.c_int64(m), *map(at_, r))
    def all(s, f, *a): together(s.s, s.nt, f, *a)
    def __call__(s, B, X, tol, its): B = np.ascontiguousarray(B, "f8"); X = np.array(X, "f8", order="C"); s.all(FAST.solve, at_(B), at_(X), ctypes.c_double(tol), int(its)); o = (ctypes.c_double * 2)(); return X, FAST.steps(s.s, o), list(o)
    def ask(s, x, E, H): B = np.empty(H.shape); s.all(FAST.ask, *map(at_, (x, E, H, B))); return B   # what the places are asked
    def turns(s, x, n, E, X, E0, hold):   # links off their own length and direction (median, 90 %); new directions, if hold is given
        far = np.zeros(200000, "i8"); N = None if hold is None else np.empty(E.shape); s.all(FAST.turns, *map(at_, (x, n, E, X, E0)), ctypes.c_double(hold or 0), at_(N), at_(far), ctypes.c_int64(len(far))); c = np.cumsum(far); return N, [np.searchsorted(c, c[-1] * q) * 2e-5 for q in (.5, .9)]
    def __del__(s): FAST.end(s.s)
