"""column_noise="gaussian" against dense linear algebra (2026-12-11), CPU.

On a random problem (12 pixels in 3 columns, 4 pairs): |whiten(r)|^2 must equal r' (C + B Ca B')^-1 r, with C the
pixels' block-diagonal covariance, B the column-offset design and Ca the prior covariance built as documented; and
the whitened vector must be linear in r (so J'J is the marginalised information).
    PYTHONPATH=<worktree>/src JAX_PLATFORMS=cpu python test_column_gaussian.py
"""
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as np
import numpy as onp

from amigo.optimisation import _gaussian_factors, whiten, _solve_lower, vmap

rng = onp.random.default_rng(1)
P, cols_of_pixel = 4, onp.array([0, 0, 0, 0, 2, 2, 2, 5, 5, 5, 5, 5])
npix = len(cols_of_pixel)
present, index = onp.unique(cols_of_pixel, return_inverse=True)
n = len(present)
A = rng.normal(size=(npix, P, P))
C = onp.einsum("pab,pcb->pac", A, A) + 3 * onp.eye(P)  # pixels' covariances
lower = onp.linalg.cholesky(C)


class Exp:
    nints = 7
    frame = onp.array([5.0, 1.5, 0.4, 0.1])
    column = onp.array([2.0, 0.5, 0.1, 0.0])
    G = rng.normal(size=(80, 80))
    between = G @ G.T / 80 + 0.5 * onp.eye(80)
    column_prior = (frame, column, between)


exp = Exp()
precision = onp.linalg.inv(C)
normal = onp.zeros((n, P, P))
for p in range(npix):
    normal[index[p]] += precision[p]
factor, prior_lower = _gaussian_factors(exp, np.asarray(present), np.asarray(normal))
terms = (np.asarray(index), np.ones((npix, 1)), factor, prior_lower)

# dense truth
lag = onp.abs(onp.arange(P)[:, None] - onp.arange(P)[None])
def pd(m):
    w, v = onp.linalg.eigh(m)
    return (v * onp.maximum(w, 1e-3 * w.max())) @ v.T
Rf, Pg = pd(exp.frame[lag]), pd((exp.column / exp.column[0])[lag])
Ca = (onp.kron(onp.ones((n, n)), Rf) + onp.kron(exp.between[onp.ix_(present, present)], Pg)) / exp.nints
B = onp.zeros((npix * P, n * P))
for p in range(npix):
    B[p * P:(p + 1) * P, index[p] * P:(index[p] + 1) * P] = onp.eye(P)
Cfull = onp.zeros((npix * P, npix * P))
for p in range(npix):
    Cfull[p * P:(p + 1) * P, p * P:(p + 1) * P] = C[p]
Ctot = Cfull + B @ Ca @ B.T

worst = 0.0
for trial in range(5):
    r = rng.normal(size=(npix, P)) * 3
    got = float(np.sum(whiten(np.asarray(r), np.asarray(lower), terms) ** 2))
    want = float(r.reshape(-1) @ onp.linalg.solve(Ctot, r.reshape(-1)))
    worst = max(worst, abs(got / want - 1))
r1, r2 = rng.normal(size=(npix, P)), rng.normal(size=(npix, P))
w = lambda r: onp.asarray(whiten(np.asarray(r), np.asarray(lower), terms))
lin = onp.max(onp.abs(w(2 * r1 + 3 * r2) - 2 * w(r1) - 3 * w(r2)))
# information: J'J of the whitened map = B_p' (C + B Ca B')^-1 B_p for any linear model r = X t
X = rng.normal(size=(npix * P, 3))
J = onp.stack([w(X[:, i].reshape(npix, P)) for i in range(3)], axis=1)
info = onp.max(onp.abs(J.T @ J - X.T @ onp.linalg.solve(Ctot, X))) / onp.max(onp.abs(J.T @ J))
# flat limit: huge prior -> the 'offset' option's value
big = (exp.frame * 1e8, exp.column, exp.between * 1e8)
exp.column_prior = big
f2, l2 = _gaussian_factors(exp, np.asarray(present), np.asarray(normal))
from amigo.optimisation import solve_triangular
flat_factor = np.linalg.cholesky(np.asarray(normal))
r = rng.normal(size=(npix, P))
g_big = float(np.sum(whiten(np.asarray(r), np.asarray(lower), (np.asarray(index), np.ones((npix, 1)), f2, l2)) ** 2))
g_flat = float(np.sum(whiten(np.asarray(r), np.asarray(lower), (np.asarray(index), np.ones((npix, 1)), flat_factor)) ** 2))
print(f"chi2 relative error {worst:.1e}; linearity {lin:.1e}; information relative error {info:.1e}; "
      f"broad prior -> flat: {g_big:.6f} vs {g_flat:.6f}")
assert worst < 1e-10 and lin < 1e-10 and info < 1e-10 and abs(g_big / g_flat - 1) < 1e-5
print("OK")
