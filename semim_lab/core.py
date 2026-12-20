"""Exact finite-support analogue of semi-supervised M-estimation with
multi-source heterogeneous unlabeled data (arXiv:2612.27777).

Two layers, both standard-library only:

1. An *exact* layer.  The covariate x lives on the finite support
   {-3,...,3} with rational domain distributions, the true regression is
   quadratic, the working model is linear, and z = (x, x^2) (alpha = 2).
   Population moments, the pseudo-true parameter, the score projection,
   the asymptotic bias B_mu and covariance of Theorem 3(iii), and hence
   the asymptotic MSE of *every* subset of unlabeled domains, are exact
   Fractions.  The CMDSP proximal problem (3) is solved exactly in 1-D,
   and MST clustering uses exact squared distances.

2. A *float* layer replicating the paper's Example 1 design at p = 2
   (Gaussian covariates, six perturbed unlabeled domains) with the full
   five-step pipeline: domain summaries, MST clustering with pruning,
   CMDSP selection, weighted estimation (6), sandwich standard errors.
   Tuning constants are fixed multiples of the paper's rates
   phi_mu = sqrt(q/n0), phi_Sigma = sqrt(q^2 log q / n0) instead of the
   paper's validation split (disclosed simplification).

Loss convention: L = (1/2)(y - w.theta)^2 with w = (1, x), so the score
is s = -w(y - w.theta) and M = E[w w^T].
"""
from __future__ import annotations

import itertools
import math
import random
from fractions import Fraction

F = Fraction

SUPPORT = tuple(range(-3, 4))
# Binomial(6, 1/2) shifted to mean 0: P(x) = C(6, x+3)/64.
BASE = tuple(F(c, 64) for c in (1, 6, 15, 20, 15, 6, 1))
# 5th finite-difference weights: orthogonal to every polynomial of
# degree <= 5 on SUPPORT, so adding eps*DIFF5 preserves moments 0..5.
DIFF5 = (1, -6, 15, -20, 15, -6, 1)
# 4th finite-difference weights on x = -2..2: orthogonal to polynomials
# of degree <= 3, so base + eps*DIFF4 keeps mu_z and Cov(x, x^2) fixed
# and moves only Var(x^2) (by 24*eps): a pure covariance shift of z.
DIFF4 = (0, 1, -4, 6, -4, 1, 0)


# ----------------------------------------------------------------------
# small dense linear algebra (works for Fraction and float)
# ----------------------------------------------------------------------
def transpose(A):
    return [list(row) for row in zip(*A)]


def mat_mul(A, B):
    Bt = transpose(B)
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def mat_vec(A, v):
    return [sum(a * b for a, b in zip(row, v)) for row in A]


def vec_add(u, v):
    return [a + b for a, b in zip(u, v)]


def vec_sub(u, v):
    return [a - b for a, b in zip(u, v)]


def vec_scale(c, v):
    return [c * a for a in v]


def dot(u, v):
    return sum(a * b for a, b in zip(u, v))


def outer(u, v):
    return [[a * b for b in v] for a in u]


def mat_add(A, B):
    return [[a + b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def mat_sub(A, B):
    return [[a - b for a, b in zip(ra, rb)] for ra, rb in zip(A, B)]


def mat_scale(c, A):
    return [[c * a for a in row] for row in A]


def solve(A, b):
    """Solve A x = b by Gauss-Jordan; exact for Fraction inputs."""
    n = len(A)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if M[piv][col] == 0:
            raise ZeroDivisionError("singular matrix")
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [v / pv for v in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0:
                factor = M[r][col]
                M[r] = [v - factor * w for v, w in zip(M[r], M[col])]
    return [M[i][n] for i in range(n)]


def inverse(A):
    n = len(A)
    cols = []
    for j in range(n):
        e = [F(1) if i == j else F(0) for i in range(n)]
        cols.append(solve(A, e))
    return transpose(cols)


def det_float(A):
    n = len(A)
    M = [list(map(float, row)) for row in A]
    d = 1.0
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-300:
            return 0.0
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
            d = -d
        d *= M[col][col]
        for r in range(col + 1, n):
            factor = M[r][col] / M[col][col]
            for c in range(col, n):
                M[r][c] -= factor * M[col][c]
    return d


# ----------------------------------------------------------------------
# exact discrete design
# ----------------------------------------------------------------------
def poly_z(x, alpha=2):
    return [F(x) ** j for j in range(1, alpha + 1)]


def aug(z):
    return [F(1)] + list(z)


def tilt(base, r, s):
    """Exponential tilt: P(x) propto base(x) * r^x * s^(x^2), exact."""
    w = [p * F(r) ** x * F(s) ** (x * x) for p, x in zip(base, SUPPORT)]
    tot = sum(w)
    return tuple(v / tot for v in w)


def perturbed(base, eps):
    """base + eps * DIFF5: same moments 0..5, different distribution."""
    return tuple(p + F(eps) * d for p, d in zip(base, DIFF5))


def cov_shifted(base, eps):
    """base + eps * DIFF4: same mu_z, Var(x^2) shifted by 24*eps."""
    return tuple(p + F(eps) * d for p, d in zip(base, DIFF4))


def raw_moment(probs, k):
    return sum(p * F(x) ** k for p, x in zip(probs, SUPPORT))


def z_moments(probs, alpha=2):
    """(mu, Sigma) of z_alpha(x) under probs, exact."""
    zs = [poly_z(x, alpha) for x in SUPPORT]
    q = alpha
    mu = [sum(p * z[j] for p, z in zip(probs, zs)) for j in range(q)]
    sigma = [[sum(p * (z[i] - mu[i]) * (z[j] - mu[j])
                   for p, z in zip(probs, zs)) for j in range(q)]
             for i in range(q)]
    return mu, sigma


def aug_cov(probs, alpha=2):
    mu, sigma = z_moments(probs, alpha)
    q = alpha
    cov = [[F(0)] * (q + 1) for _ in range(q + 1)]
    for i in range(q):
        for j in range(q):
            cov[i + 1][j + 1] = sigma[i][j]
    return cov


def default_domains():
    """Seven unlabeled domains mirroring the paper's Example 1 roles.

    0 identical, 1 higher-order matched (moments 0..5 equal),
    2 small mean shift, 3 large mean shift, 4 covariance inflation,
    5 mean+covariance shift, 6 covariance shrinkage.
    """
    return [
        ("identical", BASE),
        ("higher-order", perturbed(BASE, F(1, 1000))),
        ("mean-small", tilt(BASE, F(11, 10), F(1))),
        ("mean-large", tilt(BASE, F(3, 2), F(1))),
        ("cov-inflate", cov_shifted(BASE, F(1, 50))),
        ("mean+cov", tilt(BASE, F(3, 2), F(3, 2))),
        ("cov-shrink", cov_shifted(BASE, F(-1, 50))),
    ]


class Population:
    """Population quantities under the labeled distribution BASE.

    True mean f(x) = b0 + b1 x + b2 x^2, noise variance sigma2,
    working model w = (1, x), transform z = z_alpha(x).
    """

    def __init__(self, b0=F(1), b1=F(1), b2=F(1), sigma2=F(1), alpha=2,
                 probs=BASE):
        self.b = (F(b0), F(b1), F(b2))
        self.sigma2 = F(sigma2)
        self.alpha = alpha
        self.probs = probs
        ws = [[F(1), F(x)] for x in SUPPORT]
        zs = [aug(poly_z(x, alpha)) for x in SUPPORT]
        fs = [self.b[0] + self.b[1] * x + self.b[2] * x * x for x in SUPPORT]
        self.M = [[sum(p * w[i] * w[j] for p, w in zip(probs, ws))
                   for j in range(2)] for i in range(2)]
        rhs = [sum(p * w[i] * f for p, w, f in zip(probs, ws, fs))
               for i in range(2)]
        self.theta_star = solve(self.M, rhs)
        self.Minv = inverse(self.M)
        g = [f - dot(w, self.theta_star) for w, f in zip(ws, fs)]
        self.g = g
        # E[z_aug s^T], s = -w (g + eps)
        self.Ezs = [[-sum(p * z[i] * w[j] * gg
                           for p, z, w, gg in zip(probs, zs, ws, g))
                     for j in range(2)] for i in range(alpha + 1)]
        self.Ezz = [[sum(p * z[i] * z[j] for p, z in zip(probs, zs))
                     for j in range(alpha + 1)] for i in range(alpha + 1)]
        self.A = mat_mul(inverse(self.Ezz), self.Ezs)  # (q+1) x d
        self.Ess = [[sum(p * w[i] * w[j] * (gg * gg + self.sigma2)
                          for p, w, gg in zip(probs, ws, g))
                     for j in range(2)] for i in range(2)]
        self.V_expl = mat_mul(transpose(self.A),
                              mat_mul(self.Ezz, self.A))
        self.V_delta = mat_sub(self.Ess, self.V_expl)
        self.mu0, self.Sigma0 = z_moments(probs, alpha)
        self.cov0_aug = aug_cov(probs, alpha)

    def r_vec(self, t):
        """r_t = A M^{-1} e_t of Corollary 1 (unnormalized z)."""
        e = [F(1) if i == t else F(0) for i in range(2)]
        return mat_vec(self.A, mat_vec(self.Minv, e))


def subset_mse(pop, domains, subset, n0, nk):
    """Exact asymptotic MSE (Theorem 3(iii)) for a selected subset.

    domains: list of (name, probs); subset: iterable of indices;
    nk: per-domain unlabeled sizes (same for all).  Returns dict with
    bias vector, MSE matrix, trace, per-coordinate MSE, c*, Delta_mu.
    Empty subset = supervised estimator.
    """
    subset = tuple(subset)
    if not subset:
        V = mat_add(pop.V_delta, pop.V_expl)
        mse = mat_scale(F(1, n0), mat_mul(pop.Minv, mat_mul(V, pop.Minv)))
        return {"subset": subset, "c": F(1), "bias": [F(0), F(0)],
                "mse": mse, "trace": mse[0][0] + mse[1][1],
                "coord": [mse[0][0], mse[1][1]], "Delta": None, "V": V}
    nA = nk * len(subset)
    c = F(n0, n0 + nA)
    rho = F(n0, nA)
    # weighted mean shift of z (augmented: first component 0)
    Delta = [F(0)] * (pop.alpha + 1)
    covA = [[F(0)] * (pop.alpha + 1) for _ in range(pop.alpha + 1)]
    for k in subset:
        mu_k, _ = z_moments(domains[k][1], pop.alpha)
        for j in range(pop.alpha):
            Delta[j + 1] += (mu_k[j] - pop.mu0[j]) / len(subset)
        cov_k = aug_cov(domains[k][1], pop.alpha)
        covA = mat_add(covA, mat_scale(F(1, len(subset)), cov_k))
    bias = vec_scale(-(1 - c),
                     mat_vec(pop.Minv,
                             mat_vec(transpose(pop.A), Delta)))
    V = mat_add(pop.V_delta,
                mat_add(mat_scale(c * c, pop.V_expl),
                        mat_scale((1 - c) ** 2 * rho,
                                  mat_mul(transpose(pop.A),
                                          mat_mul(covA, pop.A)))))
    mse = mat_add(outer(bias, bias),
                  mat_scale(F(1, n0),
                            mat_mul(pop.Minv, mat_mul(V, pop.Minv))))
    return {"subset": subset, "c": c, "bias": bias, "mse": mse,
            "trace": mse[0][0] + mse[1][1],
            "coord": [mse[0][0], mse[1][1]], "Delta": Delta, "V": V}


def oracle_subsets(pop, domains, n0, nk):
    """Asymptotic MSE trace of all 2^K subsets, sorted ascending."""
    K = len(domains)
    out = []
    for mask in range(2 ** K):
        subset = tuple(k for k in range(K) if mask >> k & 1)
        out.append(subset_mse(pop, domains, subset, n0, nk))
    return sorted(out, key=lambda d: d["trace"])


def breakeven_scale(pop, domains, subset, n0, nk, coord=None):
    """Scale s* of Delta_mu at which MSE(subset) = MSE(supervised).

    MSE(s) - MSE_sup = (1-c)^2 s^2 * ||M^{-1} A^T Delta||^2 - gain0
    (trace version), where gain0 is the variance gain at s = 0.
    Returns float s* (inf if no bias direction / no gain).
    """
    res = subset_mse(pop, domains, subset, n0, nk)
    sup = subset_mse(pop, domains, (), n0, nk)
    # variance part of res: trace - ||bias||^2
    if coord is None:
        var_part = res["trace"] - dot(res["bias"], res["bias"])
        gain0 = sup["trace"] - var_part
        coef = dot(res["bias"], res["bias"])  # at s = 1
    else:
        var_part = res["coord"][coord] - res["bias"][coord] ** 2
        gain0 = sup["coord"][coord] - var_part
        coef = res["bias"][coord] ** 2
    if coef <= 0:
        return math.inf
    if gain0 <= 0:
        return 0.0
    return math.sqrt(float(gain0 / coef))


def optimal_gamma(pop, domains, subset, n0, nk):
    """Optimal shrinkage gamma in theta_sup - gamma * M^{-1}A^T(zbar_A -
    zbar_0) under the linearized asymptotic MSE (trace), vs 1 - c*.

    MSE(gamma) = gamma^2 ||b||^2 + (1/n0) tr M^{-1}[V_delta +
    (1-gamma)^2 V_expl + gamma^2 rho A^T Cov_A A] M^{-1}, where
    b = M^{-1} A^T Delta_mu.  Exact Fraction minimizer.
    """
    subset = tuple(subset)
    nA = nk * len(subset)
    rho = F(n0, nA)
    Delta = [F(0)] * (pop.alpha + 1)
    covA = [[F(0)] * (pop.alpha + 1) for _ in range(pop.alpha + 1)]
    for k in subset:
        mu_k, _ = z_moments(domains[k][1], pop.alpha)
        for j in range(pop.alpha):
            Delta[j + 1] += (mu_k[j] - pop.mu0[j]) / len(subset)
        covA = mat_add(covA, mat_scale(F(1, len(subset)),
                                       aug_cov(domains[k][1], pop.alpha)))
    b = mat_vec(pop.Minv, mat_vec(transpose(pop.A), Delta))

    def tr_sandwich(V):
        W = mat_mul(pop.Minv, mat_mul(V, pop.Minv))
        return W[0][0] + W[1][1]

    q_bias = dot(b, b)
    q_expl = tr_sandwich(pop.V_expl) / n0
    q_cov = rho * tr_sandwich(
        mat_mul(transpose(pop.A), mat_mul(covA, pop.A))) / n0
    # MSE(g) = const + g^2 (q_bias + q_expl + q_cov) - 2 g q_expl
    denom = q_bias + q_expl + q_cov
    gamma_star = q_expl / denom if denom > 0 else F(0)
    c = F(n0, n0 + nA)
    return {"gamma_star": gamma_star, "one_minus_c": 1 - c,
            "q_bias": q_bias, "q_expl": q_expl, "q_cov": q_cov}


# ----------------------------------------------------------------------
# CMDSP proximal problem (3):  min_mu 1/2||mu-z0||^2 + min_k p(||mu-xi_k||)
# MCP p(t, lam) = lam t - t^2/(2a) for t <= a lam, else a lam^2 / 2.
# ----------------------------------------------------------------------
def mcp(t, lam, a):
    t, lam, a = F(t), F(lam), F(a)
    if t <= a * lam:
        return lam * t - t * t / (2 * a)
    return a * lam * lam / 2


def cmdsp_1d_exact(z0, centers, lam, a=F(3)):
    """Exact global minimizer of (3) in 1-D with rational inputs.

    For a fixed center xi at distance d, the objective along the segment
    (t = distance from xi, mu between xi and z0) is
    f(t) = (d-t)^2/2 + p(t, lam), convex on [0, a lam] since
    f'' = 1 - 1/a > 0, with stationary point t* = (d-lam)/(1-1/a).
    Candidates: t in {0, d, a lam (if < d), t* clipped}; each candidate
    mu is then scored against the full min_k objective exactly.
    Returns (mu, objective, selected_index or None).
    """
    z0, lam, a = F(z0), F(lam), F(a)
    centers = [F(c) for c in centers]
    candidates = [z0] + list(centers)
    for xi in centers:
        d = abs(z0 - xi)
        if d == 0:
            continue
        sign = F(1) if z0 > xi else F(-1)
        ts = [F(0), d]
        if a * lam < d:
            ts.append(a * lam)
        t_star = (d - lam) / (1 - 1 / a)
        if 0 <= t_star <= min(d, a * lam):
            ts.append(t_star)
        for t in ts:
            candidates.append(xi + sign * t)

    def objective(mu):
        return (mu - z0) ** 2 / 2 + min(mcp(abs(mu - xi), lam, a)
                                         for xi in centers)

    best_mu = min(candidates, key=lambda mu: (objective(mu),
                                              0 if mu in centers else 1))
    selected = None
    for i, xi in enumerate(centers):
        if best_mu == xi:
            selected = i
            break
    return best_mu, objective(best_mu), selected


def lasso_1d_exact(z0, center, lam):
    """Convex-penalty analogue: min 1/2(mu-z0)^2 + lam |mu - center|."""
    z0, center, lam = F(z0), F(center), F(lam)
    d = abs(z0 - center)
    if d <= lam:
        return center
    sign = F(1) if z0 > center else F(-1)
    return center + sign * (d - lam)


def cmdsp_float(z0, centers, lam, a=3.0):
    """Float CMDSP prox in R^q; returns (mu, selected_index or None).

    Same candidate structure as the exact 1-D solver: for each center
    the minimizer over its segment, plus z0 and the centers.
    """
    def dist(u, v):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(u, v)))

    def p(t):
        return lam * t - t * t / (2 * a) if t <= a * lam else a * lam ** 2 / 2

    def objective(mu):
        return 0.5 * dist(mu, z0) ** 2 + min(p(dist(mu, xi))
                                             for xi in centers)

    candidates = [list(z0)] + [list(xi) for xi in centers]
    for xi in centers:
        d = dist(z0, xi)
        if d == 0:
            continue
        ts = [0.0, d]
        if a * lam < d:
            ts.append(a * lam)
        t_star = (d - lam) / (1 - 1 / a)
        if 0 <= t_star <= min(d, a * lam):
            ts.append(t_star)
        for t in ts:
            candidates.append([xi[j] + (z0[j] - xi[j]) * t / d
                               for j in range(len(z0))])
    best = min(candidates, key=objective)
    selected = None
    for i, xi in enumerate(centers):
        if dist(best, xi) < 1e-9:
            selected = i
            break
    return best, selected


# ----------------------------------------------------------------------
# MST clustering (Prim) with exact squared distances
# ----------------------------------------------------------------------
def mst_edges(dist2):
    """Prim MST on a squared-distance matrix; returns [(i, j, d2)]."""
    n = len(dist2)
    if n <= 1:
        return []
    in_tree = [False] * n
    in_tree[0] = True
    edges = []
    for _ in range(n - 1):
        best = None
        for i in range(n):
            if not in_tree[i]:
                continue
            for j in range(n):
                if in_tree[j]:
                    continue
                if best is None or dist2[i][j] < best[2]:
                    best = (i, j, dist2[i][j])
        edges.append(best)
        in_tree[best[1]] = True
    return edges


def clusters_from_edges(n, edges, cut2):
    """Connected components after cutting edges with d2 > cut2."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, d2 in edges:
        if d2 <= cut2:
            parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values())


def sq_dist_matrix(points):
    return [[dot(vec_sub(u, v), vec_sub(u, v)) for v in points]
            for u in points]


# ----------------------------------------------------------------------
# weights (6), exact
# ----------------------------------------------------------------------
def weights_exact(z_aug_list, zbar_a_aug, c):
    """w_i = c + (1-c) zbar_A^T (mean z z^T)^{-1} z_i, exact Fractions."""
    n0 = len(z_aug_list)
    dim = len(z_aug_list[0])
    gram = [[sum(z[i] * z[j] for z in z_aug_list) / n0
             for j in range(dim)] for i in range(dim)]
    coef = solve(gram, list(zbar_a_aug))
    return [c + (1 - c) * dot(coef, z) for z in z_aug_list]


# ----------------------------------------------------------------------
# float pipeline: paper Example 1 at p = 2
# ----------------------------------------------------------------------
EPS_MU = (-0.01, 0.01, -0.5, 0.5, -1.0, 1.0)
EPS_SIG = (0.01, 0.01, 0.5, 0.5, 1.0, 1.0)
THETA_STAR_P2 = (3.0, 1.0, 1.0)


def _chol2(cov):
    a = math.sqrt(cov[0][0])
    b = cov[1][0] / a
    c = math.sqrt(max(cov[1][1] - b * b, 0.0))
    return ((a, 0.0), (b, c))


def _z_of_x(x):
    return [x[0], x[1], x[0] ** 2, x[1] ** 2]


def _solve_float(A, b):
    return solve([[float(v) for v in row] for row in A],
                 [float(v) for v in b])


def _wls(labeled, zbar_a, n_a):
    """Weighted estimator (6); zbar_a None -> supervised."""
    n0 = len(labeled)
    if zbar_a is None:
        c = 1.0
        weights = [1.0] * n0
    else:
        c = n0 / (n0 + n_a)
        dim = 5
        gram = [[sum(z[i] * z[j] for _, _, z in labeled) / n0
                 for j in range(dim)] for i in range(dim)]
        coef = _solve_float(gram, zbar_a)
        weights = [c + (1 - c) * dot(coef, z) for _, _, z in labeled]
    # weighted least squares on w = (1, x1, x2)
    XtX = [[0.0] * 3 for _ in range(3)]
    Xty = [0.0] * 3
    for (x, y, _), wi in zip(labeled, weights):
        w = [1.0, x[0], x[1]]
        for i in range(3):
            Xty[i] += wi * w[i] * y
            for j in range(3):
                XtX[i][j] += wi * w[i] * w[j]
    theta = _solve_float(XtX, Xty)
    return theta, weights, c


def _sandwich_se(labeled, theta, weights, c, sel_summaries):
    """Sandwich SE of Section 2.4 (no cross-fitting)."""
    n0 = len(labeled)
    # scores s_i = -w_i (y_i - w_i.theta); regress on z_aug -> Ahat
    scores = []
    for x, y, _ in labeled:
        w = [1.0, x[0], x[1]]
        r = y - dot(w, theta)
        scores.append([-w[i] * r for i in range(3)])
    dim = 5
    gram = [[sum(z[i] * z[j] for _, _, z in labeled) for j in range(dim)]
            for i in range(dim)]
    rhs = [[sum(z[i] * s[j] for (_, _, z), s in zip(labeled, scores))
            for j in range(3)] for i in range(dim)]
    gram_inv = inverse([[float(v) for v in row] for row in gram])
    Ahat = mat_mul(gram_inv, rhs)  # 5 x 3
    zbar0 = [sum(z[i] for _, _, z in labeled) / n0 for i in range(dim)]
    V1 = [[0.0] * 3 for _ in range(3)]
    V2 = [[0.0] * 3 for _ in range(3)]
    for (_, _, z), s in zip(labeled, scores):
        delta = [s[j] - sum(Ahat[i][j] * z[i] for i in range(dim))
                 for j in range(3)]
        dz = [z[i] - zbar0[i] for i in range(dim)]
        adz = [sum(Ahat[i][j] * dz[i] for i in range(dim)) for j in range(3)]
        for i in range(3):
            for j in range(3):
                V1[i][j] += delta[i] * delta[j] / n0
                V2[i][j] += c * c * adz[i] * adz[j] / n0
    V3 = [[0.0] * 3 for _ in range(3)]
    n_a = sum(nk for nk, _, _ in sel_summaries)
    if n_a > 0:
        rho = n0 / n_a
        for nk, _, cov_aug in sel_summaries:
            # Ahat^T Cov(z_aug) Ahat, Cov first row/col zero
            tmp = mat_mul(transpose(Ahat), mat_mul(cov_aug, Ahat))
            V3 = mat_add(V3, mat_scale((1 - c) ** 2 * rho * nk / n_a, tmp))
    V = mat_add(V1, mat_add(V2, V3))
    Mhat = [[sum(([1.0, x[0], x[1]])[i] * ([1.0, x[0], x[1]])[j]
                 for x, _, _ in labeled) / n0
             for j in range(3)] for i in range(3)]
    Minv = inverse(Mhat)
    cov = mat_scale(1.0 / n0, mat_mul(Minv, mat_mul(V, Minv)))
    return [math.sqrt(max(cov[i][i], 0.0)) for i in range(3)]


def _select(summaries, zbar0, S0, n0, nk, cluster=True,
            cut_mult=1.5, lam_mult=3.0, cut_mult_sig=5.0, lam_mult_sig=6.0):
    """Steps 3-4: MST clustering + CMDSP selection.  summaries is a list
    of (mean_z, cov_z) per unlabeled domain.  Returns selected indices."""
    K = len(summaries)
    q = 4
    phi_mu = math.sqrt(q / n0)
    phi_sig = math.sqrt(q * q * math.log(q) / n0)

    def cluster_summaries(items, cut):
        # items: list of vectors (flattened); returns (clusters, centers)
        if not cluster:
            return [[k] for k in range(K)], [list(v) for v in items]
        d2 = sq_dist_matrix(items)
        edges = mst_edges(d2)
        clusters = clusters_from_edges(K, edges, cut * cut)
        centers = []
        for cl in clusters:
            centers.append([sum(items[k][j] for k in cl) / len(cl)
                            for j in range(len(items[0]))])
        return clusters, centers

    means = [s[0] for s in summaries]
    covs_flat = [[s[1][i][j] for i in range(q) for j in range(q)]
                 for s in summaries]
    cl_mu, cen_mu = cluster_summaries(means, cut_mult * phi_mu)
    cl_sig, cen_sig = cluster_summaries(covs_flat, cut_mult_sig * phi_sig)
    _, sel_mu = cmdsp_float(zbar0, cen_mu, lam_mult * phi_mu)
    _, sel_sig = cmdsp_float([S0[i][j] for i in range(q) for j in range(q)],
                             cen_sig, lam_mult_sig * phi_sig)
    if sel_mu is None or sel_sig is None:
        return []
    return sorted(set(cl_mu[sel_mu]) & set(cl_sig[sel_sig]))


def simulate_example1(n0=250, nk=2000, reps=100, seed=1, cluster=True,
                      shift_scale=1.0, **sel_kw):
    """Paper Example 1 at p=2.  Returns MSE (avg over coordinates),
    bias, coverage and selection frequencies per method."""
    rng = random.Random(seed)
    K = 6
    methods = ("supervised", "pool", "proposed", "oracle")
    sq_err = {m: [0.0] * 3 for m in methods}
    err = {m: [0.0] * 3 for m in methods}
    cover = {"supervised": [0] * 3, "proposed": [0] * 3}
    sel_freq = [0] * K
    empty = 0
    L0 = _chol2([[1.0, 0.8], [0.8, 1.0]])
    domain_L = []
    for k in range(K):
        es = EPS_SIG[k] * shift_scale
        domain_L.append(_chol2([[1.0 + es, 0.8], [0.8, 1.0 + es]]))
    for _ in range(reps):
        labeled = []
        for _ in range(n0):
            u1, u2 = rng.gauss(0, 1), rng.gauss(0, 1)
            x = [L0[0][0] * u1, L0[1][0] * u1 + L0[1][1] * u2]
            y = 1 + x[0] + x[1] + x[0] ** 2 + x[1] ** 2 + rng.gauss(0, 1)
            labeled.append((x, y, [1.0] + _z_of_x(x)))
        summaries = []       # (mean_z, cov_z)
        zbar_aug_domains = []
        cov_aug_domains = []
        for k in range(K):
            em = EPS_MU[k] * shift_scale
            L = domain_L[k]
            sz = [0.0] * 4
            szz = [[0.0] * 4 for _ in range(4)]
            for _ in range(nk):
                u1, u2 = rng.gauss(0, 1), rng.gauss(0, 1)
                x = [em + L[0][0] * u1, em + L[1][0] * u1 + L[1][1] * u2]
                z = _z_of_x(x)
                for i in range(4):
                    sz[i] += z[i]
                    for j in range(4):
                        szz[i][j] += z[i] * z[j]
            mean_z = [v / nk for v in sz]
            cov_z = [[szz[i][j] / nk - mean_z[i] * mean_z[j]
                      for j in range(4)] for i in range(4)]
            summaries.append((mean_z, cov_z))
            zbar_aug_domains.append([1.0] + mean_z)
            cov_aug = [[0.0] * 5 for _ in range(5)]
            for i in range(4):
                for j in range(4):
                    cov_aug[i + 1][j + 1] = cov_z[i][j]
            cov_aug_domains.append(cov_aug)
        zbar0 = [sum(z[i] for _, _, z in labeled) / n0 for i in range(5)]
        mean0 = zbar0[1:]
        S0 = [[sum((z[i + 1] - mean0[i]) * (z[j + 1] - mean0[j])
                   for _, _, z in labeled) / n0
               for j in range(4)] for i in range(4)]
        selected = _select(summaries, mean0, S0, n0, nk,
                           cluster=cluster, **sel_kw)
        for k in selected:
            sel_freq[k] += 1
        if not selected:
            empty += 1

        def pooled(idxs):
            if not idxs:
                return None, 0
            zb = [sum(zbar_aug_domains[k][i] for k in idxs) / len(idxs)
                  for i in range(5)]
            return zb, nk * len(idxs)

        plan = {"supervised": (None, 0),
                "pool": pooled(list(range(K))),
                "proposed": pooled(selected),
                "oracle": pooled([0, 1])}
        for m in methods:
            zb, na = plan[m]
            theta, weights, c = _wls(labeled, zb, na)
            for i in range(3):
                e = theta[i] - THETA_STAR_P2[i]
                err[m][i] += e
                sq_err[m][i] += e * e
            if m in cover:
                if m == "proposed" and selected:
                    sel_sum = [(nk, None, cov_aug_domains[k])
                               for k in selected]
                else:
                    sel_sum = []
                se = _sandwich_se(labeled, theta, weights, c, sel_sum)
                for i in range(3):
                    if abs(theta[i] - THETA_STAR_P2[i]) <= 1.96 * se[i]:
                        cover[m][i] += 1
    out = {"sel_freq": [f / reps for f in sel_freq],
           "empty_freq": empty / reps, "methods": {}}
    for m in methods:
        out["methods"][m] = {
            "mse": sum(sq_err[m]) / (3 * reps),
            "mse_coord": [v / reps for v in sq_err[m]],
            "bias": [v / reps for v in err[m]],
        }
    out["coverage"] = {m: [v / reps for v in cover[m]] for m in cover}
    return out


def gbic_alpha_mc(n0=250, reps=100, seed=7):
    """GBIC choice of polynomial order alpha in {1,2,3} (Section 2.5),
    p = 2 Gaussian design of Example 1.  Returns pick frequencies and
    mean GBIC per alpha."""
    rng = random.Random(seed)
    L0 = _chol2([[1.0, 0.8], [0.8, 1.0]])
    picks = {1: 0, 2: 0, 3: 0}
    gbic_sum = {1: 0.0, 2: 0.0, 3: 0.0}
    for _ in range(reps):
        labeled = []
        for _ in range(n0):
            u1, u2 = rng.gauss(0, 1), rng.gauss(0, 1)
            x = [L0[0][0] * u1, L0[1][0] * u1 + L0[1][1] * u2]
            y = 1 + x[0] + x[1] + x[0] ** 2 + x[1] ** 2 + rng.gauss(0, 1)
            labeled.append((x, y, [1.0] + _z_of_x(x)))
        theta_sup, _, _ = _wls(labeled, None, 0)
        scores = []
        for x, y, _ in labeled:
            w = [1.0, x[0], x[1]]
            r = y - dot(w, theta_sup)
            scores.append([-w[i] * r for i in range(3)])
        gbics = {}
        for alpha in (1, 2, 3):
            Z = []
            for x, _, _ in labeled:
                row = [1.0]
                for j in range(1, alpha + 1):
                    row += [x[0] ** j, x[1] ** j]
                Z.append(row)
            dim = 2 * alpha + 1
            ZtZ = [[sum(z[i] * z[j] for z in Z) for j in range(dim)]
                   for i in range(dim)]
            ZtZ_inv = inverse(ZtZ)
            total = 0.0
            for t in range(3):
                psi = [s[t] for s in scores]
                coef = mat_vec(ZtZ_inv,
                               [sum(z[i] * p for z, p in zip(Z, psi))
                                for i in range(dim)])
                resid = [p - dot(z, coef) for z, p in zip(Z, psi)]
                rss = sum(r * r for r in resid)
                sig2 = rss / (n0 - 2 * alpha - 1)
                # G = (sig2 ZtZ)^{-1} (diag(resid) Z)^T (diag(resid) Z)
                meat = [[sum(resid[m] ** 2 * Z[m][i] * Z[m][j]
                             for m in range(n0))
                         for j in range(dim)] for i in range(dim)]
                G = mat_scale(1.0 / sig2, mat_mul(ZtZ_inv, meat))
                tr_g = sum(G[i][i] for i in range(dim))
                det_g = det_float(G)
                total += (rss / sig2 + n0 * math.log(sig2)
                          + 2 * alpha * math.log(n0)
                          + tr_g - math.log(abs(det_g))) / n0
            gbics[alpha] = total
            gbic_sum[alpha] += total
        picks[min(gbics, key=gbics.get)] += 1
    return {"pick_freq": {a: picks[a] / reps for a in picks},
            "mean_gbic": {a: gbic_sum[a] / reps for a in gbic_sum}}
