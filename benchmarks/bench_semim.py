"""Benchmark 15 tables for semim-lab (exact Fraction layer + float
Example-1 pipeline).  Run: python3 benchmarks/bench_semim.py"""
import math
import os
import sys
import time
from fractions import Fraction as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from semim_lab.core import (
    BASE, Population, aug, breakeven_scale, cmdsp_1d_exact,
    clusters_from_edges, cov_shifted, default_domains, dot,
    gbic_alpha_mc, lasso_1d_exact, mst_edges, optimal_gamma,
    oracle_subsets, poly_z, simulate_example1, sq_dist_matrix,
    subset_mse, vec_sub, weights_exact, z_moments,
)


def fr(v, nd=4):
    return f"{float(v):.{nd}f}"


def main():
    t0 = time.time()
    pop = Population()
    doms = default_domains()

    print("== 1. Exact population quantities and domain moment gaps ==")
    print(f"theta* = {[str(v) for v in pop.theta_star]}, "
          f"mu0 = {[str(v) for v in pop.mu0]}")
    print(f"A = {[[str(v) for v in row] for row in pop.A]}")
    print(f"V_delta diag = {[str(pop.V_delta[i][i]) for i in range(2)]}, "
          f"V_expl diag = {[str(pop.V_expl[i][i]) for i in range(2)]}")
    for name, probs in doms:
        mu, sigma = z_moments(probs)
        dmu = math.sqrt(float(dot(vec_sub(mu, pop.mu0),
                                  vec_sub(mu, pop.mu0))))
        dsig = math.sqrt(float(sum(
            (sigma[i][j] - pop.Sigma0[i][j]) ** 2
            for i in range(2) for j in range(2))))
        print(f"  {name:14s} ||dmu||={dmu:.4f}  ||dSigma||_F={dsig:.4f}")

    print("\n== 2. Oracle subsets, exact asymptotic MSE trace "
          "(n0=250, nk=2000) ==")
    sup = subset_mse(pop, doms, (), 250, 2000)
    rank = oracle_subsets(pop, doms, 250, 2000)
    print(f"  supervised trace = {fr(sup['trace'])}")
    for r in rank[:5]:
        names = "+".join(doms[k][0] for k in r["subset"])
        print(f"  best {names:45s} {fr(r['trace'])} "
              f"ratio {fr(r['trace'] / sup['trace'], 3)}")
    for label, subset in [("informative (0,1)", (0, 1)),
                          ("informative+mean-small", (0, 1, 2)),
                          ("pool all", tuple(range(7)))]:
        r = subset_mse(pop, doms, subset, 250, 2000)
        print(f"  {label:45s} {fr(r['trace'])} "
              f"ratio {fr(r['trace'] / sup['trace'], 3)} "
              f"bias {[fr(b, 3) for b in r['bias']]}")
    print(f"  worst subset {rank[-1]['subset']} trace "
          f"{fr(rank[-1]['trace'])} ratio "
          f"{fr(rank[-1]['trace'] / sup['trace'], 1)}")

    print("\n== 3. MSE ratio vs supervised as n0 grows (nk=2000) ==")
    for n0 in (100, 250, 1000, 4000):
        s = subset_mse(pop, doms, (), n0, 2000)["trace"]
        row = []
        for subset in [(0, 1), (0, 1, 2), (2,), tuple(range(7))]:
            r = subset_mse(pop, doms, subset, n0, 2000)["trace"]
            row.append(fr(r / s, 3))
        print(f"  n0={n0:5d} informative {row[0]}  +mean-small {row[1]}"
              f"  mean-small alone {row[2]}  pool {row[3]}")

    print("\n== 4. Break-even mean-shift scale s* (informative region) ==")
    for n0 in (100, 250, 1000, 4000):
        a = breakeven_scale(pop, doms, (0, 1, 2), n0, 2000)
        b = breakeven_scale(pop, doms, (0, 1, 2), n0, 8 * n0)
        c = breakeven_scale(pop, doms, (2,), n0, 2000)
        print(f"  n0={n0:5d} s*(0,1,2; nk=2000)={a:.3f}  "
              f"s*(nk=8n0)={b:.3f}  s*(2 alone)={c:.3f}")

    print("\n== 5. Misspecification strength b2 ==")
    for b2 in (F(0), F(1, 4), F(1, 2), F(1), F(2)):
        p = Population(b2=b2)
        s = subset_mse(p, doms, (), 250, 2000)["trace"]
        inf = subset_mse(p, doms, (0, 1), 250, 2000)["trace"]
        pool = subset_mse(p, doms, tuple(range(7)), 250, 2000)
        print(f"  b2={float(b2):.2f} informative ratio {fr(inf / s, 3)}"
              f"  pool ratio {fr(pool['trace'] / s, 2)}"
              f"  pool bias {[fr(b, 3) for b in pool['bias']]}")

    print("\n== 6. Polynomial order alpha: explained score variance ==")
    for alpha in (1, 2, 3):
        p = Population(alpha=alpha)
        s = subset_mse(p, doms, (), 250, 2000)["trace"]
        inf = subset_mse(p, doms, (0, 1), 250, 2000)["trace"]
        print(f"  alpha={alpha} V_delta diag "
              f"{[fr(p.V_delta[i][i], 3) for i in range(2)]} "
              f"informative ratio {fr(inf / s, 3)}")

    print("\n== 7. Pure covariance shift eps (mu_z fixed): subset (0,1,cov) ==")
    base_inf = subset_mse(pop, doms, (0, 1), 250, 2000)["trace"]
    for eps in (F(-1, 50), F(-1, 100), F(0), F(1, 100), F(1, 50),
                F(1, 20)):
        probs = cov_shifted(BASE, eps)
        if min(probs) <= 0:
            continue
        dd = doms[:2] + [("cov", probs)]
        r = subset_mse(pop, dd, (0, 1, 2), 250, 2000)
        print(f"  eps={float(eps):+.3f} dVar(x^2)={float(24 * eps):+.2f}"
              f" trace {fr(r['trace'])} bias {[fr(b, 3) for b in r['bias']]}"
              f"  (informative pair alone {fr(base_inf)})")

    print("\n== 8. CMDSP prox regimes, exact 1-D (lam=1, a=3) ==")
    for d in (F(1, 4), F(1, 2), F(1), F(3, 2), F(2), F(5, 2), F(3), F(4)):
        mu, obj, sel = cmdsp_1d_exact(F(0), [d], F(1))
        lasso = lasso_1d_exact(F(0), d, F(1))
        print(f"  d={float(d):.2f} mu_cmdsp={str(mu):>5s} sel={sel} "
              f"obj={fr(obj, 3)}  mu_lasso={str(lasso)}")

    print("\n== 9. Lambda sensitivity, float pipeline (n0=250, nk=2000, "
          "60 reps) ==")
    for lam_mult in (0.5, 1.0, 2.0, 3.0, 6.0):
        out = simulate_example1(n0=250, nk=2000, reps=60, seed=1,
                                lam_mult=lam_mult)
        print(f"  lam_mult={lam_mult} sel0={out['sel_freq'][0]:.2f} "
              f"empty={out['empty_freq']:.2f} "
              f"MSE proposed={out['methods']['proposed']['mse']:.4f} "
              f"supervised={out['methods']['supervised']['mse']:.4f}")

    print("\n== 10. MST single-linkage chaining, exact positions ==")
    # informative pair at 0, 0.1; bridge domains every `spacing`; far
    # domain at 3.0.  Cutoff 0.35.
    for spacing in (F(1, 2), F(2, 5), F(1, 3), F(1, 4)):
        pts = [[F(0)], [F(1, 10)]]
        x = F(1, 10)
        while x + spacing < 3:
            x += spacing
            pts.append([x])
        pts.append([F(3)])
        edges = mst_edges(sq_dist_matrix(pts))
        clusters = clusters_from_edges(len(pts), edges, F(35, 100) ** 2)
        print(f"  spacing={float(spacing):.3f} n_domains={len(pts)} "
              f"clusters={clusters}")

    print("\n== 11. Float pipeline, paper Example 1 at p=2 (nk=2000, "
          "100 reps) ==")
    for n0 in (250, 500, 1000):
        out = simulate_example1(n0=n0, nk=2000, reps=100, seed=1)
        m = out["methods"]
        print(f"  n0={n0} MSE sup={m['supervised']['mse']:.4f} "
              f"pool={m['pool']['mse']:.4f} "
              f"proposed={m['proposed']['mse']:.4f} "
              f"oracle={m['oracle']['mse']:.4f} "
              f"sel={[round(v, 2) for v in out['sel_freq']]} "
              f"empty={out['empty_freq']:.2f} "
              f"cov_prop={[round(v, 2) for v in out['coverage']['proposed']]}")

    print("\n== 12. Clustering on/off (n0=250, nk=2000, 100 reps) ==")
    for cluster in (True, False):
        out = simulate_example1(n0=250, nk=2000, reps=100, seed=1,
                                cluster=cluster)
        print(f"  cluster={cluster} sel={[round(v, 2) for v in out['sel_freq']]}"
              f" empty={out['empty_freq']:.2f} "
              f"MSE proposed={out['methods']['proposed']['mse']:.4f}")

    print("\n== 13. Shift scale sweep: negative-transfer onset "
          "(n0=250, nk=2000, 60 reps) ==")
    for scale in (0.0, 0.25, 0.5, 1.0, 2.0):
        out = simulate_example1(n0=250, nk=2000, reps=60, seed=2,
                                shift_scale=scale)
        m = out["methods"]
        print(f"  scale={scale} MSE sup={m['supervised']['mse']:.4f} "
              f"pool={m['pool']['mse']:.4f} "
              f"proposed={m['proposed']['mse']:.4f} "
              f"sel={[round(v, 2) for v in out['sel_freq']]}")

    print("\n== 14. Optimal shrinkage gamma* vs 1-c*, exact ==")
    sup_trace = sup["trace"]
    for subset in [(0, 1), (0, 1, 2), (2,), tuple(range(7))]:
        g = optimal_gamma(pop, doms, subset, 250, 2000)
        denom = g["q_bias"] + g["q_expl"] + g["q_cov"]

        def mse_gamma(gamma):
            return (sup_trace - 2 * gamma * g["q_expl"]
                    + gamma * gamma * denom)

        print(f"  subset={subset} gamma*={fr(g['gamma_star'], 3)} "
              f"1-c*={fr(g['one_minus_c'], 3)} "
              f"MSE(gamma*)={fr(mse_gamma(g['gamma_star']))} "
              f"MSE(1-c*)={fr(mse_gamma(g['one_minus_c']))} "
              f"MSE(0)={fr(sup_trace)}")

    print("\n== 15. Weights (6) extremes, exact; GBIC alpha choice ==")
    xs = [-2, -1, 0, 1, 2, 1, 0, -1, 0, 1]
    zlist = [aug(poly_z(x)) for x in xs]
    for label, zbar_a in [("close", [F(1), F(1, 10), F(8, 5)]),
                          ("far", [F(1), F(3), F(9)])]:
        w = weights_exact(zlist, zbar_a, F(1, 20))
        ess = float(len(w) ** 2 / sum(v * v for v in w))
        print(f"  zbar_A {label}: min w={fr(min(w), 3)} max w={fr(max(w), 3)}"
              f" ESS={ess:.2f}/{len(w)} mean w={fr(sum(w) / len(w), 3)}")
    out = gbic_alpha_mc(n0=250, reps=100, seed=7)
    print(f"  GBIC pick freq {out['pick_freq']}")
    print(f"  GBIC mean { {a: round(v, 3) for a, v in out['mean_gbic'].items()} }")

    print(f"\ntotal {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
