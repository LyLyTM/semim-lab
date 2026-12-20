import math
import unittest
from fractions import Fraction as F

from semim_lab.core import (
    BASE, DIFF4, DIFF5, Population, aug, breakeven_scale, cmdsp_1d_exact,
    cmdsp_float, clusters_from_edges, cov_shifted, default_domains, dot,
    gbic_alpha_mc, lasso_1d_exact, mcp, mst_edges, optimal_gamma,
    oracle_subsets, perturbed, poly_z, raw_moment, simulate_example1,
    sq_dist_matrix, subset_mse, tilt, vec_sub, weights_exact, z_moments,
)


class TestExactDesign(unittest.TestCase):
    def setUp(self):
        self.pop = Population()
        self.doms = default_domains()

    def test_base_moments(self):
        self.assertEqual(sum(BASE), 1)
        self.assertEqual(raw_moment(BASE, 1), 0)
        self.assertEqual(raw_moment(BASE, 2), F(3, 2))
        self.assertEqual(raw_moment(BASE, 4), F(6))
        self.assertEqual(self.pop.mu0, [F(0), F(3, 2)])
        self.assertEqual(self.pop.Sigma0,
                         [[F(3, 2), F(0)], [F(0), F(15, 4)]])

    def test_theta_star_and_projection(self):
        self.assertEqual(self.pop.theta_star, [F(5, 2), F(1)])
        self.assertEqual(self.pop.A,
                         [[F(3, 2), F(0)], [F(0), F(-5, 2)], [F(-1), F(0)]])
        # V_delta + V_expl = E[s s^T] exactly
        for i in range(2):
            for j in range(2):
                self.assertEqual(
                    self.pop.V_delta[i][j] + self.pop.V_expl[i][j],
                    self.pop.Ess[i][j])

    def test_higher_order_domain_matches_moments(self):
        probs = perturbed(BASE, F(1, 1000))
        self.assertTrue(all(p > 0 for p in probs))
        self.assertNotEqual(probs, BASE)
        for k in range(6):
            self.assertEqual(raw_moment(probs, k), raw_moment(BASE, k))
        self.assertNotEqual(raw_moment(probs, 6), raw_moment(BASE, 6))
        mu, sigma = z_moments(probs)
        self.assertEqual(mu, self.pop.mu0)
        self.assertEqual(sigma, self.pop.Sigma0)

    def test_cov_shift_pure(self):
        for eps in (F(1, 50), F(-1, 50)):
            probs = cov_shifted(BASE, eps)
            self.assertTrue(all(p > 0 for p in probs))
            mu, sigma = z_moments(probs)
            self.assertEqual(mu, self.pop.mu0)
            self.assertEqual(sigma[0][0], self.pop.Sigma0[0][0])
            self.assertEqual(sigma[0][1], self.pop.Sigma0[0][1])
            self.assertEqual(sigma[1][1] - self.pop.Sigma0[1][1], 24 * eps)

    def test_tilt_mean_shift_exact(self):
        mu, _ = z_moments(tilt(BASE, F(3, 2), F(1)))
        self.assertEqual(mu, [F(3, 5), F(9, 5)])

    def test_correct_specification_no_gain_no_bias(self):
        pop = Population(b2=F(0))
        self.assertTrue(all(v == 0 for row in pop.A for v in row))
        sup = subset_mse(pop, self.doms, (), 250, 2000)
        for subset in [(0, 1), (3,), tuple(range(7))]:
            res = subset_mse(pop, self.doms, subset, 250, 2000)
            self.assertEqual(res["bias"], [F(0), F(0)])
            self.assertEqual(res["trace"], sup["trace"])

    def test_homogeneous_variance_shrinkage_factor_c(self):
        # Theorem 3(ii): explained part shrinks by c = n0/(n0+N).
        res = subset_mse(self.pop, self.doms, (0,), 250, 2000)
        c = F(250, 2250)
        expect = [[self.pop.V_delta[i][j] + c * self.pop.V_expl[i][j]
                   for j in range(2)] for i in range(2)]
        self.assertEqual(res["V"], expect)
        self.assertEqual(res["bias"], [F(0), F(0)])

    def test_oracle_subset_beats_informative_via_cov_shrink(self):
        rank = oracle_subsets(self.pop, self.doms, 250, 2000)
        self.assertEqual(rank[0]["subset"], (0, 1, 4, 6))
        informative = subset_mse(self.pop, self.doms, (0, 1), 250, 2000)
        self.assertLess(rank[0]["trace"], informative["trace"])
        sup = subset_mse(self.pop, self.doms, (), 250, 2000)
        self.assertLess(informative["trace"], sup["trace"] / 2)
        pool = subset_mse(self.pop, self.doms, tuple(range(7)), 250, 2000)
        self.assertGreater(pool["trace"], 10 * sup["trace"])

    def test_cov_shrink_beneficial_inflate_costly_same_size(self):
        shrink = subset_mse(self.pop, self.doms, (0, 1, 6), 250, 2000)
        inflate = subset_mse(self.pop, self.doms, (0, 1, 4), 250, 2000)
        self.assertEqual(shrink["bias"], [F(0), F(0)])
        self.assertLess(shrink["trace"], inflate["trace"])

    def test_mean_shift_bias_direction(self):
        res = subset_mse(self.pop, self.doms, (2,), 250, 2000)
        # slope bias dominates intercept bias for the small mean shift
        self.assertGreater(abs(res["bias"][1]), 5 * abs(res["bias"][0]))

    def test_breakeven_scale(self):
        s = breakeven_scale(self.pop, self.doms, (2,), 250, 2000)
        self.assertTrue(0.5 < s < 1.0)  # already past break-even at s=1
        s2 = breakeven_scale(self.pop, self.doms, (0, 1, 2), 250, 2000)
        self.assertGreater(s2, 2.0)
        self.assertEqual(
            breakeven_scale(self.pop, self.doms, (0, 1), 250, 2000),
            math.inf)

    def test_breakeven_shrinks_with_n0(self):
        vals = [breakeven_scale(self.pop, self.doms, (0, 1, 2), n0, 8 * n0)
                for n0 in (100, 400, 1600)]
        self.assertTrue(vals[0] > vals[1] > vals[2])

    def test_optimal_gamma(self):
        hom = optimal_gamma(self.pop, self.doms, (0, 1), 250, 2000)
        self.assertEqual(hom["gamma_star"], hom["one_minus_c"])
        shifted = optimal_gamma(self.pop, self.doms, (0, 1, 2), 250, 2000)
        self.assertLess(shifted["gamma_star"], shifted["one_minus_c"])
        self.assertGreater(shifted["gamma_star"], 0)

    def test_alpha3_captures_score(self):
        # E[s|x] is cubic in x, so alpha=3 leaves only noise in delta:
        # V_delta = sigma2 * M exactly.
        pop3 = Population(alpha=3)
        for i in range(2):
            for j in range(2):
                self.assertEqual(pop3.V_delta[i][j], pop3.M[i][j])
        pop1 = Population(alpha=1)
        self.assertGreater(pop1.V_delta[0][0], self.pop.V_delta[0][0])

    def test_orthogonal_shift_slope_unbiased(self):
        # Delta orthogonal to r_1 (slope) => slope bias exactly 0.
        r = self.pop.r_vec(1)
        # Delta_aug = (0, u1, u2) with r[1] u1 + r[2] u2 = 0
        u = [F(0), -r[2], r[1]]
        self.assertEqual(dot(r, u), 0)
        # bias = -(1-c) M^{-1} A^T u ; slope component = -(1-c) r.u = 0
        from semim_lab.core import mat_vec, transpose
        bias_dir = mat_vec(self.pop.Minv,
                           mat_vec(transpose(self.pop.A), u))
        self.assertEqual(bias_dir[1], 0)
        self.assertNotEqual(bias_dir[0], 0)


class TestCmdsp(unittest.TestCase):
    def test_dead_zone(self):
        # d <= lam: pulled onto center; lam < d < a*lam: partial pull,
        # no selection; d >= a*lam: anchored at z0.
        mu, _, sel = cmdsp_1d_exact(F(0), [F(1, 2)], F(1))
        self.assertEqual((mu, sel), (F(1, 2), 0))
        mu, _, sel = cmdsp_1d_exact(F(0), [F(1)], F(1))
        self.assertEqual((mu, sel), (F(1), 0))
        for d in (F(3, 2), F(2), F(5, 2)):
            mu, _, sel = cmdsp_1d_exact(F(0), [d], F(1))
            self.assertIsNone(sel)
            self.assertTrue(0 < mu < d)
        mu, _, sel = cmdsp_1d_exact(F(0), [F(3)], F(1))
        self.assertEqual((mu, sel), (F(0), None))
        mu, _, sel = cmdsp_1d_exact(F(0), [F(4)], F(1))
        self.assertEqual((mu, sel), (F(0), None))

    def test_dead_zone_objective_beats_endpoints(self):
        mu, obj, sel = cmdsp_1d_exact(F(0), [F(2)], F(1))
        self.assertEqual(mu, F(1, 2))
        self.assertEqual(obj, F(5, 4))
        self.assertLess(obj, F(2))          # mu = z0
        self.assertLess(obj, mcp(F(0), F(1), F(3)) + F(2))  # mu = center

    def test_two_centers_nearest_wins(self):
        mu, _, sel = cmdsp_1d_exact(F(0), [F(1, 2), F(5)], F(1))
        self.assertEqual((mu, sel), (F(1, 2), 0))

    def test_lasso_always_moves(self):
        self.assertEqual(lasso_1d_exact(F(0), F(1, 2), F(1)), F(1, 2))
        mu = lasso_1d_exact(F(0), F(4), F(1))
        self.assertEqual(mu, F(1))  # still pulled 1 unit toward center

    def test_float_matches_exact_1d(self):
        for d in (0.5, 1.5, 2.0, 4.0):
            mu_e, _, sel_e = cmdsp_1d_exact(F(0), [F(d).limit_denominator()],
                                            F(1))
            mu_f, sel_f = cmdsp_float([0.0], [[d]], 1.0)
            self.assertAlmostEqual(mu_f[0], float(mu_e), places=9)
            self.assertEqual(sel_f, sel_e)


class TestMstAndWeights(unittest.TestCase):
    def test_mst_and_cut(self):
        pts = [[F(0)], [F(1)], [F(2)], [F(10)]]
        edges = mst_edges(sq_dist_matrix(pts))
        self.assertEqual(sum(e[2] for e in edges), F(1 + 1 + 64))
        clusters = clusters_from_edges(4, edges, F(4))
        self.assertEqual(clusters, [[0, 1, 2], [3]])

    def test_single_linkage_chaining(self):
        # bridge points spaced below cutoff chain far domain in
        pts = [[F(i)] for i in range(11)]
        edges = mst_edges(sq_dist_matrix(pts))
        clusters = clusters_from_edges(11, edges, F(2))
        self.assertEqual(clusters, [list(range(11))])

    def test_weights_identity(self):
        xs = [-2, -1, 0, 1, 2, 1, 0, -1]
        zlist = [aug(poly_z(x)) for x in xs]
        zbar_a = [F(1), F(1, 5), F(8, 5)]
        c = F(1, 9)
        w = weights_exact(zlist, zbar_a, c)
        self.assertEqual(sum(w) / len(w), 1)
        for j in range(3):
            lhs = sum(wi * z[j] for wi, z in zip(w, zlist)) / len(w)
            zbar0 = sum(z[j] for z in zlist) / len(zlist)
            self.assertEqual(lhs, c * zbar0 + (1 - c) * zbar_a[j])

    def test_weights_can_go_negative(self):
        xs = [-1, 0, 1, 0, -1, 1, 0, 0]
        zlist = [aug(poly_z(x)) for x in xs]
        w = weights_exact(zlist, [F(1), F(3), F(9)], F(1, 20))
        self.assertLess(min(w), 0)


class TestFloatPipeline(unittest.TestCase):
    def test_pipeline_selection_and_negative_transfer(self):
        out = simulate_example1(n0=250, nk=1000, reps=40, seed=11)
        self.assertGreater(out["sel_freq"][0], 0.8)
        self.assertGreater(out["sel_freq"][1], 0.8)
        for k in range(2, 6):
            self.assertLess(out["sel_freq"][k], 0.1)
        m = out["methods"]
        self.assertGreater(m["pool"]["mse"], 5 * m["supervised"]["mse"])
        self.assertLess(m["proposed"]["mse"], m["supervised"]["mse"])
        self.assertLess(m["oracle"]["mse"], m["supervised"]["mse"])

    def test_no_clustering_hurts_selection(self):
        clustered = simulate_example1(n0=250, nk=1000, reps=40, seed=11)
        plain = simulate_example1(n0=250, nk=1000, reps=40, seed=11,
                                  cluster=False)
        self.assertGreater(clustered["sel_freq"][0],
                           plain["sel_freq"][0] + 0.2)
        self.assertGreater(plain["empty_freq"],
                           clustered["empty_freq"] + 0.1)

    def test_small_lambda_dead_zone_empties(self):
        out = simulate_example1(n0=250, nk=1000, reps=40, seed=11,
                                lam_mult=1.0)
        self.assertGreater(out["empty_freq"], 0.3)

    def test_coverage_reasonable(self):
        out = simulate_example1(n0=500, nk=1000, reps=40, seed=5)
        for m in ("supervised", "proposed"):
            for cov in out["coverage"][m]:
                self.assertTrue(0.75 <= cov <= 1.0)

    def test_gbic_picks_alpha2_or3(self):
        out = gbic_alpha_mc(n0=250, reps=30, seed=7)
        self.assertGreater(out["pick_freq"][2] + out["pick_freq"][3], 0.7)


if __name__ == "__main__":
    unittest.main()
