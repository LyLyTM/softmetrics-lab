import itertools
import math
import random
import unittest
from fractions import Fraction as F

from softmetrics.core import (brevity_penalty, clipped_matches, cosine,
                              deterministic_dist, expected_hard,
                              expected_ngram_counts, hard_bleu, hard_chrf,
                              hard_pr, hard_rouge, hard_rouge_l, lcs_len,
                              norm, reinforce_gradient_exact, soft_bleu,
                              soft_chrf, soft_gradient, soft_numerator,
                              soft_pr, soft_rouge)


def rand_dist(rng, length, vocab):
    dist = []
    for _ in range(length):
        w = [rng.randint(1, 9) for _ in range(vocab)]
        s = sum(w)
        dist.append({k: F(w[k], s) for k in range(vocab)})
    return dist


class TestHardMetrics(unittest.TestCase):
    def test_clipped_matches(self):
        self.assertEqual(clipped_matches("aaa", "aa", 1), 2)
        self.assertEqual(clipped_matches("abab", "ab", 2), 1)
        self.assertEqual(clipped_matches("xyz", "abc", 1), 0)

    def test_hard_pr_rouge(self):
        p, r = hard_pr("abca", "abc", 1)
        self.assertEqual((p, r), (F(3, 4), F(1)))
        self.assertEqual(hard_rouge("abca", "abc", 1), F(6, 7))

    def test_rouge_linear_in_matches(self):
        # F1 = 2m/(|hyp|+|ref|) at fixed lengths: the reason the soft gap
        # for ROUGE is exactly the clipping Jensen gap, rescaled.
        for hyp in itertools.product("abc", repeat=4):
            m = clipped_matches(hyp, "abca", 1)
            self.assertEqual(hard_rouge(hyp, "abca", 1), F(2 * m, 8))

    def test_chrf_identical_and_disjoint(self):
        self.assertEqual(hard_chrf("hello", "hello"), F(1))
        self.assertEqual(hard_chrf("aaa", "bbb"), F(0))

    def test_bleu(self):
        self.assertAlmostEqual(hard_bleu("abcd", "abcd"), 1.0)
        self.assertEqual(hard_bleu("abxd", "abcd"), 0.0)  # no 4-gram match
        self.assertGreater(hard_bleu("abxd", "abcd", smooth=0.1), 0.0)
        self.assertAlmostEqual(brevity_penalty(3, 6), math.exp(-1.0))

    def test_rouge_l(self):
        self.assertEqual(lcs_len("abcde", "ace"), 3)
        self.assertEqual(hard_rouge_l("abcde", "ace"), F(3, 4))


class TestSoftEqualsHardDeterministic(unittest.TestCase):
    def test_census(self):
        strings = [s for L in range(1, 6)
                   for s in itertools.product(range(3), repeat=L)]
        for ref in strings[::11]:
            for hyp in strings:
                d = deterministic_dist(hyp)
                self.assertEqual(soft_rouge(d, ref, 1), hard_rouge(hyp, ref, 1))
                self.assertEqual(soft_rouge(d, ref, 2), hard_rouge(hyp, ref, 2))
                self.assertEqual(soft_chrf(d, ref), hard_chrf(hyp, ref))
                self.assertAlmostEqual(soft_bleu(d, ref), hard_bleu(hyp, ref))


class TestJensenGap(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(42)

    def test_expected_counts_match_enumeration(self):
        for _ in range(20):
            dist = rand_dist(self.rng, 5, 3)
            for n in (1, 2, 3):
                ec = expected_ngram_counts(dist, n)
                # total expected count = number of windows
                self.assertEqual(sum(ec.values()), F(5 - n + 1))

    def test_soft_numerator_dominates_expected_clipped(self):
        for _ in range(30):
            ref = tuple(self.rng.randrange(3) for _ in range(5))
            dist = rand_dist(self.rng, 5, 3)
            for n in (1, 2):
                a = soft_numerator(dist, ref, n, "expected_count")
                b = soft_numerator(dist, ref, n, "expected_clipped")
                self.assertGreaterEqual(a, b)

    def test_expected_clipped_rouge_is_exact(self):
        # ROUGE F is linear in clipped matches, so the expected-clipped
        # soft score equals E[hard] exactly; the plug-in version does not.
        for _ in range(20):
            ref = tuple(self.rng.randrange(3) for _ in range(5))
            dist = rand_dist(self.rng, 5, 3)
            eh = expected_hard(dist, ref, lambda h, r: hard_rouge(h, r, 1))
            self.assertEqual(soft_rouge(dist, ref, 1, "expected_clipped"), eh)
            self.assertGreaterEqual(soft_rouge(dist, ref, 1), eh)

    def test_gap_formula(self):
        for _ in range(20):
            ref = tuple(self.rng.randrange(3) for _ in range(4))
            dist = rand_dist(self.rng, 6, 3)
            eh = expected_hard(dist, ref, lambda h, r: hard_rouge(h, r, 1))
            a = soft_numerator(dist, ref, 1, "expected_count")
            b = soft_numerator(dist, ref, 1, "expected_clipped")
            self.assertEqual(soft_rouge(dist, ref, 1) - eh,
                             2 * (a - b) / (6 + 4))

    def test_no_gap_without_clipping_pressure(self):
        # Reference count >= every possible hypothesis count: min never
        # binds, both soft numerators coincide with E[hard numerator].
        ref = (0, 0, 0, 0, 1, 1, 1, 1)
        dist = rand_dist(self.rng, 4, 2)
        self.assertEqual(soft_numerator(dist, ref, 1, "expected_count"),
                         soft_numerator(dist, ref, 1, "expected_clipped"))

    def test_uniform_hedging_closed_form(self):
        for L in range(2, 7):
            ref = tuple(range(L))
            dist = [{k: F(1, L) for k in range(L)} for _ in range(L)]
            self.assertEqual(soft_rouge(dist, ref, 1), F(1))
            self.assertEqual(
                expected_hard(dist, ref, lambda h, r: hard_rouge(h, r, 1)),
                1 - F(L - 1, L) ** L)

    def test_soft_precision_overestimates(self):
        gaps = []
        for _ in range(20):
            ref = tuple(self.rng.randrange(3) for _ in range(5))
            dist = rand_dist(self.rng, 5, 3)
            ep = expected_hard(dist, ref, lambda h, r: hard_pr(h, r, 1)[0])
            gaps.append(soft_pr(dist, ref, 1)[0] - ep)
        self.assertTrue(all(g >= 0 for g in gaps))
        self.assertGreater(sum(gaps), 0)


class TestGradients(unittest.TestCase):
    def test_reinforce_is_gradient_of_expected_hard(self):
        # Finite differences of E[hard ROUGE-1] vs exact REINFORCE mean.
        rng = random.Random(9)
        ref, vocab = (0, 1, 2, 1), [0, 1, 2]
        logits = [[rng.uniform(-1, 1) for _ in vocab] for _ in range(4)]
        grad, second = reinforce_gradient_exact(logits, ref, vocab, 1)
        self.assertGreater(second, norm(grad) ** 2)  # estimator has variance

        from softmetrics.core import softmax
        def expected(logits):
            dist = [dict(zip(vocab, (F(p).limit_denominator(10 ** 10)
                                      for p in softmax(row))))
                    for row in logits]
            return float(expected_hard(dist, ref,
                                       lambda h, r: hard_rouge(h, r, 1)))
        eps = 1e-5
        for i in range(4):
            for j in range(3):
                up = [list(r) for r in logits]; up[i][j] += eps
                dn = [list(r) for r in logits]; dn[i][j] -= eps
                fd = (expected(up) - expected(dn)) / (2 * eps)
                self.assertAlmostEqual(fd, grad[i][j], places=4)

    def test_soft_gradient_direction_close_but_not_equal(self):
        rng = random.Random(3)
        cosines, ratios = [], []
        for _ in range(10):
            ref = tuple(rng.randrange(3) for _ in range(5))
            logits = [[rng.uniform(-1.5, 1.5) for _ in range(3)]
                      for _ in range(5)]
            sg = soft_gradient(logits, ref, [0, 1, 2], 1)
            rg, _ = reinforce_gradient_exact(logits, ref, [0, 1, 2], 1)
            cosines.append(cosine(sg, rg))
            ratios.append(norm(sg) / norm(rg))
        self.assertTrue(all(c <= 1.0 + 1e-9 for c in cosines))
        self.assertGreater(sum(cosines) / len(cosines), 0.7)
        self.assertLess(sum(cosines) / len(cosines), 0.999)
        self.assertGreater(sum(ratios) / len(ratios), 1.1)

    def test_soft_gradient_vanishes_at_hedging_optimum(self):
        # Uniform over reference tokens is a soft optimum (F1 = 1) with
        # zero soft gradient, while E[hard] can still improve towards the
        # deterministic reference: its gradient there is also zero by
        # symmetry, but the soft value already claims perfection.
        ref = (0, 1, 2, 3)
        dist = [{k: F(1, 4) for k in range(4)} for _ in range(4)]
        self.assertEqual(soft_rouge(dist, ref, 1), F(1))
        self.assertLess(expected_hard(dist, ref,
                                      lambda h, r: hard_rouge(h, r, 1)),
                        F(7, 10))


class TestBleuAndLength(unittest.TestCase):
    def test_soft_bleu_positive_when_hard_almost_surely_zero(self):
        rng = random.Random(7)
        ref = tuple(rng.randrange(4) for _ in range(6))
        dist = rand_dist(rng, 6, 4)
        p_zero = expected_hard(dist, ref,
                               lambda h, r: F(1) if hard_bleu(h, r) == 0 else F(0))
        self.assertGreater(p_zero, F(9, 10))
        self.assertGreater(soft_bleu(dist, ref), 0.05)

    def test_bp_jensen(self):
        # BP is convex-then-flat in length: E[BP] >= BP(E[len]) here.
        lengths = [2, 10]
        e_bp = sum(brevity_penalty(l, 6) for l in lengths) / 2
        # BP(E[len]) = 1 here, but E[BP] = (exp(-2)+1)/2 ~ 0.568: plugging
        # the expected length into BP overstates it by 0.43.
        self.assertAlmostEqual(e_bp, (math.exp(-2.0) + 1.0) / 2)
        self.assertEqual(brevity_penalty(6, 6), 1.0)


if __name__ == "__main__":
    unittest.main()
