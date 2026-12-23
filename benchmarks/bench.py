"""Eight tables: where soft (expected-count) metrics agree with, and where
they systematically depart from, the expected hard score.  Exact Fraction
enumeration throughout; floats only for exp/log scores."""
import random
import time
from fractions import Fraction as F

from softmetrics.core import (brevity_penalty, cosine, deterministic_dist,
                              entropy, expected_hard, hard_bleu, hard_chrf,
                              hard_pr, hard_rouge, norm, reinforce_gradient_exact,
                              softmax, soft_bleu, soft_chrf, soft_gradient,
                              soft_pr, soft_rouge)


def rand_dist(rng, length, vocab):
    dist = []
    for _ in range(length):
        w = [rng.randint(1, 9) for _ in range(vocab)]
        s = sum(w)
        dist.append({k: F(w[k], s) for k in range(vocab)})
    return dist


def mean(xs):
    return sum(xs) / len(xs)


def table1_deterministic():
    print("== 1. Deterministic equivalence census (alphabet 3, len<=5) ==")
    import itertools
    bad = total = 0
    strings = [s for L in range(1, 6)
               for s in itertools.product(range(3), repeat=L)]
    for ref in strings[::13]:
        for hyp in strings:
            d = deterministic_dist(hyp)
            total += 1
            if soft_rouge(d, ref, 1) != hard_rouge(hyp, ref, 1):
                bad += 1
            if soft_rouge(d, ref, 2) != hard_rouge(hyp, ref, 2):
                bad += 1
            if soft_chrf(d, ref) != hard_chrf(hyp, ref):
                bad += 1
            if abs(soft_bleu(d, ref) - hard_bleu(hyp, ref)) > 1e-12:
                bad += 1
    print(f"pairs={total} mismatches={bad} (soft == hard exactly)")


def table2_jensen_gap():
    print("\n== 2. Soft minus expected-hard gap, random distributions ==")
    rng = random.Random(1)
    for length, vocab, trials in [(4, 3, 30), (6, 4, 15), (6, 3, 15)]:
        gaps = {k: [] for k in ("P1", "F1", "F2", "chrF", "BLEU")}
        gaps_ec = []
        for _ in range(trials):
            ref = tuple(rng.randrange(vocab) for _ in range(length))
            dist = rand_dist(rng, length, vocab)
            gaps["P1"].append(float(soft_pr(dist, ref, 1)[0] - expected_hard(
                dist, ref, lambda h, r: hard_pr(h, r, 1)[0])))
            gaps["F1"].append(float(soft_rouge(dist, ref, 1) - expected_hard(
                dist, ref, lambda h, r: hard_rouge(h, r, 1))))
            gaps["F2"].append(float(soft_rouge(dist, ref, 2) - expected_hard(
                dist, ref, lambda h, r: hard_rouge(h, r, 2))))
            gaps["chrF"].append(float(soft_chrf(dist, ref) - expected_hard(
                dist, ref, lambda h, r: hard_chrf(h, r))))
            gaps["BLEU"].append(soft_bleu(dist, ref) - float(expected_hard(
                dist, ref, lambda h, r: F(hard_bleu(h, r)).limit_denominator(10 ** 9))))
            gaps_ec.append(float(soft_chrf(dist, ref, mode="expected_clipped")
                                 - expected_hard(dist, ref,
                                                 lambda h, r: hard_chrf(h, r))))
        print(f"L={length} V={vocab}: " + "  ".join(
            f"{k} mean {mean(v):+.4f} min {min(v):+.4f}" for k, v in gaps.items())
            + f"  chrF[expected_clipped] mean {mean(gaps_ec):+.4f} "
              f"range [{min(gaps_ec):+.4f},{max(gaps_ec):+.4f}]")
    # equal lengths make chrF linear (p_avg == r_avg); unequal lengths
    # expose the small F_beta Jensen gap of the expected-clipped variant
    for lh, lr in [(4, 7), (7, 4)]:
        gs = []
        for _ in range(12):
            ref = tuple(rng.randrange(3) for _ in range(lr))
            dist = rand_dist(rng, lh, 3)
            gs.append(float(soft_chrf(dist, ref, mode="expected_clipped")
                            - expected_hard(dist, ref,
                                            lambda h, r: hard_chrf(h, r))))
        print(f"chrF[expected_clipped] len {lh} vs ref {lr}: "
              f"mean {mean(gs):+.5f} range [{min(gs):+.5f},{max(gs):+.5f}]")


def table3_hedging():
    print("\n== 3. Hedging: uniform over the reference tokens ==")
    print("ref = L distinct tokens, every position uniform over them:")
    for L in range(2, 8):
        ref = tuple(range(L))
        dist = [{k: F(1, L) for k in range(L)} for _ in range(L)]
        eh1 = expected_hard(dist, ref, lambda h, r: hard_rouge(h, r, 1))
        closed = 1 - F(L - 1, L) ** L
        print(f"L={L}: soft F1={float(soft_rouge(dist, ref, 1)):.4f} "
              f"E[hard F1]={float(eh1):.4f} (closed form 1-(1-1/L)^L="
              f"{float(closed):.4f}, exact match: {eh1 == closed}) "
              f"soft F2={float(soft_rouge(dist, ref, 2)):.4f} "
              f"E[hard F2]={float(expected_hard(dist, ref, lambda h, r: hard_rouge(h, r, 2))):.4f}")
    print("limit L->inf: soft F1 stays 1, E[hard F1] -> 1-1/e = 0.6321")


def table4_gradient():
    print("\n== 4. Soft gradient vs exact REINFORCE gradient (ROUGE-1) ==")
    rng = random.Random(3)
    for length, vocab in [(4, 3), (6, 3), (6, 4)]:
        cos, ratio, var, snr1 = [], [], [], []
        for _ in range(12):
            ref = tuple(rng.randrange(vocab) for _ in range(length))
            logits = [[rng.uniform(-1.5, 1.5) for _ in range(vocab)]
                      for _ in range(length)]
            sg = soft_gradient(logits, ref, list(range(vocab)), 1)
            rg, second = reinforce_gradient_exact(logits, ref,
                                                  list(range(vocab)), 1)
            cos.append(cosine(sg, rg))
            ratio.append(norm(sg) / max(norm(rg), 1e-12))
            v = second - norm(rg) ** 2
            var.append(v)
            snr1.append(norm(rg) ** 2 / v if v > 0 else float("inf"))
        print(f"L={length} V={vocab}: cosine mean {mean(cos):.3f} min {min(cos):.3f} "
              f"|soft|/|reinforce| {mean(ratio):.2f} "
              f"1-sample REINFORCE var {mean(var):.3f} "
              f"samples for SNR=1 ~{mean([1 / s for s in snr1]):.1f}")


def table5_ascent():
    print("\n== 5. Gradient ascent from a perturbed uniform start ==")
    print("ref=(0,1,2,3); does maximising soft also maximise E[hard]?")
    rng = random.Random(5)
    for objective in ("soft", "expected-hard"):
        logits = [[rng.uniform(-0.3, 0.3) for _ in range(4)] for _ in range(4)]
        for _ in range(400):
            if objective == "soft":
                g = soft_gradient(logits, (0, 1, 2, 3), [0, 1, 2, 3], 1)
            else:
                g, _ = reinforce_gradient_exact(logits, (0, 1, 2, 3),
                                                [0, 1, 2, 3], 1)
            for i in range(4):
                for j in range(4):
                    logits[i][j] += 2.0 * g[i][j]
        probs = [softmax(r) for r in logits]
        dist = [dict(zip(range(4), (F(p).limit_denominator(10 ** 9)
                                     for p in row))) for row in probs]
        print(f"{objective:14s} end soft F1={float(soft_rouge(dist, (0,1,2,3), 1)):.4f} "
              f"E[hard F1]={float(expected_hard(dist, (0,1,2,3), lambda h, r: hard_rouge(h, r, 1))):.4f} "
              f"max-prob/pos={[round(max(r), 3) for r in probs]}")


def table6_bleu_zero():
    print("\n== 6. BLEU: hard score is almost always 0, soft is not ==")
    rng = random.Random(7)
    for length in (4, 6):
        zero, gap, gap_s = [], [], []
        for _ in range(8):
            ref = tuple(rng.randrange(4) for _ in range(length))
            dist = rand_dist(rng, length, 4)
            zero.append(float(expected_hard(
                dist, ref, lambda h, r: F(1) if hard_bleu(h, r) == 0 else F(0))))
            eb = float(expected_hard(dist, ref, lambda h, r:
                                     F(hard_bleu(h, r)).limit_denominator(10 ** 9)))
            eb_s = float(expected_hard(dist, ref, lambda h, r:
                                       F(hard_bleu(h, r, smooth=0.1)).limit_denominator(10 ** 9)))
            gap.append(soft_bleu(dist, ref) - eb)
            gap_s.append(soft_bleu(dist, ref, smooth=0.1) - eb_s)
        print(f"L={length} V=4: P(hard BLEU=0)={mean(zero):.3f} "
              f"soft-E[hard]={mean(gap):+.4f} with +0.1 smoothing {mean(gap_s):+.4f}")


def table7_temperature_bp():
    print("\n== 7. Sharpening (temperature) and brevity-penalty Jensen ==")
    rng = random.Random(11)
    for temp in (2.0, 1.0, 0.5, 0.25, 0.1):
        gaps, ents = [], []
        for _ in range(15):
            ref = tuple(rng.randrange(3) for _ in range(5))
            dist = []
            for _ in range(5):
                w = [rng.uniform(0.2, 3.0) ** (1.0 / temp) for _ in range(3)]
                s = sum(w)
                dist.append({k: F(w[k] / s).limit_denominator(10 ** 6)
                             for k in range(3)})
            gaps.append(float(soft_rouge(dist, ref, 1) - expected_hard(
                dist, ref, lambda h, r: hard_rouge(h, r, 1))))
            ents.append(entropy(dist) / 5)
        print(f"T={temp:<5} entropy/pos={mean(ents):.3f} F1 gap={mean(gaps):+.4f}")
    for lengths in ([2, 10], [4, 8], [2, 4, 6, 8, 10]):
        e_bp = mean([brevity_penalty(l, 6) for l in lengths])
        bp_e = brevity_penalty(mean(lengths), 6)
        print(f"lengths {lengths} ref 6: E[BP]={e_bp:.4f} BP(E[len])={bp_e:.4f}")


def table8_cost_correlation():
    print("\n== 8. Cost scaling and correlation blindness ==")
    for length, vocab in [(6, 4), (8, 4), (10, 8), (20, 32)]:
        states = vocab ** length
        soft_ops = sum((length - n + 1) * vocab ** n for n in range(1, 5))
        print(f"L={length} V={vocab}: enumeration states={states:.3g} "
              f"soft window terms (n<=4)={soft_ops:.3g} ratio={states/soft_ops:.3g}")
    ref = ("a", "b")
    couplings = {
        "independent": {("a", "a"): F(1, 4), ("a", "b"): F(1, 4),
                        ("b", "a"): F(1, 4), ("b", "b"): F(1, 4)},
        "anti-correlated": {("a", "b"): F(1, 2), ("b", "a"): F(1, 2)},
        "perfectly correlated": {("a", "a"): F(1, 2), ("b", "b"): F(1, 2)},
    }
    print("same uniform marginals, ref=(a,b):")
    for name, joint in couplings.items():
        from softmetrics.core import clipped_matches
        e1 = sum(p * clipped_matches(h, ref, 1) for h, p in joint.items())
        e2 = sum(p * clipped_matches(h, ref, 2) for h, p in joint.items())
        print(f"  {name:22s} E[clipped unigrams]={e1}  E[clipped bigrams]={e2}")


if __name__ == "__main__":
    t0 = time.time()
    table1_deterministic()
    table2_jensen_gap()
    table3_hedging()
    table4_gradient()
    table5_ascent()
    table6_bleu_zero()
    table7_temperature_bp()
    table8_cost_correlation()
    print(f"\n(total {time.time() - t0:.1f}s)")
