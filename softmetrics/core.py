"""Soft ChrF/BLEU/ROUGE by expected n-gram counts, checked exactly.

Reconstruction from the abstract of arXiv:2612.34587 only: discrete n-gram
matching is replaced by expected n-gram counts.  The hypothesis is a product
distribution over positions (each position an exact Fraction distribution
over tokens); the reference is a fixed token tuple.  Everything that can be
exact is exact (Fraction); only exp/log/square-root scores are floats.

Two soft numerators are distinguished, because the abstract's two claims
pull in different directions:

* ``expected_count`` clipping:  sum_g min(E[c_hyp(g)], c_ref(g))
  -- the literal "expected n-gram counts" plug-in.
* ``expected_clipped``:         E[sum_g min(c_hyp(g), c_ref(g))]
  -- the expectation of the hard numerator.

min is concave, so the first is always >= the second (Jensen), with equality
iff clipping never binds with uncertainty.  Precision/recall denominators are
deterministic at fixed length, so expected hard precision equals the
``expected_clipped`` soft precision exactly, while the plug-in version
overestimates it.  F-scores, BLEU's geometric mean and the brevity penalty
add their own Jensen gaps on top.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from fractions import Fraction

Dist = list[dict]  # per-position {token: Fraction probability}


def ngram_counts(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def clipped_matches(hyp, ref, n):
    hc, rc = ngram_counts(hyp, n), ngram_counts(ref, n)
    return sum(min(c, rc.get(g, 0)) for g, c in hc.items())


def hard_pr(hyp, ref, n):
    """(precision, recall) as Fractions; empty side gives 0."""
    m = clipped_matches(hyp, ref, n)
    ht = max(0, len(hyp) - n + 1)
    rt = max(0, len(ref) - n + 1)
    p = Fraction(m, ht) if ht else Fraction(0)
    r = Fraction(m, rt) if rt else Fraction(0)
    return p, r


def f_beta(p, r, beta=Fraction(1)):
    if p == 0 or r == 0:
        return Fraction(0)
    b2 = beta * beta
    return (1 + b2) * p * r / (b2 * p + r)


def hard_rouge(hyp, ref, n):
    p, r = hard_pr(hyp, ref, n)
    return f_beta(p, r)


def hard_chrf(hyp, ref, max_n=6, beta=Fraction(2)):
    """chrF-style: average precision/recall over n=1..max_n, then F_beta.

    Orders longer than both strings are skipped (standard chrF behaviour
    differs in edge cases; here it is stated explicitly).
    """
    ps, rs = [], []
    for n in range(1, max_n + 1):
        if len(hyp) < n and len(ref) < n:
            continue
        p, r = hard_pr(hyp, ref, n)
        ps.append(p)
        rs.append(r)
    if not ps:
        return Fraction(0)
    return f_beta(sum(ps) / len(ps), sum(rs) / len(rs), beta)


def brevity_penalty(hyp_len, ref_len):
    if hyp_len == 0:
        return 0.0
    if hyp_len >= ref_len:
        return 1.0
    return math.exp(1.0 - ref_len / hyp_len)


def hard_bleu(hyp, ref, max_n=4, smooth=0.0):
    """Sentence BLEU (float). smooth>0 adds it to matches and totals."""
    logs = []
    for n in range(1, max_n + 1):
        m = clipped_matches(hyp, ref, n)
        ht = max(0, len(hyp) - n + 1)
        if ht == 0:
            return 0.0
        p = (m + smooth) / (ht + smooth)
        if p == 0:
            return 0.0
        logs.append(math.log(p))
    return brevity_penalty(len(hyp), len(ref)) * math.exp(sum(logs) / len(logs))


def lcs_len(a, b):
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b):
            cur = dp[j + 1]
            dp[j + 1] = prev + 1 if x == y else max(dp[j + 1], dp[j])
            prev = cur
    return dp[-1]


def hard_rouge_l(hyp, ref):
    if not hyp or not ref:
        return Fraction(0)
    l = lcs_len(hyp, ref)
    return f_beta(Fraction(l, len(hyp)), Fraction(l, len(ref)))


# --------------------------------------------------------------------------
# Probabilistic hypothesis: exact enumeration and expected counts
# --------------------------------------------------------------------------

def enumerate_strings(dist):
    """Yield (tokens tuple, Fraction probability) over the product support."""
    pools = [sorted(d.items()) for d in dist]
    for combo in itertools.product(*pools):
        prob = Fraction(1)
        for _, p in combo:
            prob *= p
        if prob:
            yield tuple(t for t, _ in combo), prob


def expected_hard(dist, ref, score_fn):
    """E[score] exactly when score_fn returns Fraction, else float sum."""
    total = Fraction(0)
    for hyp, prob in enumerate_strings(dist):
        total += prob * score_fn(hyp, ref)
    return total


def expected_ngram_counts(dist, n):
    """E[c_hyp(g)] per n-gram, from window marginals (no enumeration)."""
    out = Counter()
    for i in range(len(dist) - n + 1):
        pools = [sorted(dist[i + k].items()) for k in range(n)]
        for combo in itertools.product(*pools):
            prob = Fraction(1)
            for _, p in combo:
                prob *= p
            if prob:
                out[tuple(t for t, _ in combo)] += prob
    return out


def soft_numerator(dist, ref, n, mode="expected_count"):
    rc = ngram_counts(ref, n)
    if mode == "expected_count":
        ec = expected_ngram_counts(dist, n)
        return Fraction(sum(min(c, Fraction(rc.get(g, 0)))
                            for g, c in ec.items()))
    if mode == "expected_clipped":
        return expected_hard(dist, ref,
                             lambda h, r: Fraction(clipped_matches(h, r, n)))
    raise ValueError(mode)


def soft_pr(dist, ref, n, mode="expected_count"):
    m = soft_numerator(dist, ref, n, mode)
    ht = max(0, len(dist) - n + 1)
    rt = max(0, len(ref) - n + 1)
    p = m / ht if ht else Fraction(0)
    r = m / rt if rt else Fraction(0)
    return p, r


def soft_rouge(dist, ref, n, mode="expected_count"):
    p, r = soft_pr(dist, ref, n, mode)
    return f_beta(p, r)


def soft_chrf(dist, ref, max_n=6, beta=Fraction(2), mode="expected_count"):
    ps, rs = [], []
    for n in range(1, max_n + 1):
        if len(dist) < n and len(ref) < n:
            continue
        p, r = soft_pr(dist, ref, n, mode)
        ps.append(p)
        rs.append(r)
    if not ps:
        return Fraction(0)
    return f_beta(sum(ps) / len(ps), sum(rs) / len(rs), beta)


def soft_bleu(dist, ref, max_n=4, smooth=0.0, mode="expected_count"):
    logs = []
    for n in range(1, max_n + 1):
        ht = max(0, len(dist) - n + 1)
        if ht == 0:
            return 0.0
        m = float(soft_numerator(dist, ref, n, mode))
        p = (m + smooth) / (ht + smooth)
        if p == 0:
            return 0.0
        logs.append(math.log(p))
    return brevity_penalty(len(dist), len(ref)) * math.exp(sum(logs) / len(logs))


def deterministic_dist(tokens):
    return [{t: Fraction(1)} for t in tokens]


# --------------------------------------------------------------------------
# Gradients: soft (analytic, float) vs exact REINFORCE expectation
# --------------------------------------------------------------------------

def softmax(logits):
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def dist_from_logits(logits, vocab):
    return [dict(zip(vocab, (Fraction(p).limit_denominator(10 ** 12)
                              for p in softmax(row)))) for row in logits]


def _soft_rouge_float(probs, ref, vocab, n):
    """Soft ROUGE-n (expected_count) from per-position probability rows."""
    rc = ngram_counts(ref, n)
    ec = Counter()
    for i in range(len(probs) - n + 1):
        pools = [list(enumerate(probs[i + k])) for k in range(n)]
        for combo in itertools.product(*pools):
            prob = 1.0
            for _, p in combo:
                prob *= p
            if prob:
                ec[tuple(vocab[j] for j, _ in combo)] += prob
    m = sum(min(c, rc.get(g, 0)) for g, c in ec.items())
    ht = max(0, len(probs) - n + 1)
    rt = max(0, len(ref) - n + 1)
    if not ht or not rt or m == 0:
        return 0.0
    p, r = m / ht, m / rt
    return 2 * p * r / (p + r)


def soft_gradient(logits, ref, vocab, n=1, eps=1e-6):
    """Central-difference gradient of soft ROUGE-n w.r.t. logits.

    The soft score is piecewise smooth (kinks where E[c] crosses the
    reference count); central differences are exact away from kinks for
    the rational pieces up to O(eps^2).
    """
    base = [softmax(row) for row in logits]
    grad = [[0.0] * len(vocab) for _ in logits]
    for i in range(len(logits)):
        for j in range(len(vocab)):
            vals = []
            for sign in (+1, -1):
                rows = [list(r) for r in logits]
                rows[i][j] += sign * eps
                probs = [softmax(r) for r in rows]
                vals.append(_soft_rouge_float(
                    [[Fraction(p).limit_denominator(10 ** 12) for p in row]
                     for row in probs], ref, vocab, n))
            grad[i][j] = (vals[0] - vals[1]) / (2 * eps)
    return grad


def reinforce_gradient_exact(logits, ref, vocab, n=1):
    """Exact E[hard_rouge * grad log pi] by enumeration = grad E[hard].

    Returns (gradient, estimator second moment E[||g_sample||^2]) where
    g_sample = score * grad log pi(sample); the variance of the one-sample
    REINFORCE estimator is second_moment - ||gradient||^2.
    """
    probs = [softmax(row) for row in logits]
    dist = [dict(zip(vocab, (Fraction(p).limit_denominator(10 ** 12)
                              for p in row))) for row in probs]
    grad = [[0.0] * len(vocab) for _ in logits]
    second = 0.0
    for hyp, prob in enumerate_strings(dist):
        score = float(hard_rouge(hyp, ref, n))
        pf = float(prob)
        gnorm2 = 0.0
        for i, tok in enumerate(hyp):
            j = vocab.index(tok)
            for k in range(len(vocab)):
                g = score * ((1.0 if k == j else 0.0) - probs[i][k])
                grad[i][k] += pf * g
                gnorm2 += g * g
        second += pf * gnorm2
    return grad, second


def cosine(a, b):
    fa = [x for row in a for x in row]
    fb = [x for row in b for x in row]
    na = math.sqrt(sum(x * x for x in fa))
    nb = math.sqrt(sum(x * x for x in fb))
    if na == 0 or nb == 0:
        return float("nan")
    return sum(x * y for x, y in zip(fa, fb)) / (na * nb)


def norm(a):
    return math.sqrt(sum(x * x for row in a for x in row))


def entropy(dist):
    return -sum(float(p) * math.log(float(p))
                for d in dist for p in d.values() if p)
