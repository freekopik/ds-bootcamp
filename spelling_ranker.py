import argparse
import re
from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

import encoder_ranker
import partial_crf as crf


def key(candidate):
    currency = next((symbol for symbol in ("$", "€") if symbol in candidate.text), "RUB")
    return candidate.value, currency


def forms(seq, anchor):
    matches = {key(c) for c in seq if c.text == anchor}
    if len(matches) != 1:
        return {}
    group = [c for c in seq if key(c) in matches]
    variants = {}
    for c in group:
        features = variants.setdefault(c.text, set())
        features.update(f for f in c.features if f.startswith(("form=", "left0=", "right0=", "vertical=")))
        features.add("shape=" + re.sub(r"\d+", "N", c.text.lower()))
        if c.text == group[0].text:
            features.add("first")
        if c.text == group[-1].text:
            features.add("last")
        if c.text.endswith("."):
            features.add("dot")
        if "currency" in c.features:
            features.add("currency")
        if "scale" in c.features:
            features.add("scale")
    return variants


def fit(path):
    pairs = []
    count = 0
    for row, messages in crf.read_rows(path):
        target = row["target"]
        if target == "NONE":
            continue
        variants = forms(crf.candidates(messages, row["vertical"]), target)
        if len(variants) < 2:
            continue
        count += 1
        for other in variants:
            if other != target:
                pairs.append((variants[target], variants[other]))
    vocab = {f: i for i, f in enumerate(sorted(set.union(*(a | b for a,b in pairs))))}
    diff = crf.sparse_features([a for a,b in pairs], vocab) - crf.sparse_features([b for a,b in pairs], vocab)

    def loss(w):
        gap = diff @ w
        return np.logaddexp(0, -gap).sum() + w @ w, 2*w - diff.T @ expit(-gap)

    result = minimize(loss, np.zeros(len(vocab)), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(result.message)
    print("Training dialogues and pairs:", count, len(pairs), flush=True)
    return vocab, result.x


REJECTION_AFTER = re.compile(
    r"^\s*[,—-]?\s*(?:(?:я|мы|мне|для меня|это|уже|всё же|все же)\s+)*"
    r"(?:не\s+(?:готов(?:а|ы)?|заберу|возьму|куплю|потяну)|дорог(?:о|овато))\b", re.I
)
REJECTION_BEFORE = re.compile(
    r"\b(?:дорог(?:о|овато)|не\s+(?:куплю|возьму|заберу|готов(?:а|ы)?\s+купить))\s+за\s*$", re.I
)


def rejected_forms(messages):
    rejected, other = set(), set()
    for message in messages:
        if message["side"]:
            continue
        text = message["text"]
        for start, end, _, _, _ in crf.expanded_amounts(text):
            left, right = text[:start], text[end:]
            clause_end = re.search(r"[.!?;\n]", right)
            question = clause_end and clause_end.group() == "?"
            negative = REJECTION_BEFORE.search(left) or REJECTION_AFTER.match(right)
            bucket = rejected if negative and not question else other
            bucket.add(text[start:end])
    return rejected - other


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train")
    parser.add_argument("validation")
    parser.add_argument("--checkpoint", default="cointegrated/rubert-tiny2")
    parser.add_argument("--rejection-penalty", action="store_true")
    args = parser.parse_args()
    args.blend = args.later_buyer = True
    vocab, weights = fit(args.train)
    changes = Counter()
    fixed = []

    def spelling(seq, before):
        after = before
        variants = forms(seq, before)
        if len(variants) > 1:
            scores = crf.sparse_features(variants.values(), vocab) @ weights
            best = list(variants)[scores.argmax()]
            if scores.max() > scores[list(variants).index(before)]:
                after = best
        return after

    def compare(row, seq, answer, mixed, messages, select):
        before = answer
        after = spelling(seq, answer)
        if args.rejection_penalty:
            before = after
            rejected = rejected_forms(messages)
            if answer in rejected or before in rejected:
                scores = {t: v - 6.0 * (t in rejected) for t, v in mixed.items()}
                after = spelling(seq, select(scores))
        target = row["target"]
        changes[crf.outcome(target, before), crf.outcome(target, after)] += 1
        if after == target and before != target:
            fixed.append(row["chat_id"])

    encoder_ranker.run(args, compare_spelling=compare)
    print(changes)
    print("Fixed IDs:", fixed)


if __name__ == "__main__":
    main()