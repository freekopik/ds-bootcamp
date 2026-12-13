import argparse
from collections import Counter

import dialogue_ranker as rank
import partial_crf as crf


def text_features(left, right, previous):
    context = left[-18:] + ["<amount>"] + right[:18]
    features = set()
    for prefix, tokens in [("utterance", context), ("prior", crf.words(previous)[-18:])]:
        for n in (1, 2, 3):
            for i in range(len(tokens) - n + 1):
                features.add(prefix + "=" + " ".join(tokens[i:i+n]))
    for side, tokens in [("before", left[-4:]), ("after", right[:4])]:
        for word in tokens:
            padded = "^" + word + "$"
            for i in range(len(padded) - 2):
                features.add(side + "=" + padded[i:i+3])
    return features


def run(train, rows, extractor):
    seq, labels = crf.training_examples(train, include_repeats=True, text_features=extractor)
    extra, synthetic_labels = crf.synthetic_examples(text_features=extractor)
    model = rank.fit_ranker(seq + extra, labels + synthetic_labels)
    answers = []
    for row, messages in rows:
        candidates = crf.candidates(messages, row["vertical"], text_features=extractor)
        answer = rank.predict(candidates, *model)
        for rule in (rank.apply_explicit_raise, rank.apply_refusal_raise, rank.apply_counteroffer_raise):
            answer = rule(answer, candidates, messages)
        answers.append(crf.outcome(row["target"], answer))
    counts = Counter(answers)
    exact = counts["exact_price"]
    predicted = exact + counts["wrong_price"] + counts["false_price"]
    positives = exact + counts["wrong_price"] + counts["miss"]
    print(counts, f"precision={exact/predicted:.4%} recall={exact/positives:.4%} F1={2*exact/(positives+predicted):.4%}", flush=True)
    return answers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train")
    parser.add_argument("validation")
    args = parser.parse_args()
    rows = list(crf.read_rows(args.validation))
    old = run(args.train, rows, None)
    new = run(args.train, rows, text_features)
    print(Counter(zip(old, new)))


if __name__ == "__main__":
    main()