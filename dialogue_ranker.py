import argparse
import re
from collections import Counter

import numpy as np
from scipy.optimize import minimize

import partial_crf as crf


def features(seq):
    yield set()
    values = sorted({c.value for c in seq})
    ranks = {value: i for i, value in enumerate(values)}
    repeats = Counter(c.text for c in seq)
    for i, c in enumerate(seq):
        local = {f for f in c.features if not f.startswith("next~")}
        if len(seq) > 1:
            rank = ranks[c.value]
            local.add("lower_count=" + str(min(rank, 3)))
            local.add("higher_count=" + str(min(len(values) - 1 - rank, 3)))
            local.add("later_messages=" + str(min(seq[-1].message_index - c.message_index, 3)))
            if repeats[c.text] > 1:
                local.add("repeated_text")
            if i:
                local.add("rising" if c.value > seq[i-1].value else "equal_or_falling")
        yield local


def offsets(seq):
    counts = Counter(c.text for c in seq)
    return [0.] + [-np.log(counts[c.text]) for c in seq]


def normalized(scores, starts, owners):
    maxima = np.maximum.reduceat(scores, starts)
    exp = np.exp(scores - maxima[owners])
    totals = np.add.reduceat(exp, starts)
    return maxima + np.log(totals), exp / totals[owners]


def fit_ranker(sequences, labels):
    rows = [f for seq in sequences for f in features(seq)]
    freq = Counter(f for row in rows for f in row)
    vocab = {f: i for i, f in enumerate(sorted(f for f in freq if freq[f] >= 3))}
    matrix = crf.sparse_features(rows, vocab)
    transpose = matrix.T.tocsr()
    sizes = np.array([1 + len(seq) for seq in sequences])
    starts = np.cumsum(sizes) - sizes
    owners = np.repeat(np.arange(len(sizes)), sizes)
    allowed = np.concatenate([[not any(x > 0 for x in group)] + [x > 0 for x in group] for group in labels])
    base = np.concatenate([offsets(seq) for seq in sequences])

    def objective(weights):
        scores = matrix @ weights + base
        total, probabilities = normalized(scores, starts, owners)
        target, posterior = normalized(np.where(allowed, scores, -np.inf), starts, owners)
        loss = np.sum(total - target) + weights @ weights
        gradient = transpose @ (probabilities - posterior) + 2 * weights
        return loss, gradient

    result = minimize(objective, np.zeros(len(vocab)), jac=True, method="L-BFGS-B",
                      options={"maxiter": 1200, "ftol": 1e-8})
    if not result.success:
        raise RuntimeError(result.message)
    return vocab, result.x


def predict(seq, vocab, weights):
    scores = crf.sparse_features(features(seq), vocab) @ weights + offsets(seq)
    answers = {"NONE": scores[0]}
    for c, score in zip(seq, scores[1:]):
        answers[c.text] = np.logaddexp(answers.get(c.text, -np.inf), score)
    return max(answers, key=answers.get)


OFFER_ACTION = r"(?:предложить|заплатить|дать|забрать|купить|взять)"
BEFORE_RAISE = re.compile(
    rf"\b(?:(?:могу|можем|готов[аы]?|хочу|хотелось бы)\s+{OFFER_ACTION}|"
    r"предлагаю|предложу|заберу|возьму|дам|мой максимум|у меня максимум)"
    r"(?:\s+(?:за|ещ[её]|только|сейчас))*\s*[:—-]?\s*$", re.I
)
AFTER_RAISE = re.compile(
    rf"^[\s,–—-]*(?:(?:могу|можем|готов[аы]?)\s+(?:(?:сегодня|сейчас|окончательно)\s+)*"
    rf"(?:{OFFER_ACTION}|выехать|приехать)|заберу|возьму|дам|это максимум|мой максимум)\b", re.I
)
EXCLUDE_RAISE = re.compile(r"\b(?:не|доплат\w*|скидк\w*|сверху|предоплат\w*)\s+(?:\w+\s+){0,3}$", re.I)


def apply_explicit_raise(answer, seq, messages):
    if answer == "NONE":
        return answer
    original = next(c for c in seq if c.text == answer)
    best = original
    for i in range(original.message_index + 1, len(messages)):
        if messages[i]["side"]:
            continue
        text = messages[i]["text"]
        for start, end, value, _, _ in crf.expanded_amounts(text):
            if value <= best.value:
                continue
            left, right = text[:start], text[end:]
            if EXCLUDE_RAISE.search(left) or re.match(r"^\s*(?:не\b|доплат|скидк|за доставку)", right, re.I):
                continue
            if BEFORE_RAISE.search(left) or AFTER_RAISE.search(right):
                best = crf.Candidate(text[start:end], value, set(), i)
    return best.text


REFUSAL = re.compile(
    r"\s*(?:(?:здравствуйте|добрый (?:день|вечер)|привет)[\s,.!]+)?"
    r"(?:нет(?:[, ]+спасибо)?|не интересно|неинтересно|мало|слишком мало|"
    r"не готов[аы]?|не (?:отдам|продам|устраивает|подходит)|не получится)[\s.!)]*",
    re.I,
)
SHORT_RAISE_PREFIX = re.compile(
    r"\s*(?:(?:здравствуйте(?: ещё раз)?|тогда|ну|а|ладно|давайте)[\s,.!]+)*", re.I
)


def apply_refusal_raise(answer, seq, messages):
    if answer == "NONE":
        return answer
    best = next(c for c in seq if c.text == answer)
    for i in range(2, len(messages)):
        offer, reply, followup = messages[i-2:i+1]
        if offer["side"] or not reply["side"] or followup["side"]:
            continue
        if not any(c.message_index == i-2 and c.text == best.text for c in seq):
            continue
        if not REFUSAL.fullmatch(reply["text"]):
            continue
        text = followup["text"]
        for start, end, value, _, _ in crf.expanded_amounts(text):
            if (value > best.value and SHORT_RAISE_PREFIX.fullmatch(text[:start])
                    and re.fullmatch(r"[\s?!.),]*", text[end:])):
                best = crf.Candidate(text[start:end], value, set(), i)
    return best.text


def apply_counteroffer_raise(answer, seq, messages):
    if answer == "NONE":
        return answer
    best = next(c for c in seq if c.text == answer)
    for i in range(best.message_index + 2, len(messages)):
        offer, reply, followup = messages[i-2:i+1]
        if offer["side"] or not reply["side"] or followup["side"]:
            continue
        if not any(c.message_index == i-2 and c.text == best.text for c in seq):
            continue
        seller_text = reply["text"].strip().rstrip("!. ").strip()
        seller_values = [value for start, end, value, _, _ in crf.expanded_amounts(seller_text)
                         if start == 0 and end == len(seller_text)]
        if len(seller_values) != 1:
            continue
        text = followup["text"]
        for start, end, value, scale, _ in crf.expanded_amounts(text):
            if value <= best.value or not SHORT_RAISE_PREFIX.fullmatch(text[:start]):
                continue
            if not re.fullmatch(r"[\s?!.),]*", text[end:]):
                continue
            ceiling = seller_values[0]
            if (scale and seller_text.isdecimal() and 0 < ceiling < best.value
                    and best.value < ceiling * 1000 <= 2 * value):
                ceiling *= 1000
            if value <= ceiling:
                best = crf.Candidate(text[start:end], value, set(), i)
    return best.text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train")
    parser.add_argument("validation")
    parser.add_argument("--explicit-raises", action="store_true")
    parser.add_argument("--refusal-raises", action="store_true")
    parser.add_argument("--counteroffer-raises", action="store_true")
    args = parser.parse_args()
    sequences, labels = crf.training_examples(args.train, include_repeats=True)
    extra, extra_labels = crf.synthetic_examples()
    sequences.extend(extra)
    labels.extend(extra_labels)
    if args.explicit_raises or args.refusal_raises or args.counteroffer_raises:
        ranker = fit_ranker(sequences, labels)
        transitions = Counter()
        changed = []
        for row, messages in crf.read_rows(args.validation):
            seq = crf.candidates(messages, row["vertical"])
            before = predict(seq, *ranker)
            after = apply_explicit_raise(before, seq, messages)
            if args.refusal_raises or args.counteroffer_raises:
                before = after
                after = apply_refusal_raise(before, seq, messages)
            if args.counteroffer_raises:
                before = after
                after = apply_counteroffer_raise(before, seq, messages)
            target = row["target"]
            transitions[crf.outcome(target, before), crf.outcome(target, after)] += 1
            if before != after:
                changed.append((row["chat_id"], target, before, after))
        print(dict(transitions))
        for change in changed:
            print(*change, sep=" | ")
        for axis in (0, 1):
            totals = Counter()
            for pair, n in transitions.items():
                totals[pair[axis]] += n
            exact = totals["exact_price"]
            denom = 2 * exact + totals["miss"] + totals["false_price"] + 2 * totals["wrong_price"]
            print(f"Exact={exact} F1={2*exact/denom:.4%}")
        return
    baseline = crf.fit(sequences, labels, include_next=False, learn_transitions=False)
    ranker = fit_ranker(sequences, labels)
    records, validation = crf.validation_examples(args.validation)
    old = crf.evaluate(records, validation, *baseline)
    changes = Counter()
    totals = Counter()
    for (target, before), seq in zip(old, validation):
        after = predict(seq, *ranker)
        changes[crf.outcome(target, before), crf.outcome(target, after)] += 1
        totals[crf.outcome(target, after)] += 1
    print(dict(changes))
    print(dict(totals))
    exact = totals["exact_price"]
    predicted = exact + totals["wrong_price"] + totals["false_price"]
    positives = exact + totals["wrong_price"] + totals["miss"]
    print(f"Precision={exact/predicted:.4%} Recall={exact/positives:.4%} F1={2*exact/(positives+predicted):.4%}")


if __name__ == "__main__":
    main()
