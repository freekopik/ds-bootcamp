import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from itertools import accumulate

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit

import regex_baseline as baseline
from amount_parser import expanded_amounts, legacy_amounts


@dataclass
class Candidate:
    text: str
    value: Decimal
    features: set[str]
    message_index: int = 0


TOKEN = re.compile(r"<[^>]*>|[^\W\d_]+|\d+|[^\w\s]", re.UNICODE)


def words(text):
    return ["NUM" if w.isdecimal() else w.lower() for w in TOKEN.findall(text)]


def candidates(messages, vertical, parser=expanded_amounts, text_features=None):
    result = []
    for i, message in enumerate(messages):
        if message["side"]:
            continue
        text = message["text"]
        previous = messages[i - 1]["text"] if i else ""
        following = messages[i + 1]["text"] if i + 1 < len(messages) else ""
        for pos, end, value, scale, currency in parser(text):
            span = text[pos:end]
            left = words(text[:pos])
            right = words(text[end:])
            local = {"bias", "vertical=" + vertical, "magnitude=" + str(value.adjusted())}
            if not left:
                local.add("first_token")
            if not right:
                local.add("last_token")
            if i == 0:
                local.add("opening")
            if scale:
                local.add("scale")
            if currency:
                local.add("currency")
            if span.isdecimal():
                local.add("digits=" + str(len(span)))
                if span.endswith("0"):
                    local.add("round")
            else:
                local.add("form=" + re.sub(r"\d+", "N", span.lower()))
            for side, context in [("left", left[::-1]), ("right", right)]:
                for offset, word in enumerate(context[:3]):
                    local.add(f"{side}{offset}={word}")
                for word in context[:10]:
                    local.add(f"{side}~{word[:5]}")
            for role, nearby in [("previous", previous), ("next", following)]:
                for word in words(nearby)[:24]:
                    local.add(f"{role}~{word[:5]}")
            if text_features is not None:
                local.update(text_features(left, right, previous))
            result.append(Candidate(span, value, local, i))
    if result:
        result[0].features.add("first_candidate")
        result[-1].features.add("last_candidate")
    return result


def read_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            yield row, json.loads(row["payload"])


REPEATED_MATCH = 2


def training_examples(path, include_repeats=False, parser=expanded_amounts, text_features=None):
    sequences, constraints = [], []
    counts = Counter()
    for row, messages in read_rows(path):
        spans = candidates(messages, row["vertical"], parser, text_features)
        target = row["target"]
        if not spans:
            counts["no_candidates"] += 1
            continue
        if target == "NONE":
            labels = [0] * len(spans)
            counts["negative"] += 1
        else:
            hits = [j for j, candidate in enumerate(spans) if candidate.text == target]
            if not hits or (len(hits) > 1 and not include_repeats):
                counts["ambiguous" if hits else "unaligned"] += 1
                continue
            labels = [-1] * len(spans)
            if len(hits) == 1:
                labels[hits[0]] = 1
                counts["positive"] += 1
            else:
                for index in hits:
                    labels[index] = REPEATED_MATCH
                counts["repeated_positive"] += 1
        sequences.append(spans)
        constraints.append(labels)
    print("Training dialogues:", dict(sorted(counts.items())), flush=True)
    return sequences, constraints


def synthetic_examples(text_features=None):
    cases = [
        ("Goods", ["250₽", "400 рублей", "650", "900р", "1200", "1800 ₽"], [
            "По обмену могу сверху {other} доплатить.",
            "Если отправите курьером, добавлю {other} за доставку.",
            "За комплект предлагаю {price}, а за упаковку готов сверху {other} доплатить.",
            "Доплата за пересылку {other}, сам товар возьму за {price}.",
        ]),
        ("Goods", ["8", "10", "12", "15", "18", "20"], [
            "К вам после {other} часов можно подъехать?",
            "Буду к {other} часам, получится передать заказ?",
            "К {other} часам подъеду. За товар предлагаю {price}.",
            "За {price} заберу, после {other} часов буду на месте.",
        ]),
        ("Realty", ["6", "9", "11", "12", "18", "24"], [
            "Договор {other} мес с продлением оформляете?",
            "На {other} месяцев договор можно заключить?",
            "Договор на {other} месяцев устроит, бюджет {price} в месяц.",
            "За {price} в месяц сниму. Срок договора {other} мес.",
        ]),
        ("Goods", ["718040", "932815", "6417280", "508330", "7418629", "20846350"], [
            "Нужен ремкомплект маркировки RKT-{other}.",
            "Подскажите, в наличии пульт с артикулом RC-{other}?",
            "За блок BX-{other} могу предложить {price}.",
            "За {price} заберу. Уточните, это модель KZ-{other}?",
        ]),
    ]
    prices = ["3500", "4200 ₽", "6000р", "8500 рублей", "12 тысяч", "15000"]
    rents = ["18000", "23500 ₽", "26000р", "32000 рублей", "45 тысяч", "58000"]
    sequences, constraints = [], []
    for vertical, distractors, templates in cases:
        for index, template in enumerate(templates):
            for j, other in enumerate(distractors):
                price = (rents if vertical == "Realty" else prices)[(j + index) % len(prices)]
                text = template.format(other=other, price=price)
                spans = candidates([{"side": False, "text": text}], vertical, legacy_amounts, text_features)
                expected = [other, price] if "{price}" in template else [other]
                if sorted(c.text for c in spans) != sorted(expected):
                    raise ValueError(f"Synthetic labels do not match parsed spans: {text}")
                sequences.append(spans)
                constraints.append([int(c.text == price) for c in spans])
    return sequences, constraints


def transition_features(previous, current):
    if previous is None:
        return set()
    distance = current.message_index - previous.message_index
    gap = "same" if distance == 0 else "consecutive" if distance == 1 else "apart"
    if previous.value == current.value:
        change = "equal"
    elif ("scale" in current.features) != ("scale" in previous.features) or previous.value <= 0:
        change = "unknown"
    elif abs(current.value - previous.value) <= previous.value * Decimal("0.25"):
        change = "small_rise" if current.value > previous.value else "small_drop"
    else:
        change = "large_rise" if current.value > previous.value else "large_drop"
    features = {"intercept", "gap=" + gap, "change=" + change, gap + "/" + change}
    for prefix in ("макси", "бюдже", "предел", "готов", "забер", "сосед", "объяв", "магаз", "стоит"):
        if "left~" + prefix[:5] in current.features or "right~" + prefix[:5] in current.features:
            features.update(("cue=" + prefix, change + "/" + prefix))
    return features


def transition_rows(sequences):
    return [transition_features(seq[i - 1] if i else None, candidate)
            for seq in sequences for i, candidate in enumerate(seq)]


def sparse_features(rows, vocabulary):
    indices, pointers = [], [0]
    for features in rows:
        indices.extend(sorted(vocabulary[f] for f in features if f in vocabulary))
        pointers.append(len(indices))
    return csr_matrix((np.ones(len(indices)), indices, pointers),
                      shape=(len(pointers) - 1, len(vocabulary)))


def feature_matrix(sequences, vocabulary):
    return sparse_features((c.features for seq in sequences for c in seq), vocabulary)


def partition(scores, labels, coupling, per_sequence=False):
    batch, length = scores.shape
    contextual = np.ndim(coupling) == 2
    log_zero = np.zeros(batch)
    log_one = np.full(batch, -np.inf)
    previous_odds = []
    total = np.zeros(batch)
    for j in range(length):
        previous_odds.append(log_one - log_zero)
        zero = np.logaddexp(log_zero, log_one)
        edge = coupling[:, j] if contextual else coupling
        one = scores[:, j] + np.logaddexp(log_zero, log_one + edge)
        zero = np.where(labels[:, j] == 1, -np.inf, zero)
        one = np.where(labels[:, j] == 0, -np.inf, one)
        normalizer = np.logaddexp(zero, one)
        total += normalizer
        log_zero, log_one = zero - normalizer, one - normalizer
    marginal = np.exp(log_one)
    node_counts = np.empty_like(scores)
    pair_count = np.zeros_like(scores) if contextual else np.zeros(batch)
    for j in reversed(range(length)):
        node_counts[:, j] = marginal
        edge = coupling[:, j] if contextual else coupling
        joint = marginal * expit(previous_odds[j] + edge)
        if contextual:
            pair_count[:, j] = joint
        else:
            pair_count += joint
        marginal = joint + (1 - marginal) * expit(previous_odds[j])
    if per_sequence:
        return total, node_counts, pair_count
    return total.sum(), node_counts, pair_count if contextual else pair_count.sum()


def first_hit_alternatives(labels):
    owners, alternatives = [], []
    for row, observed in enumerate(labels):
        matches = np.flatnonzero(observed == REPEATED_MATCH)
        allowed = np.where(observed == REPEATED_MATCH, -1, observed)
        for index in matches:
            allowed[index] = 1
            owners.append(row)
            alternatives.append(allowed.copy())
            allowed[index] = 0
    return np.array(owners), np.stack(alternatives)


def union_partition(scores, alternatives, coupling):
    owners, constraints = alternatives
    contextual = np.ndim(coupling) == 2
    edges = coupling[owners] if contextual else coupling
    log_mass, nodes, pairs = partition(scores[owners], constraints, edges, per_sequence=True)
    total = np.full(len(scores), -np.inf)
    np.logaddexp.at(total, owners, log_mass)
    probability = np.exp(log_mass - total[owners])
    expected_nodes = np.zeros_like(scores)
    np.add.at(expected_nodes, owners, probability[:, None] * nodes)
    if contextual:
        expected_pairs = np.zeros_like(scores)
        np.add.at(expected_pairs, owners, probability[:, None] * pairs)
    else:
        expected_pairs = probability @ pairs
    return total.sum(), expected_nodes, expected_pairs


def fit(sequences, constraints, include_next, learn_transitions=True, contextual=False):
    frequencies = Counter(f for seq in sequences for c in seq for f in c.features)
    features = sorted(
        feature for feature, count in frequencies.items()
        if count >= 3 and (include_next or not feature.startswith("next~"))
    )
    vocabulary = {feature: i for i, feature in enumerate(features)}
    matrix = feature_matrix(sequences, vocabulary)
    transpose = matrix.T.tocsr()
    split = len(vocabulary)
    edge_count = 1
    if contextual:
        rows = transition_rows(sequences)
        counts = Counter(f for row in rows for f in row)
        edge_vocabulary = {f: i for i, f in enumerate(sorted(f for f in counts if counts[f] >= 3))}
        edge_matrix = sparse_features(rows, edge_vocabulary)
        edge_transpose = edge_matrix.T.tocsr()
        edge_count = len(edge_vocabulary)
    labels = np.concatenate(constraints)
    starts = defaultdict(list)
    offset = 0
    for sequence, observed in zip(sequences, constraints):
        starts[len(sequence), REPEATED_MATCH in observed].append(offset)
        offset += len(sequence)
    groups = []
    for (length, repeated), offsets in starts.items():
        rows = np.array(offsets)[:, None] + np.arange(length)
        observed = labels[rows]
        alternatives = first_hit_alternatives(observed) if repeated else None
        groups.append((rows, observed, np.full(rows.shape, -1), alternatives))

    def objective(weights):
        scores = matrix @ weights[:split]
        if contextual:
            edge_scores = edge_matrix @ weights[split:]
            edge_residual = np.empty_like(scores)
        loss = np.dot(weights, weights)
        residual = np.empty_like(scores)
        transition_gradient = 0.0
        for rows, observed, unknown, alternatives in groups:
            emissions = scores[rows]
            coupling = edge_scores[rows] if contextual else weights[-1]
            full, nodes, pairs = partition(emissions, unknown, coupling)
            if alternatives is None:
                partial, allowed_nodes, allowed_pairs = partition(emissions, observed, coupling)
            else:
                partial, allowed_nodes, allowed_pairs = union_partition(emissions, alternatives, coupling)
            loss += full - partial
            residual[rows] = nodes - allowed_nodes
            if contextual:
                edge_residual[rows] = pairs - allowed_pairs
            else:
                transition_gradient += pairs - allowed_pairs
        if contextual:
            transition_gradient = edge_transpose @ edge_residual
        gradient = np.append(transpose @ residual, transition_gradient) + 2 * weights
        return loss, gradient

    bounds = None if learn_transitions else [(None, None)] * len(vocabulary) + [(0.0, 0.0)]
    result = minimize(objective, np.zeros(split + edge_count), jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": 1200, "ftol": 1e-8})
    if not result.success:
        raise RuntimeError(result.message)
    if contextual:
        return vocabulary, result.x, edge_vocabulary
    return vocabulary, result.x


def decode(sequence, scores, coupling):
    if not sequence:
        return "NONE"
    zero, one = 0.0, -np.inf
    parents = []
    for score, edge in zip(scores, np.broadcast_to(coupling, scores.shape)):
        parents.append((int(one > zero), int(one + edge > zero)))
        zero, one = max(zero, one), score + max(zero, one + edge)
    state = int(one > zero)
    selected = []
    for i in reversed(range(len(sequence))):
        if state:
            selected.append(sequence[i])
        state = parents[i][state]
    if not selected:
        return "NONE"
    return max(reversed(selected), key=lambda candidate: candidate.value).text


def outcome(target, answer):
    if target == "NONE":
        return "correct_none" if answer == target else "false_price"
    if answer == "NONE":
        return "miss"
    return "exact_price" if answer == target else "wrong_price"


def validation_examples(path, parser=expanded_amounts):
    records, sequences = [], []
    for row, messages in read_rows(path):
        records.append((row["target"], baseline.predict(messages)))
        sequences.append(candidates(messages, row["vertical"], parser))
    return records, sequences


def evaluate(records, sequences, vocabulary, weights, edge_vocabulary=None, *, reference='Regex', model_name='CRF'):
    scores = feature_matrix(sequences, vocabulary) @ weights[:len(vocabulary)]
    if edge_vocabulary is not None:
        edges = sparse_features(transition_rows(sequences), edge_vocabulary) @ weights[len(vocabulary):]
    changes = Counter()
    predictions = []
    ends = accumulate(map(len, sequences))
    for (target, regex), seq, end in zip(records, sequences, ends):
        section = slice(end - len(seq), end)
        coupling = weights[-1] if edge_vocabulary is None else edges[section]
        answer = decode(seq, scores[section], coupling)
        predictions.append((target, answer))
        changes[outcome(target, regex), outcome(target, answer)] += 1
    categories = ["correct_none", "false_price", "miss", "wrong_price", "exact_price"]
    print(f"{reference} rows / {model_name} columns:", *categories)
    for old in categories:
        print(old, *(changes[old, new] for new in categories))
    print("Missed prices recovered:", changes["miss", "exact_price"])
    print("New false prices on NONE:", changes["correct_none", "false_price"])
    print("False prices removed:", changes["false_price", "correct_none"])
    print("Previously exact prices lost:", changes["exact_price", "miss"] + changes["exact_price", "wrong_price"])
    for axis, name in enumerate([reference, model_name]):
        totals = Counter()
        for pair, n in changes.items():
            totals[pair[axis]] += n
        exact = totals["exact_price"]
        precision = exact / max(1, exact + totals["wrong_price"] + totals["false_price"])
        recall = exact / max(1, exact + totals["wrong_price"] + totals["miss"])
        accuracy = (exact + totals["correct_none"]) / sum(totals.values())
        print(f"{name}: accuracy={accuracy:.2%}, price_precision={precision:.2%}, price_recall={recall:.2%}")
    return predictions


def compare_parsers(train_path, validation_path):
    extra, labels = synthetic_examples()
    coverages, results = [], []
    for parser in (legacy_amounts, expanded_amounts):
        sequences, constraints = training_examples(train_path, include_repeats=True, parser=parser)
        model = fit(sequences + extra, constraints + labels, include_next=False, learn_transitions=False)
        records, validation = validation_examples(validation_path, parser)
        covered = {i for i, ((target, _), seq) in enumerate(zip(records, validation))
                   if target != "NONE" and any(candidate.text == target for candidate in seq)}
        positives = sum(target != "NONE" for target, _ in records)
        reference = results[-1] if results else records
        answers = evaluate(reference, validation, *model, reference="Old parser" if results else "Regex",
                           model_name=parser.__name__)
        exact = sum(t == a and t != "NONE" for t, a in answers)
        extracted = sum(a != "NONE" for _, a in answers)
        print(f"Coverage: {len(covered)}/{positives}; exact: {exact}; extracted: {extracted}; "
              f"F1: {2 * exact / (positives + extracted):.4%}")
        coverages.append(covered)
        results.append(answers)
    old, new = coverages
    print("Candidate coverage gained/lost:", len(new - old), len(old - new))
    before, after = [{i for i, (t, a) in enumerate(rows) if t != "NONE" and a == t} for rows in results]
    print("Exact prices gained/lost:", len(after - before), len(before - after))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train")
    parser.add_argument("validation")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare-synthetic", action="store_true")
    modes.add_argument("--compare-repeats", action="store_true")
    modes.add_argument("--compare-transitions", action="store_true")
    modes.add_argument("--compare-context", action="store_true")
    modes.add_argument("--compare-parsers", action="store_true")
    args = parser.parse_args()
    if args.compare_parsers:
        compare_parsers(args.train, args.validation)
        return
    sequences, constraints = training_examples(args.train, include_repeats=args.compare_synthetic or args.compare_transitions or args.compare_context)
    records, validation = validation_examples(args.validation)
    if args.compare_transitions or args.compare_context:
        extra, labels = synthetic_examples()
        sequences.extend(extra)
        constraints.extend(labels)
        if args.compare_context:
            independent = fit(sequences, constraints, include_next=False, learn_transitions=False)
            previous = evaluate(records, validation, *independent, model_name="No transitions")
            contextual = fit(sequences, constraints, include_next=False, contextual=True)
            evaluate(previous, validation, *contextual, reference="No transitions", model_name="Contextual CRF")
            return
        original = fit(sequences, constraints, include_next=False)
        previous = evaluate(records, validation, *original)
        independent = fit(sequences, constraints, include_next=False, learn_transitions=False)
        print("Transition weights:", original[1][-1], independent[1][-1])
        evaluate(previous, validation, *independent, reference="CRF", model_name="No transitions")
        return
    if args.compare_synthetic:
        original = fit(sequences, constraints, include_next=False)
        previous = evaluate(records, validation, *original)
        extra, labels = synthetic_examples()
        print("Synthetic dialogues:", len(extra), flush=True)
        updated = fit(sequences + extra, constraints + labels, include_next=False)
        evaluate(previous, validation, *updated, reference="CRF without synthetic examples")
        return
    if args.compare_repeats:
        original = fit(sequences, constraints, include_next=False)
        previous = evaluate(records, validation, *original)
        sequences, constraints = training_examples(args.train, include_repeats=True)
        updated = fit(sequences, constraints, include_next=False)
        evaluate(records, validation, *updated)
        evaluate(previous, validation, *updated, reference="Previous CRF")
        return
    for include_next in (False, True):
        print("CRF includes next message:", include_next, flush=True)
        vocabulary, weights = fit(sequences, constraints, include_next)
        evaluate(records, validation, vocabulary, weights)


if __name__ == "__main__":
    main()
