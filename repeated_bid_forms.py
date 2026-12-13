import json
import math
import re

import numpy as np
from sklearn.linear_model import LogisticRegression

from catboost_compare import answer, baseline


def currency(text):
    return next((symbol for symbol in ("$", "€") if symbol in text), "RUB")


def variants(record, anchor):
    names = record["names"]
    if anchor == "NONE" or anchor not in names:
        return []
    i = names.index(anchor)
    meta = record["metadata"]
    matches = []
    for j, name in enumerate(names):
        if i == j or name == "NONE" or name in record["rejected"] or currency(name) != currency(anchor):
            continue
        lo, hi = sorted((meta[i][4], meta[j][4]))
        if lo <= 0 or not any(math.isclose(hi / lo, scale) for scale in (1000, 1000000)):
            continue
        short = anchor if meta[i][4] == lo else name
        if not re.fullmatch(r"[\d.,\s]+", short):
            continue
        if len({meta[i][1], meta[i][2], meta[j][1], meta[j][2]}) < 2:
            continue
        matches.append(j)
    return [i, *matches] if matches else []


def vectors(record, indices, messages):
    scores = baseline(record)
    values = [record["metadata"][j][4] for j in indices]
    result = []
    for j in indices:
        n, first, last, _, value, length = record["metadata"][j]
        text = record["names"][j]
        positions = {first, last}
        contexts = [messages[p]["text"].lower() for p in positions]
        result.append([
            scores[j], record["tiny"][j], record["linear"][j], value == max(values),
            first / len(messages), last / len(messages), np.log1p(n), np.log1p(length),
            any(x.isalpha() or x in "₽$€" for x in text), j == indices[0],
            any(m.strip(" .?!") == text.lower() for m in contexts),
            any(re.search(r"бюджет|максимум|на руках|больше нет", m) for m in contexts),
            any(re.search(r"забер|готов|предлаг|предлож|куплю", m) for m in contexts),
        ])
    return np.asarray(result, dtype=float)


def options(record, row):
    anchor = answer(record, baseline(record))
    indices = variants(record, anchor)
    matrix = vectors(record, indices, json.loads(row["payload"])) if indices else None
    return anchor, [record["names"][i] for i in indices], matrix


def fit(records, rows):
    differences = []
    for key, record in records.items():
        _, names, matrix = options(record, rows[key])
        if record["target"] in names:
            right = names.index(record["target"])
            differences.extend(matrix[right] - v for i, v in enumerate(matrix) if i != right)
    x = np.asarray(differences)
    return LogisticRegression(fit_intercept=False, C=0.3).fit(np.vstack((x, -x)), np.repeat([1, 0], len(x)))
