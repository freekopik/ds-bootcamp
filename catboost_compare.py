import numpy as np
from catboost import CatBoostRanker, Pool



def baseline(record):
    return 0.65 * np.asarray(record["tiny"]) + 0.35 * np.asarray(record["linear"])


def features(record):
    prior = baseline(record)
    columns = []
    for scores in (record["tiny"], record["large"], record["linear"], prior):
        scores = np.asarray(scores)
        columns.extend((scores, scores - scores[0], scores - scores.max()))
        columns.append(np.full(len(scores), scores.max() - scores[0]))
    columns.append(np.asarray(record["tiny"]) - record["large"])
    columns.append(np.arange(len(prior)) == 0)
    columns.append(np.full(len(prior), len(prior) - 1))
    columns.append(np.full(len(prior), record["messages"]))
    columns.append(np.array([text in record["rejected"] for text in record["names"]]))
    return np.column_stack([*columns, np.asarray(record["metadata"])])


def fit(records, feature_fn=features):
    groups, labels, scores, matrices = [], [], [], []
    for idx, record in enumerate(records.values()):
        names = record["names"]
        if len(names) == 1 or record["target"] not in names:
            continue
        groups.extend([idx] * len(names))
        labels.extend(int(name == record["target"]) for name in names)
        scores.extend(baseline(record))
        matrices.append(feature_fn(record))
    pool = Pool(np.vstack(matrices), label=labels, group_id=groups, baseline=scores)
    model = CatBoostRanker(loss_function="PairLogit", iterations=350, depth=4, learning_rate=0.05,
                           l2_leaf_reg=5, random_seed=42, thread_count=4, verbose=False, allow_writing_files=False)
    model.fit(pool)
    return model


def answer(record, scores):
    idx = int(np.argmax(scores))
    rejected = record["rejected"]
    if record["raised"][idx] in rejected or record["changed"][idx] in rejected:
        scores = scores - 6.0 * np.array([text in rejected for text in record["names"]])
        idx = int(np.argmax(scores))
    return record["changed"][idx]
