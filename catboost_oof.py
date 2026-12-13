import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

import encoder_ranker
import partial_crf as crf
import spelling_ranker as spelling


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def split_files(train, directory):
    rows = read_csv(train)
    ids = [row["chat_id"] for row in rows]
    for i, row in enumerate(rows):
        row["oof_row"] = str(i)
    labels = [row["target"] != "NONE" for row in rows]
    folds = []
    for i, (fit, held) in enumerate(StratifiedGroupKFold(3, shuffle=True, random_state=42).split(ids, labels, groups=ids)):
        paths = []
        for name, indices in (("one", held), ("two", fit)):
            path = directory / f"{name}_{i}.csv"
            write_csv(path, [rows[j] for j in indices])
            paths.append(path)
        folds.append(paths)
    return folds


def spelling_after(text, seq, vocab, weights):
    variants = spelling.forms(seq, text)
    if len(variants) < 2:
        return text
    scores = crf.sparse_features(variants.values(), vocab) @ weights
    names = list(variants)
    return names[scores.argmax()] if scores.max() > scores[names.index(text)] else text


def collect(train, held, larger):
    vocab, weights = spelling.fit(train)
    records = {}

    def record_tiny(row, seq, messages, select, encoder, linear):
        names = list(encoder)
        raised = [select({name: 0.0}) for name in names]
        changed = [spelling_after(text, seq, vocab, weights) for text in raised]
        rejected = spelling.rejected_forms(messages)
        metadata = []
        for text in names:
            occurrences = [c for c in seq if c.text == text]
            if occurrences:
                c = occurrences[0]
                metadata.append([len(occurrences), c.message_index, occurrences[-1].message_index,
                                 sum(v.value > c.value for v in seq), float(c.value), len(text)])
            else:
                metadata.append([0, -1, -1, -1, 0, 0])
        records[row.get("oof_row", row["chat_id"])] = dict(names=names, raised=raised, changed=changed,
                                       rejected=sorted(rejected), metadata=metadata, messages=len(messages),
                                       tiny=[float(encoder[k]) for k in names], linear=[float(linear[k]) for k in names])

        if "target" in row:
            records[row.get("oof_row", row["chat_id"])]["target"] = row["target"]

    def record_large(row, seq, messages, select, encoder, linear):
        record = records[row.get("oof_row", row["chat_id"])]
        names = record["names"]
        if names != list(encoder) or not np.allclose(record["linear"], [linear[k] for k in names]):
            raise ValueError("Base scores are misaligned")
        record["large"] = [float(encoder[k]) for k in names]

    args = argparse.Namespace(train=train, validation=held, checkpoint="cointegrated/rubert-tiny2",
                              blend=True, later_buyer=True)
    encoder_ranker.run(args, score_callback=record_tiny)
    if larger is None:
        return records
    args.checkpoint = larger
    encoder_ranker.run(args, score_callback=record_large)
    return records


def collect_folds(args):
    folds = split_files(args.train, args.directory)
    for i, (one, two) in enumerate(folds):
        for label, train, held in (("inner", one, two), ("outer", two, one)):
            path = args.directory / f"{label}_{i}.json"
            if path.exists():
                continue
            print("Fitting", label, i + 1, flush=True)
            data = collect(train, held, args.larger)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(data, ensure_ascii=False))
            temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("train", type=Path)
    parser.add_argument("larger")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    collect_folds(args)
