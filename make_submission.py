import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np

import catboost_compare as cb
import repeated_bid_forms as forms
from catboost_oof import collect, read_csv, split_files


def fit_models(train, larger, saved_folds):
    records = {}
    rows = {}
    with TemporaryDirectory() as work:
        for i, (held, fit) in enumerate(split_files(train, Path(work))):
            fold_rows = {r["oof_row"]: r for r in read_csv(held)}
            if saved_folds is None:
                fold = collect(fit, held, larger)
            else:
                for path in (held, fit):
                    if path.read_bytes() != (saved_folds / path.name).read_bytes():
                        raise ValueError(f"Different training split: {path.name}")
                fold = json.loads((saved_folds / f"outer_{i}.json").read_text())
            if fold.keys() != fold_rows.keys() or any(
                record["target"] != fold_rows[key]["target"] for key, record in fold.items()
            ):
                raise ValueError("OOF records do not match training rows")
            records.update(fold)
            rows.update(fold_rows)
    return cb.fit(records), forms.fit(records, rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--larger", default="DeepPavlov/distilrubert-base-cased-conversational")
    parser.add_argument("--saved-folds", type=Path)
    args = parser.parse_args()
    if args.output.resolve() in {args.train.resolve(), args.test.resolve()}:
        parser.error("Output must be separate from input data")
    cat, spelling = fit_models(args.train, args.larger, args.saved_folds)
    data = read_csv(args.test)
    ids = [row["chat_id"] for row in data]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("Missing or repeated chat IDs")
    records = collect(args.train, args.test, args.larger)
    if records.keys() != set(ids):
        raise ValueError("Missing scores")
    delta = cat.predict(np.vstack([cb.features(records[key]) for key in ids]))
    offset = 0
    predictions = []
    for row in data:
        key = row["chat_id"]
        record = records[key]
        prior = cb.baseline(record)
        if row["vertical"] == "Realty":
            price, names, matrix = forms.options(record, row)
            if names:
                price = names[np.argmax(matrix @ spelling.coef_[0])]
        elif row["vertical"] in {"Goods", "Transport", "Services"}:
            price = cb.answer(record, prior + delta[offset:offset + len(prior)])
        else:
            raise ValueError(f"Unknown vertical: {row['vertical']}")
        offset += len(prior)
        if not price or (price != "NONE" and not any(
            not m["side"] and price in m["text"] for m in json.loads(row["payload"])
        )):
            raise ValueError(f"Invalid price in {key}")
        predictions.append([key, price])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=args.output.parent, delete=False) as file:
        temporary = Path(file.name)
        writer = csv.writer(file)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(predictions)
    try:
        with temporary.open(encoding="utf-8", newline="") as file:
            reader = csv.reader(file)
            if next(reader) != ["chat_id", "target_price"] or list(reader) != predictions:
                raise ValueError("CSV verification failed")
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Verified {len(predictions)} rows: {args.output}", flush=True)


if __name__ == "__main__":
    main()
