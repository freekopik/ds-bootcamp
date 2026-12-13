import argparse
from collections import Counter

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer

import compare_text_rankers as linear
import dialogue_ranker as rank
import partial_crf as crf


def context(left, right, previous):
    return {"context=" + " ".join(left[-22:]) + " [MASK] " + " ".join(right[:22])
            + " [SEP] " + " ".join(crf.words(previous)[-16:])}


def candidate_context(candidate):
    return next(f[8:] for f in candidate.features if f.startswith("context="))


def encode(tokenizer, sequences, later_buyer=False):
    texts = []
    ranges = []
    for seq in sequences:
        start = len(texts)
        for i, c in enumerate(seq):
            passage = candidate_context(c)
            if later_buyer:
                later = next((v for v in seq[i+1:] if v.message_index > c.message_index), None)
                if later is not None:
                    nearby = candidate_context(later).split(" [SEP] ")[0]
                    before, after = nearby.split("[MASK]", 1)
                    excerpt = " ".join(before.split()[-7:] + [later.text] + after.split()[:7])
                    passage = "позже: " + excerpt + " [SEP] " + passage
            other = [v for v in seq if v.value > c.value]
            category = next(f.split("=", 1)[1] for f in c.features if f.startswith("vertical="))
            texts.append(f"{c.text} {category} {i+1}/{len(seq)} {len(other)} [SEP] {passage}")
        ranges.append(list(range(start, len(texts))))
    encoded = tokenizer(texts, padding="max_length", truncation=True, max_length=96, return_tensors="pt")
    return encoded, ranges


class Encoder(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        self.bert = AutoModel.from_pretrained(checkpoint)
        self.head = nn.Linear(self.bert.config.hidden_size, 1)

    def forward(self, encoded, indices, device):
        inputs = {k: v[indices].to(device) for k, v in encoded.items()}
        hidden = self.bert(**inputs).last_hidden_state[:, 0]
        return self.head(hidden).squeeze(-1)


def run(args, weights=None, margin_weight=None, compare_spelling=None, score_callback=None):
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = list(crf.read_rows(args.validation))
    if args.blend:
        train, labels = crf.training_examples(args.train, include_repeats=True, text_features=linear.text_features)
        extra, more = crf.synthetic_examples(text_features=linear.text_features)
        vocabulary, linear_weights = rank.fit_ranker(train + extra, labels + more)
        del train, labels, extra, more
    else:
        old = linear.run(args.train, rows, linear.text_features)
    sequences, labels = crf.training_examples(args.train, include_repeats=True, text_features=context)
    extra, more = crf.synthetic_examples(text_features=context)
    sequences.extend(extra)
    labels.extend(more)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = Encoder(args.checkpoint).to(device)
    encoded, ranges = encode(tokenizer, sequences, args.later_buyer)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
    biases = [torch.tensor(rank.offsets(seq)[1:], dtype=torch.float32) for seq in sequences]
    for epoch in range(3):
        model.train()
        order = rng.permutation(len(sequences))
        for start in range(0, len(order), 32):
            batch = order[start:start+32]
            indices = [j for i in batch for j in ranges[i]]
            logits = model(encoded, indices, device)
            pieces = logits.split([len(ranges[i]) for i in batch])
            losses = []
            for i, scores in zip(batch, pieces):
                scores = torch.cat((scores.new_zeros(1), scores + biases[i].to(device)))
                allowed = [j+1 for j, v in enumerate(labels[i]) if v > 0] or [0]
                losses.append(scores.logsumexp(0) - scores[allowed].logsumexp(0))
            optimizer.zero_grad()
            torch.stack(losses).mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        print("Epoch", epoch+1, flush=True)
    validation = [crf.candidates(ms, r["vertical"], text_features=context) for r, ms in rows]
    encoded, ranges = encode(tokenizer, validation, args.later_buyer)
    model.eval()
    with torch.inference_mode():
        scores = torch.cat([model(encoded, slice(i,i+128), device).cpu()
                            for i in range(0,len(encoded["input_ids"]),128)]).numpy()
    outcomes = []
    blended = []
    margins = []
    trials = {weight: [] for weight in weights or ()}
    for (row, messages), seq, ix in zip(rows, validation, ranges):
        scores_by_text = {"NONE": 0.}
        for c, logit, offset in zip(seq, scores[ix], rank.offsets(seq)[1:]):
            scores_by_text[c.text] = np.logaddexp(scores_by_text.get(c.text,-np.inf), logit+offset)
        def select(answer_scores):
            answer = max(answer_scores, key=answer_scores.get)
            for rule in (rank.apply_explicit_raise, rank.apply_refusal_raise, rank.apply_counteroffer_raise):
                answer = rule(answer, seq, messages)
            return answer

        def classify(answer_scores):
            return crf.outcome(row["target"], select(answer_scores))

        if score_callback is None:
            outcomes.append(classify(scores_by_text))
        if args.blend:
            candidates = crf.candidates(messages, row["vertical"], text_features=linear.text_features)
            local = crf.sparse_features(rank.features(candidates), vocabulary) @ linear_weights + rank.offsets(candidates)
            by_text = {"NONE": local[0]}
            for c, score in zip(candidates, local[1:]):
                by_text[c.text] = np.logaddexp(by_text.get(c.text, -np.inf), score)
            if score_callback is not None:
                score_callback(row, seq, messages, select, scores_by_text, by_text)
                continue
            if compare_spelling is not None:
                mixed = {text: 0.65 * score + 0.35 * by_text[text] for text, score in scores_by_text.items()}
                compare_spelling(row, seq, select(mixed), mixed, messages, select)
                continue
            if margin_weight is not None:
                mixed_prices = {text: margin_weight * score + (1 - margin_weight) * by_text[text]
                                for text, score in scores_by_text.items() if text != "NONE"}
                none_score = (1 - margin_weight) * by_text["NONE"]
                margin = max(mixed_prices.values(), default=-np.inf) - none_score
                result = classify(mixed_prices) if mixed_prices else crf.outcome(row["target"], "NONE")
                margins.append((margin, result, row["target"] != "NONE"))
                continue
            combined = {text: (score + by_text[text]) / 2 for text, score in scores_by_text.items()}
            blended.append(classify(combined))
            for weight, predictions in trials.items():
                mixed = {text: weight * score + (1 - weight) * by_text[text]
                         for text, score in scores_by_text.items()}
                predictions.append(classify(mixed))
    if compare_spelling is not None or score_callback is not None:
        return
    if margin_weight is not None:
        return margins
    if trials:
        return trials
    if args.blend:
        print(Counter(outcomes), Counter(blended), Counter(zip(outcomes, blended)))
    else:
        print(Counter(outcomes), Counter(zip(old, outcomes)))
    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("train")
    parser.add_argument("validation")
    parser.add_argument("--checkpoint", default="cointegrated/rubert-tiny2")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--blend", action="store_true")
    modes.add_argument("--compare-later", action="store_true")
    args = parser.parse_args()
    args.later_buyer = args.blend
    original = run(args)
    if args.compare_later:
        args.later_buyer = True
        updated = run(args)
        print("Original BERT to updated BERT:", Counter(zip(original, updated)))
