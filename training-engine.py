from __future__ import annotations

import argparse
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from .core import (BASE_MODEL, MODEL_REVISION, DATA_REVISION, BaselinePredictor,
                   TransformerPredictor, atomic_json, baseline, publish_bundle, read_rows, sha)

SEED = 20261217
MAX_LENGTH = 64
# Synthetic hand-written unrelated traffic; never included in training or threshold selection.
OOD = [
    "Set a timer for twelve minutes", "Show the weather near the airport",
    "I want to register my dog for obedience classes", "What time does the library open?",
    "Please reserve two seats at the theatre", "Turn off the bedroom lights",
    "The app crashed while uploading the vacation video", "Write a poem about the moon",
    "My university application has not been received", "How do I make sourdough?",
    "The washing machine door will not close", "I need to exchange this jacket for a large",
    "I cannot activate the microphone on my laptop", "Why did my flight get cancelled?",
    "I was charged twice for parking, and the parking meter is broken",
    "I lost the key to the garden shed", "Does the plant nursery accept empty pots?",
    "I need to book a doctor's appointment", "Where is the nearest hiking trail?",
    "I forgot the passcode for my bicycle lock", "What's the parking validation policy?",
    "My cinema membership card never arrived", "How can I change the shipping address?",
    "I want to transfer credits to another university",
]


def set_threshold(probs, truth, labels, minimum_precision=0.95):
    conf, idx = probs.max(axis=1), probs.argmax(axis=1)
    ok = np.asarray(labels)[idx] == np.asarray(truth)
    # Pick greatest coverage meeting the validation-only 90% precision target.
    for threshold in np.linspace(0, 1, 201):
        mask = conf >= threshold
        if mask.any() and ok[mask].mean() >= minimum_precision:
            return float(threshold)
    return 1.0


def selective(probs, truth, labels, threshold):
    conf, idx = probs.max(axis=1), probs.argmax(axis=1)
    mask = conf >= threshold
    ok = np.asarray(labels)[idx] == np.asarray(truth)
    return {"coverage": float(mask.mean()), "accepted_count": int(mask.sum()),
            "accepted_accuracy": float(ok[mask].mean()) if mask.any() else None}


def nn(train_x, train_y, val_x, val_y, labels, args):
    import torch
    import transformers
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    mapping = {label: i for i, label in enumerate(labels)}
    model_source = args.local_model or BASE_MODEL
    kw = {"local_files_only": True} if args.local_model else {"revision": MODEL_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(model_source, **kw)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source, num_labels=len(labels), use_safetensors=True,
        id2label=dict(enumerate(labels)), label2id=mapping, **kw,
    )
    inputs = tokenizer(train_x, truncation=True, max_length=MAX_LENGTH,
                       padding="max_length", return_tensors="pt")
    target = torch.tensor([mapping[y] for y in train_y])
    keys = tuple(inputs.keys())
    ds = TensorDataset(*(inputs[k] for k in keys), target)
    batches = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                         generator=torch.Generator().manual_seed(SEED))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = transformers.get_linear_schedule_with_warmup(opt, len(batches)//5,
                                                         len(batches)*args.epochs)
    pred = TransformerPredictor(model, tokenizer, labels, MAX_LENGTH)
    trace = []
    best = (-1.0, None)
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch in batches:
            out = model(**dict(zip(keys, batch[:-1])), labels=batch[-1])
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(out.loss.item())
        model.eval()
        p = pred.predict(val_x)
        f1 = f1_score(val_y, np.asarray(labels)[p.argmax(axis=1)], average="macro")
        row = {"epoch": epoch, "mean_training_loss": float(np.mean(losses)),
               "validation_macro_f1": float(f1)}
        print(row, flush=True)
        trace.append(row)
        if f1 > best[0]:
            best = (f1, {k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    return model, tokenizer, pred, trace


def latency(predictor, texts):
    for example in texts[:10]:
        predictor.predict([example])
    elapsed = []
    for example in texts[10:110]:
        started = perf_counter()
        predictor.predict([example])
        elapsed.append((perf_counter() - started) * 1000)
    return {"samples": len(elapsed), "p50_ms": float(np.percentile(elapsed, 50)),
            "p95_ms": float(np.percentile(elapsed, 95)), "batch_size": 1,
            "warmup_requests": 10, "scope": "in-process tokenization and inference; excludes HTTP"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("baseline", "transformer"))
    p.add_argument("version")
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--registry", type=Path, default=Path("artifacts"))
    p.add_argument("--evidence", type=Path, default=Path("evidence"))
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--local-model", type=Path)
    args = p.parse_args()

    train_file, test_file = args.data / "train.csv", args.data / "test.csv"
    x, y = read_rows(train_file)
    test_x, test_y = read_rows(test_file)
    if (len(x), len(test_x), len(set(y))) != (10003, 3080, 77) or set(y) != set(test_y):
        raise ValueError("expected full official BANKING77 train and test")
    normalize = lambda s: " ".join(s.casefold().split())
    # Exclude normalized duplicates shared with published test; report the boundary.
    test_texts = {normalize(s) for s in test_x}
    # Pinned text-exclusive split; no test labels consulted for fitting or threshold selection.
    eligible = [i for i, t in enumerate(x) if normalize(t) not in test_texts]
    # Keep repeated normalized prompts in a single split by deduplicating training.
    seen = set()
    unique = []
    for i in eligible:
        key = normalize(x[i])
        if key not in seen:
            unique.append(i)
            seen.add(key)
    train_i, val_i = train_test_split(unique, test_size=0.15, stratify=[y[i] for i in unique],
                                     random_state=SEED)
    train_x, train_y = [x[i] for i in train_i], [y[i] for i in train_i]
    val_x, val_y = [x[i] for i in val_i], [y[i] for i in val_i]
    labels = sorted(set(y))
    start = perf_counter()
    if args.kind == "baseline":
        mdl = baseline().fit(train_x, train_y)
        pred, tok, trace = BaselinePredictor(mdl), None, []
    else:
        mdl, tok, pred, trace = nn(train_x, train_y, val_x, val_y, labels, args)
    secs = perf_counter() - start
    val_probs = pred.predict(val_x)
    threshold = set_threshold(val_probs, val_y, labels)
    test_probs, ood_probs = pred.predict(test_x), pred.predict(OOD)
    guesses = np.asarray(labels)[test_probs.argmax(axis=1)]
    incorrect = np.flatnonzero(guesses != np.asarray(test_y))
    ood_abstain = ood_probs.max(axis=1) < threshold
    report = {
        "schema": 1, "kind": args.kind, "version": args.version,
        "data_revision": DATA_REVISION,
        "data_sha256": {"train": sha(train_file), "test": sha(test_file)},
        "seed": SEED, "split": {"train": len(train_x), "validation": len(val_x), "test": len(test_x),
                                "removed_normalized_train_test_overlaps": len(x) - len(eligible),
                                "removed_internal_train_duplicates": len(eligible) - len(unique)},
        "selection": {"min_validation_accepted_accuracy": 0.95, "threshold": threshold,
                      "validation": selective(val_probs, val_y, labels, threshold)},
        "test": {"accuracy": accuracy_score(test_y, guesses),
                 "macro_f1": f1_score(test_y, guesses, average="macro"),
                 "policy": selective(test_probs, test_y, labels, threshold),
                 "per_class": classification_report(test_y, guesses, output_dict=True, zero_division=0),
                 "error_examples": [{"official_test_row_number": int(i)+2, "truth": test_y[i],
                                     "guess": str(guesses[i]), "confidence": float(test_probs[i].max())}
                                    for i in incorrect[:12]],
                 "coverage_curve": [dict(threshold=t, **selective(test_probs, test_y, labels, t))
                                    for t in (0, .25, .5, .6, .7, .8, .9, .95, threshold)]},
        "synthetic_ood": {"count": len(OOD), "handoff_count": int(ood_abstain.sum()),
                          "false_accept_count": int((~ood_abstain).sum()),
                          "examples": [{"text": t, "guess": labels[int(v.argmax())],
                                        "confidence": float(v.max()), "handoff": bool(b)}
                                       for t, v, b in zip(OOD, ood_probs, ood_abstain)]},
        "engineering": {"training_seconds": secs, "platform": platform.platform(),
                        "latency": latency(pred, test_x)},
        "epochs": trace,
    }
    meta = {"kind": args.kind, "threshold": threshold, "labels": labels,
            "max_length": MAX_LENGTH, "data_revision": DATA_REVISION,
            "base_model": BASE_MODEL if tok else None,
            "base_revision": MODEL_REVISION if tok else None}
    if tok:
        report["transformer_config"] = {"base_model": BASE_MODEL, "base_revision": MODEL_REVISION,
                                        "epochs": args.epochs, "threads": args.threads,
                                        "batch_size": args.batch_size, "learning_rate": args.lr,
                                        "max_length": MAX_LENGTH}
    publish_bundle(args.registry, args.version, mdl, meta, tok)
    atomic_json(args.evidence / f"{args.version}.json", report)
    print({k: report["test"][k] for k in ("accuracy", "macro_f1", "policy")}, flush=True)


if __name__ == "__main__":
    main()
