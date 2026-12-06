"""
train_lstm.py

The baseline sequence model for the walk forward ablation. Milestone 7 (SCRUM-92).

What this trains
----------------
One LSTM per ticker, per round, per arm, which is what section 4 of the design
document registers. Input is the last twenty trading days of that ticker's
feature rows. Output is one number, the log odds that the next trading day
closes higher. Only the final hidden state is used, so the recurrent layer has
to carry whatever it needs from the twenty days forward on its own.

Per ticker, not pooled. A pooled model shares parameters across tickers, so the
high volume names would dominate the fit and the thin ones would inherit their
dynamics. This is the contamination the sector diverse ticker set was chosen to
avoid, and a per ticker model is structurally immune to it because the model
for one stock never sees another stock's rows. The scaler follows the model for
the same reason. Thirty eight tickers across twelve rounds and four arms is
1,824 training runs, so this is a script and not a notebook.

Two other units exist for comparison, and neither replaces the registered one
without Prof. Marpaung agreeing to it.

--unit per_sector is the fallback the design document itself names: "The
fallback, if thin tickers prove untrainable, is to pool within sector only."
Eight sectors over 38 tickers gives each model four to six times the training
history while still keeping a technology model from learning off energy names.

--unit pooled trains one model over every ticker. It is a diagnostic, not a
candidate design. It answers a question the per ticker result cannot: whether
the thin per ticker samples, about 400 windows in round one, are what is
holding the model back. If pooled does no better with forty times the data,
sample size is not the limiting factor.

Reporting
---------
Primary is macro accuracy, the mean of the per ticker accuracies, one figure
per round. That gives twelve paired observations for the statistics and it
stops the loudest tickers from deciding the result.

Crucially this is computed the same way for all three units. Even when one
model covers a whole sector, or every ticker, its predictions are split back
out per ticker and scored per ticker before averaging. Otherwise the three
units would not be comparable and the table meant to settle the question would
settle nothing.

The count of one sided models is reported next to it, being how many tickers
had one class called on more than 95 percent of their test days. That number,
not the accuracy, is what the sector question turns on.

Why the class balance is printed before the accuracy
----------------------------------------------------
The target is up on about 50.4 percent of days. A model that learns nothing can
still score 50.4 percent by answering up every time, and on a lopsided quarter
it can beat a model that is actually trying. So the first number reported is
the share of test days called up. If it is near 0 or near 1 the run is
degenerate and its accuracy means nothing, whatever it says. This matters more
per ticker than pooled, because a few hundred sequences is exactly the sample
size where it happens.

Alongside accuracy each run reports the majority class baseline for the same
test quarter, balanced accuracy, and Matthews correlation. Balanced accuracy
and MCC both fall to chance for a model that always answers the same way, which
is the property the reporting relies on.

Validation, and what is tuned
-----------------------------
Early stopping needs a validation set and it must not be the test quarter. The
most recent fifteen percent of that ticker's training period is held out for
it. The split is by date and never at random, because two windows a day apart
share nineteen of their twenty days, so a random split would score the model on
near copies of what it just trained on.

Architecture is the registered one: two LSTM layers, hidden size 64, a dense
output layer. Batch size, learning rate and patience are declared here rather
than searched, sized for a few hundred training sequences. The only thing
chosen by data is the epoch to stop at, and that comes from the validation
slice, which lives entirely inside the training period.

Leakage
-------
Every split guard is in build_sequences.py and is checked by its self-test.
This script adds one more, a permutation control. With --permute the training
labels are shuffled before training. A model with nothing leaked cannot beat
the baseline on shuffled labels, and what it does score sets the noise floor
that a real result has to clear.

Usage:
    python train_lstm.py --round 1                  # four arms, 38 models each
    python train_lstm.py --round 1 --arm technical
    python train_lstm.py --round 1 --verbose        # per ticker detail
    python train_lstm.py --rounds all               # the full 1,824 run ablation
    python train_lstm.py --round 1 --unit per_sector
    python train_lstm.py --round 1 --unit pooled    # the pooling diagnostic
    python train_lstm.py --round 1 --permute        # the leakage control
    python train_lstm.py --self-test
"""

import argparse
import csv
import io
import math
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import CUTOFFS, DEFAULT_MIN_CALLS  # noqa: E402
from build_sequences import (ARM_SETS, WINDOW, TARGET_COL, open_frame,  # noqa: E402
                             build_round, design, arm_features, summary_names)

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "artifacts" / "lstm_runs.csv"

# Per row predicted probabilities, written only with --dump-predictions.
# lstm_runs.csv records what each model scored. This records what each model
# actually said, one line per ticker per test day per arm, which is what
# h2_test.py needs to compare two arms on the same days with a paired test.
# A summary AUC cannot be paired after the fact; the raw predictions can.
PREDICTIONS = REPO_ROOT / "artifacts" / "predictions.csv"

# registered in the design document
HIDDEN = 64
LAYERS = 2
# declared here, sized for a few hundred training sequences, not searched
DROPOUT = 0.2
BATCH = 32
LR = 1e-3
EPOCHS = 60
PATIENCE = 10
VAL_FRACTION = 0.15
MIN_TRAIN = 60          # below this a group is skipped rather than fitted
MIN_TEST = 10           # below this a ticker's test quarter is not scorable
SEED = 20260906
POS_WEIGHT = None       # set from --pos-weight; None = registered behaviour
SELECT_ON = "loss"      # set from --select-on; "loss" = registered behaviour
MODEL = "lstm"          # set from --model
FEATURE_SET = "full"    # set from --features
FORM = "window"         # set from --repr
DUMP_PRED = False       # set from --dump-predictions
HORIZON = 1             # set from --horizon
PRED_ROWS = []          # collected across rounds, written once at the end

PRED_FIELDS = ["cutoff", "arm", "model", "features", "form", "unit", "ticker",
               "date", "horizon", "seed", "permuted", "prob", "y_true"]

FIELDS = ["run_at", "cutoff", "arm", "model", "features", "form", "unit",
          "group", "ticker", "seed", "permuted",
          "n_train", "n_val", "n_test", "n_inputs", "n_params", "epochs_run",
          "best_epoch", "val_loss", "pred_up", "test_up", "accuracy",
          "baseline", "balanced_acc", "mcc", "auc", "seconds", "device"]


class Logistic(nn.Module):
    """Logistic regression on whatever it is given, flattened.

    Started life as a floor: if a model with no hidden state and no
    non-linearity matches the LSTM, the LSTM is not missing a pattern, there is
    no pattern of that size to learn. It matched exactly, so it is now
    a candidate model and not only a control.

    Its parameter count is one per input plus a bias, so it is the only model
    that can be honestly fitted per ticker once the input is narrowed. On the
    full window it has 301 coefficients against about 400 training rows, which
    is why the narrowed form exists.
    """

    def __init__(self, n_inputs):
        super().__init__()
        self.head = nn.Linear(n_inputs, 1)

    def forward(self, x):
        return self.head(x.flatten(1)).squeeze(-1)


class Net(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(n_features, HIDDEN, num_layers=LAYERS,
                            batch_first=True,
                            dropout=DROPOUT if LAYERS > 1 else 0.0)
        self.drop = nn.Dropout(DROPOUT)
        self.head = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def date_split(rnd, idx, val_fraction=VAL_FRACTION):
    """Hold out the most recent slice of a training set for validation.

    By date, never at random. Windows one day apart overlap in nineteen of
    their twenty days, so a random split would score the model on near copies
    of what it just trained on.
    """
    dates = rnd["date"][idx]
    order = np.argsort(dates, kind="mergesort")
    n_val = max(1, int(round(len(idx) * val_fraction)))
    cut_date = dates[order[-n_val]]
    is_val = dates >= cut_date
    if is_val.all():                     # every window lands on one date
        is_val = np.zeros(len(idx), dtype=bool)
        is_val[order[-n_val:]] = True
    return ~is_val, is_val


def metrics(y, p):
    """p is the predicted probability. Balance first, then everything else."""
    yhat = (p >= 0.5).astype(np.int64)
    pred_up = float(yhat.mean())
    test_up = float(y.mean())
    acc = float((yhat == y).mean())
    baseline = max(test_up, 1 - test_up)

    tp = int(((yhat == 1) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    bal = 0.5 * (tpr + tnr)
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / den) if den else 0.0

    # rank based AUC, ties averaged, no sklearn needed
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    sp = p[order]
    i = 0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    auc = ((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
           if n_pos and n_neg else float("nan"))

    return dict(pred_up=pred_up, test_up=test_up, accuracy=acc,
                baseline=baseline, balanced_acc=bal, mcc=mcc, auc=auc)


def fit_predict(rnd, arm, device, idx_tr, idx_te, seed, permute, epochs):
    """Train one model on the given window ends and score it on the others."""
    seed_everything(seed)
    Xtr_all = design(rnd, idx_tr, arm, FEATURE_SET, FORM)
    ytr_all = rnd["y"][idx_tr]
    Xte = design(rnd, idx_te, arm, FEATURE_SET, FORM)
    yte = rnd["y"][idx_te]
    tr_mask, val_mask = date_split(rnd, idx_tr)

    if permute:
        ytr_all = np.random.default_rng(seed).permutation(ytr_all)

    Xtr = torch.from_numpy(np.ascontiguousarray(Xtr_all[tr_mask]))
    ytr = torch.from_numpy(ytr_all[tr_mask].astype(np.float32))
    Xva = torch.from_numpy(np.ascontiguousarray(Xtr_all[val_mask])).to(device)
    yva = torch.from_numpy(ytr_all[val_mask].astype(np.float32)).to(device)
    Xte_t = torch.from_numpy(np.ascontiguousarray(Xte)).to(device)

    n_inputs = int(np.prod(Xtr.shape[1:]))
    if MODEL == "logistic":
        model = Logistic(n_inputs).to(device)
    else:
        if Xtr.dim() != 3:
            sys.exit("the LSTM needs the window form. "
                     "--repr summary flattens the time axis away, so pair it "
                     "with --model logistic.")
        model = Net(Xtr.shape[2]).to(device)
    n_params = sum(q.numel() for q in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    # Class weighting, off by default so the registered runs are unchanged.
    #
    # Why it exists: the up rate in a test quarter runs around 57%, so
    # "always predict up" is a cheap minimum of an unweighted BCE. Combined
    # with early stopping on validation LOSS, the optimiser can settle on a
    # model that never changes its mind, which is the class collapse seen on
    # about a third of LSTM fits. pos_weight rebalances the two classes so
    # that minimum stops being cheap.
    pw = None
    if POS_WEIGHT == "auto":
        pos = float(ytr.sum())
        neg = float(len(ytr) - pos)
        if pos > 0 and neg > 0:
            pw = torch.tensor(neg / pos, device=device)
    elif POS_WEIGHT not in (None, "none"):
        pw = torch.tensor(float(POS_WEIGHT), device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)

    n = len(Xtr)
    g = torch.Generator().manual_seed(seed)
    best_loss, best_epoch, best_state, ran = float("inf"), 0, None, 0
    best_score = -float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=g)
        for s in range(0, n, BATCH):
            b = perm[s:s + BATCH]
            opt.zero_grad()
            lossf(model(Xtr[b].to(device)), ytr[b].to(device)).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vlogit = model(Xva)
            vl = float(lossf(vlogit, yva))
        ran = epoch

        # SELECT_ON decides which epoch is kept. 'loss' is the registered
        # behaviour and the default. The others exist because a collapsed
        # model can have a perfectly respectable BCE loss, so selecting on
        # loss can actively PREFER the degenerate epoch. Balanced accuracy
        # and AUC both score a one sided model at 0.5 and cannot do that.
        if SELECT_ON == "loss":
            score = -vl
        else:
            vp = torch.sigmoid(vlogit).cpu().numpy()
            vy = yva.cpu().numpy()
            m = metrics(vy, vp)
            score = m["auc"] if SELECT_ON == "auc" else m["balanced_acc"]
            if not np.isfinite(score):
                score = -np.inf

        if score > best_score + 1e-5:
            best_score, best_loss, best_epoch = score, vl, epoch
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(Xte_t)).cpu().numpy()
        # validation predictions, for tuning. These come from inside the
        # training window, so a sweep can be scored on them without spending
        # any of the held out test quarters.
        vp = torch.sigmoid(model(Xva)).cpu().numpy()
    return p, yte, dict(val_pred=vp, val_y=yva.cpu().numpy(),
                        n_train=int(tr_mask.sum()), n_val=int(val_mask.sum()),
                        n_test=len(yte), n_inputs=n_inputs, n_params=n_params,
                        epochs_run=ran, best_epoch=best_epoch,
                        val_loss=round(best_loss, 5))


def _row(rnd, arm, unit, ticker, group, seed, permute, info, m, secs, device):
    """Build one CSV row.

    `info` carries more than the CSV wants. fit_predict also returns the
    validation predictions and labels, which lstm_tune.py reads to measure
    class collapse without touching a test quarter. Those are numpy arrays and
    they must not reach the writer: splatting them in produced
    'dict contains fields not in fieldnames' AFTER a full twenty minute run,
    because append_results is only called once at the end.

    So filter to FIELDS here, and assert the result matches exactly. A missing
    or misspelled field now fails on the first model rather than the last.
    """
    row = dict(
        run_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        cutoff=rnd["cutoff"], arm=arm, model=MODEL, features=FEATURE_SET,
        form=FORM, unit=unit, group=group, ticker=ticker,
        seed=seed, permuted=int(permute), seconds=round(secs, 1),
        device=str(device),
        **{k: v for k, v in info.items() if k in FIELDS},
        **{k: round(v, 4) for k, v in m.items() if k in FIELDS})
    missing = set(FIELDS) - set(row)
    extra = set(row) - set(FIELDS)
    assert not missing and not extra, (
        f"row schema does not match FIELDS. missing={sorted(missing)} "
        f"extra={sorted(extra)}")
    return row


def group_key(rnd, unit):
    """Which rows share a model. One per ticker, one per sector, or one total."""
    if unit == "per_ticker":
        return rnd["tid"], rnd["ticker"]
    if unit == "per_sector":
        return rnd["sid"], rnd["sector"]
    if unit == "pooled":
        return np.zeros(len(rnd["tid"]), dtype=np.int64), \
            np.full(len(rnd["tid"]), "ALL")
    sys.exit(f"unknown unit {unit}")


def run_arm(rnd, arm, device, unit="per_ticker", seed=SEED, permute=False,
            epochs=EPOCHS, verbose=False):
    """Train every model this arm needs and report the per ticker macro figure.

    Whichever unit is used, the reported number is built the same way: score
    each ticker on its own test days, then average over tickers. This is the
    primary figure the design document asks for, and holding it fixed is what
    makes per ticker, per sector and pooled directly comparable.
    """
    started = time.perf_counter()
    idx_tr, idx_te = rnd["idx_train"], rnd["idx_test"]
    key, label = group_key(rnd, unit)
    tid = rnd["tid"]

    rows, per_ticker, skipped = [], [], []
    pooled_p, pooled_y = [], []

    for g in np.unique(key[idx_te]):
        tr = idx_tr[key[idx_tr] == g]
        te = idx_te[key[idx_te] == g]
        gname = label[te[0]] if len(te) else str(g)
        if len(tr) < MIN_TRAIN or len(te) == 0:
            skipped.append(gname)
            continue
        t0 = time.perf_counter()
        p, y, info = fit_predict(rnd, arm, device, tr, te, seed, permute, epochs)
        secs = time.perf_counter() - t0
        pooled_p.append(p)
        pooled_y.append(y)

        # score each ticker separately, even when one model covers several
        for t in np.unique(tid[te]):
            mask = tid[te] == t
            if mask.sum() < MIN_TEST:
                continue
            m = metrics(y[mask], p[mask])
            name = rnd["ticker"][te[mask][0]]
            if DUMP_PRED:
                # recorded only for tickers that clear MIN_TEST, so the
                # prediction file and lstm_runs.csv always cover the same
                # ticker-arms and never drift apart
                sel, pm, ym = te[mask], p[mask], y[mask]
                PRED_ROWS.extend(
                    dict(cutoff=rnd["cutoff"], arm=arm, model=MODEL,
                         features=FEATURE_SET, form=FORM, unit=unit,
                         ticker=name, date=str(rnd["date"][i]),
                         horizon=HORIZON, seed=seed,
                         permuted=int(permute), prob=round(float(pm[j]), 6),
                         y_true=int(ym[j]))
                    for j, i in enumerate(sel))
            rows.append(_row(rnd, arm, unit, name, gname, seed, permute,
                             dict(info, n_test=int(mask.sum())), m, secs, device))
            per_ticker.append(m)
            if verbose:
                print(f"      {name:<6} [{gname[:14]:<14}] "
                      f"up {100*m['pred_up']:5.1f}%  "
                      f"acc {100*m['accuracy']:5.1f}%  "
                      f"(base {100*m['baseline']:5.1f}%)  "
                      f"mcc {m['mcc']:+.3f}  auc {m['auc']:.3f}")

    if not per_ticker:
        sys.exit(f"{rnd['cutoff']} {arm}: every group was skipped")

    macro = {k: float(np.mean([d[k] for d in per_ticker])) for k in per_ticker[0]}
    pooled = metrics(np.concatenate(pooled_y), np.concatenate(pooled_p))
    degen = sum(1 for d in per_ticker if d["pred_up"] < 0.05 or d["pred_up"] > 0.95)
    summary = dict(macro, n_models=len(pooled_p), n_scored=len(per_ticker),
                   skipped=len(skipped), degenerate=degen,
                   pooled_acc=pooled["accuracy"],
                   up_sd=float(np.std([d["pred_up"] for d in per_ticker])),
                   acc_sd=float(np.std([d["accuracy"] for d in per_ticker])))

    secs = time.perf_counter() - started
    print(f"  {arm:<17} called up {100*summary['pred_up']:5.1f}%"
          f" +/-{100*summary['up_sd']:4.1f}   "
          f"macro acc {100*summary['accuracy']:5.1f}%"
          f" +/-{100*summary['acc_sd']:4.1f}  "
          f"(baseline {100*summary['baseline']:5.1f}%)  "
          f"bal {100*summary['balanced_acc']:5.1f}%  "
          f"mcc {summary['mcc']:+.3f}  auc {summary['auc']:.3f}  |  "
          f"one sided {degen}/{len(per_ticker)}  "
          f"{summary['n_models']} model(s)  {secs:5.1f}s")
    return rows, summary


TAG = ""


def _tagged(base):
    """Build the filename for this horizon and this configuration.

    Order matters: horizon first, then tag, so sorting the artifacts folder
    groups the horizons together.
    """
    stem = base.stem
    if HORIZON != 1:
        stem = f"{stem}_h{HORIZON}"
    if TAG:
        stem = f"{stem}_{TAG}"
    return base if stem == base.stem else base.with_name(f"{stem}.csv")


def results_path():
    """One results file per horizon.

    lstm_runs.csv already holds the Milestone 7 runs under a fixed schema, and
    appending a horizon column to it would misalign every existing row. A
    separate file per horizon keeps the old artifact readable and makes it
    impossible to compare a one day run against a three day run by accident.
    """
    return _tagged(RESULTS)


def predictions_path():
    return _tagged(PREDICTIONS)


def preflight_row_schema():
    """Build one probe row before any training starts.

    append_results is called once, at the very end. So a schema mismatch used
    to surface after the entire ablation had run and every one of those models
    was thrown away. This costs microseconds and turns that into an immediate
    failure.

    The probe deliberately includes the validation arrays that fit_predict
    returns, because those are exactly what broke it.
    """
    probe_info = dict(n_train=1, n_val=1, n_test=1, n_inputs=1, n_params=1,
                      epochs_run=1, best_epoch=1, val_loss=0.0,
                      val_pred=np.zeros(2), val_y=np.zeros(2))
    probe_m = dict(pred_up=0.0, test_up=0.0, accuracy=0.0, baseline=0.0,
                   balanced_acc=0.0, mcc=0.0, auc=0.0)
    row = _row({"cutoff": "1970-01-01"}, "technical", "per_ticker", "T", "T",
               0, False, probe_info, probe_m, 0.0, "cpu")
    buf = io.StringIO()
    csv.DictWriter(buf, fieldnames=FIELDS).writerows([row])
    return True


def append_results(rows):
    RESULTS.parent.mkdir(exist_ok=True)
    target = results_path()
    new = not target.exists()
    with target.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"\n{len(rows)} model result(s) appended to "
          f"{target.relative_to(REPO_ROOT)}")


def write_predictions(rows):
    """Overwrite, never append. Appending would silently mix two runs into
    one file and a later paired test would compare a model against itself
    under a different seed without anything saying so."""
    PREDICTIONS.parent.mkdir(exist_ok=True)
    out = predictions_path()
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=PRED_FIELDS)
        w.writeheader()
        w.writerows(rows)
    arms = sorted({r["arm"] for r in rows})
    print(f"{len(rows):,} per row predictions written to "
          f"{out.relative_to(REPO_ROOT)} "
          f"({len(arms)} arms: {', '.join(arms)})")


def pick_device(want):
    if want == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device("cuda")


def self_test(frame, device):
    rnd = build_round(frame, CUTOFFS[0])

    # validation is the tail of the training period, per ticker
    tid = rnd["tid"]
    for t in np.unique(tid[rnd["idx_train"]])[:5]:
        idx = rnd["idx_train"][tid[rnd["idx_train"]] == t]
        tr_mask, val_mask = date_split(rnd, idx)
        d = rnd["date"][idx]
        assert np.sort(d[val_mask])[0] >= np.sort(d[tr_mask])[-1], \
            "validation overlaps the training slice in time"
        assert np.sort(d[val_mask])[-1] < rnd["cutoff"], \
            "validation crosses the cutoff"
        assert 0.05 < val_mask.mean() < 0.30, "validation slice is the wrong size"

    # a per ticker model only ever sees its own ticker
    t = np.unique(tid[rnd["idx_test"]])[0]
    tr = rnd["idx_train"][tid[rnd["idx_train"]] == t]
    off = np.arange(-(WINDOW - 1), 1)
    assert (tid[tr[:, None] + off[None, :]] == t).all(), \
        "a per ticker training window reaches into another ticker"

    # metrics behave the way the reporting relies on
    y = np.array([0, 1] * 50)
    always_up = metrics(y, np.full(100, 0.9))
    assert always_up["accuracy"] == 0.5 and always_up["pred_up"] == 1.0
    assert abs(always_up["balanced_acc"] - 0.5) < 1e-9, \
        "balanced accuracy does not punish a one sided model"
    assert always_up["mcc"] == 0.0, "mcc does not punish a one sided model"
    perfect = metrics(y, y.astype(float))
    assert perfect["accuracy"] == 1.0 and abs(perfect["auc"] - 1.0) < 1e-9

    # the same seed gives the same model twice
    tr = rnd["idx_train"][tid[rnd["idx_train"]] == t]
    te = rnd["idx_test"][tid[rnd["idx_test"]] == t]
    a = fit_predict(rnd, "technical", device, tr, te, SEED, False, 2)
    b = fit_predict(rnd, "technical", device, tr, te, SEED, False, 2)
    assert np.array_equal(a[0], b[0]), "two models with the same seed disagree"

    # every arm builds at its own width
    for fs, arms in ARM_SETS.items():
        for arm, cols in arms.items():
            assert design(rnd, te, arm, fs, "window").shape[1:] == \
                (WINDOW, len(cols)), f"{fs}/{arm} has the wrong window shape"
            assert design(rnd, te, arm, fs, "summary").shape[1] == \
                len(summary_names(arm, fs)), f"{fs}/{arm} summary width is wrong"

    print(f"self-test passed: per ticker windows stay inside their ticker, "
          f"validation is the training tail, metrics punish a one sided model, "
          f"models are reproducible ({LAYERS} layers, hidden {HIDDEN})")


def main():
    global MODEL, FEATURE_SET, FORM, DUMP_PRED, HORIZON, TAG
    global HIDDEN, LAYERS, DROPOUT, LR, POS_WEIGHT, SELECT_ON

    ap = argparse.ArgumentParser(description="train the baseline LSTM")
    ap.add_argument("--round", type=int, help="1 based round number")
    ap.add_argument("--rounds", default=None, help="all, or 1,2,3")
    ap.add_argument("--arm", default="all", help="one arm name, or all")
    ap.add_argument("--unit", default="per_ticker",
                    choices=["per_ticker", "per_sector", "pooled"],
                    help="per_ticker is the registered design, per_sector is "
                         "the fallback it names, pooled is a diagnostic")
    ap.add_argument("--model", default="lstm", choices=["lstm", "logistic"])
    # Hyperparameters. Every default below reproduces the registered run
    # exactly, so existing commands are unaffected. They are exposed so the
    # class collapse can be diagnosed and fixed on the TRAINING window, which
    # is what lstm_tune.py does.
    ap.add_argument("--hidden", type=int, default=HIDDEN)
    ap.add_argument("--layers", type=int, default=LAYERS)
    ap.add_argument("--dropout", type=float, default=DROPOUT)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--pos-weight", default="none",
                    help="none (registered), auto (neg/pos), or a number")
    ap.add_argument("--select-on", default="loss",
                    choices=["loss", "auc", "balacc"],
                    help="which validation metric picks the kept epoch. "
                         "loss is the registered behaviour and can prefer a "
                         "collapsed model")
    ap.add_argument("--features", default="full", choices=list(ARM_SETS),
                    help="pruned drops the columns that measured nothing on "
                         "the pre-2020 window")
    ap.add_argument("--repr", dest="form", default="window",
                    choices=["window", "summary"],
                    help="summary narrows twenty days to a few numbers per "
                         "feature; requires --model logistic")
    ap.add_argument("--min-calls", type=int, default=DEFAULT_MIN_CALLS)
    ap.add_argument("--horizon", type=int, default=1, choices=sorted(TARGET_COL),
                    help="trading days ahead the target looks. 1 is the "
                         "registered primary, 3 the declared secondary. "
                         "Results and predictions go to their own file per "
                         "horizon.")
    ap.add_argument("--tag", default="",
                    help="suffix for the results and prediction filenames. "
                         "Use it whenever the model configuration is not the "
                         "registered one, so tuned rows never land in the "
                         "same headerless file as the registered run. The "
                         "file itself records no hidden size or loss "
                         "weighting, so the filename is the only thing that "
                         "can tell two configurations apart.")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--permute", action="store_true",
                    help="shuffle training labels, the leakage control")
    ap.add_argument("--verbose", action="store_true", help="per ticker detail")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--dump-predictions", action="store_true",
                    help="also write per row predicted probabilities to "
                         "artifacts/predictions.csv, which h2_test.py "
                         "--predictions reads to compare arms")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    MODEL, FEATURE_SET, FORM = args.model, args.features, args.form
    DUMP_PRED = args.dump_predictions
    HORIZON = args.horizon
    HIDDEN, LAYERS = args.hidden, args.layers
    DROPOUT, LR = args.dropout, args.lr
    POS_WEIGHT, SELECT_ON = args.pos_weight, args.select_on
    TAG = re.sub(r"[^A-Za-z0-9_-]", "", args.tag)
    if args.tag and not TAG:
        sys.exit("--tag must contain at least one letter or digit, because it "
                 "becomes part of a filename.")
    registered = (MODEL == "lstm" and HIDDEN == 64 and LAYERS == 2
                  and POS_WEIGHT == "none" and SELECT_ON == "loss")
    if MODEL == "lstm" and not registered and not TAG:
        sys.exit(
            "This is not the registered LSTM configuration (64 hidden, 2 "
            "layers, unweighted loss, epoch chosen on validation loss), and "
            "no --tag was given. The results file records no configuration "
            "columns, so these rows would be indistinguishable from the "
            "registered run's rows once written. Pass --tag tuned, or "
            "whatever names this configuration.")
    if FORM == "summary" and MODEL != "logistic":
        sys.exit("--repr summary has no time axis, so it cannot feed an LSTM. "
                 "Use --model logistic, or --repr window.")
    preflight_row_schema()
    device = pick_device(args.device)
    frame = open_frame(args.min_calls, args.horizon)

    if args.self_test:
        self_test(frame, device)
        return

    if args.rounds == "all":
        chosen = list(range(1, len(CUTOFFS) + 1))
    elif args.rounds:
        chosen = [int(x) for x in args.rounds.split(",")]
    elif args.round:
        chosen = [args.round]
    else:
        sys.exit("give --round N or --rounds all")
    arms = list(ARM_SETS[FEATURE_SET]) if args.arm == "all" else [args.arm]

    scaler = {"per_ticker": "per_ticker", "per_sector": "per_sector",
              "pooled": "global"}[args.unit]
    widths = {a: (len(arm_features(a, FEATURE_SET)) * WINDOW if FORM == "window"
                  else len(summary_names(a, FEATURE_SET))) for a in arms}
    print(f"device {device}   unit {args.unit}   scaler {scaler}   "
          f"model {MODEL}{f' {LAYERS}x{HIDDEN}' if MODEL == 'lstm' else ''}   "
          f"features {FEATURE_SET}   form {FORM}   "
          f"horizon {HORIZON} ({TARGET_COL[HORIZON]})   "
          f"inputs {min(widths.values())} to {max(widths.values())}   "
          f"seed {args.seed}"
          f"{'   PERMUTED LABELS' if args.permute else ''}")

    rows = []
    wall = time.perf_counter()
    for n in chosen:
        cutoff = CUTOFFS[n - 1]
        rnd = build_round(frame, cutoff, scaler=scaler)
        n_tick = len(np.unique(rnd["tid"][rnd["idx_test"]]))
        print(f"\nround {n:>2}  cutoff {cutoff}  test to {rnd['span_end']}  "
              f"{n_tick} tickers  train {len(rnd['idx_train']):,}  "
              f"test {len(rnd['idx_test']):,}")
        for arm in arms:
            r, _ = run_arm(rnd, arm, device, unit=args.unit, seed=args.seed,
                           permute=args.permute, epochs=args.epochs,
                           verbose=args.verbose)
            rows.extend(r)

    total = time.perf_counter() - wall
    per = total / max(1, len(rows))
    n_groups = {"per_ticker": 38, "per_sector": 8, "pooled": 1}[args.unit]
    full = len(CUTOFFS) * len(ARM_SETS[FEATURE_SET]) * n_groups
    print(f"\n{len(rows)} scored ticker-arms in {total:.0f}s")
    print(f"wall clock {total:.0f}s for {len(chosen)} round(s) x {len(arms)} arm(s) "
          f"at unit {args.unit}; the full {full:,} model ablation extrapolates "
          f"to {total / max(1, len(chosen) * len(arms)) * len(CUTOFFS) * len(ARM_SETS[FEATURE_SET]) / 3600:.1f}h")
    if not args.no_save:
        append_results(rows)
        if DUMP_PRED:
            write_predictions(PRED_ROWS)


if __name__ == "__main__":
    main()
