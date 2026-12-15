"""
Stage 4 -- EEGNet (compact CNN) decoder, per the team's own "Next steps" slide:
benchmark a CNN that learns spatial/temporal filters directly from raw EEG
against the Stage 3 shrinkage-LDA baseline (decode_lda.py), reusing its
group_stats/sequential_effect helpers so both stages report numbers the same
way.

VALIDATION IS DELIBERATELY LIGHTER THAN decode_lda.py -- disclose this, don't
hide it. Measured on this machine (CPU only, torch.cuda.is_available()==False,
verified): one EEGNet fold fit costs ~5-15s depending on epoch count, vs.
milliseconds for LDA. decode_lda.py's full scheme (5x5 CV x 200 permutations
x 24 subjects x 3 targets) would cost ~80 hours for EEGNet on this hardware --
not viable in a one-week timeline. So this script instead:
- Runs a single 5-fold CV (no repeats) per subject/target for the point AUC
  estimate (~24 subjects x 3 targets x 5 folds x ~8s = ~1 hour total).
- Skips the 200-permutation per-subject null entirely (that's the expensive
  part) -- so unlike decode_lda.py, this script does NOT report a per-subject
  "N/24 individually significant" count.
- Establishes significance at the GROUP level only: one-sample t-test and
  Wilcoxon signed-rank of the 24 subject AUCs against chance (0.5) --
  matching how the paper's own headline claims are actually framed ("mean AUC
  0.558, reliably above chance"), just not the secondary per-subject count.
- Adds a paired comparison (Wilcoxon + t-test) of EEGNet's per-subject AUCs
  against decode_lda.py's per-subject AUCs, loaded from
  data/processed/decoding_results.json if present -- this directly answers
  the actual question the Next Steps slide asks ("does EEGNet outperform the
  LDA baseline?"), which per-subject permutation nulls don't answer anyway.
- `permutation_null_for_subject()` is kept below, unused by main(), for
  optionally checking one specific subject's individual significance later
  (e.g. only the subjects LDA already flagged) without paying the full cost
  for all 24.

Input epochs are tiny (58 channels x 75 samples = 300ms @ 250Hz), so kernel
sizes/pooling are scaled down from the original EEGNet paper's defaults (which
assume ~500ms+ windows at 128Hz) to fit this window without collapsing it to
nothing.
"""
import os
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy import stats

from decode_lda import group_stats, sequential_effect, DATA_PATH

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "decoding_results_eegnet.json")
LDA_RESULTS_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "decoding_results.json")

N_SPLITS = 5
N_EPOCHS = 20
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
RANDOM_STATE = 0
N_PERMUTATIONS_IF_USED = 50  # only relevant if permutation_null_for_subject() is called manually

torch.manual_seed(RANDOM_STATE)


class EEGNetCompact(nn.Module):
    """Scaled down for a 58-channel x 75-sample (300ms @ 250Hz) input."""

    def __init__(self, n_channels, n_samples, n_classes=2, F1=8, D=2, F2=16,
                 kernel_length=25, dropout=0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kernel_length), padding="same", bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False),  # depthwise spatial filter
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 3)),
            nn.Dropout(dropout),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 15), padding="same", groups=F1 * D, bias=False),  # depthwise
            nn.Conv2d(F1 * D, F2, (1, 1), bias=False),  # pointwise
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            flat_dim = self.block2(self.block1(dummy)).numel()
        self.classifier = nn.Linear(flat_dim, n_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = x.flatten(1)
        return self.classifier(x)


def train_and_score(X_train, y_train, X_test, y_test, n_channels, n_samples):
    """Fit one EEGNet fold, return test-set AUC (probability of class 1)."""
    model = EEGNetCompact(n_channels, n_samples)

    class_counts = np.bincount(y_train, minlength=2).astype(np.float32)
    class_counts[class_counts == 0] = 1.0
    weights = torch.tensor(class_counts.sum() / (2 * class_counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    Xt = torch.tensor(X_train, dtype=torch.float32).unsqueeze(1)  # (n, 1, ch, samples)
    yt = torch.tensor(y_train, dtype=torch.long)

    model.train()
    n = Xt.shape[0]
    for _epoch in range(N_EPOCHS):
        perm = torch.randperm(n)
        for i in range(0, n, BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            optimizer.zero_grad()
            out = model(Xt[idx])
            loss = criterion(out, yt[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        Xv = torch.tensor(X_test, dtype=torch.float32).unsqueeze(1)
        probs = torch.softmax(model(Xv), dim=1)[:, 1].numpy()

    if len(set(y_test)) < 2:
        return float("nan")
    return float(roc_auc_score(y_test, probs))


def cv_auc(X, labels, n_channels, n_samples, rng):
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                          random_state=int(rng.integers(0, 2**31 - 1)))
    aucs = []
    for train_idx, test_idx in cv.split(X, labels):
        if len(set(labels[train_idx])) < 2 or len(set(labels[test_idx])) < 2:
            continue
        aucs.append(train_and_score(X[train_idx], labels[train_idx],
                                     X[test_idx], labels[test_idx],
                                     n_channels, n_samples))
    return float(np.nanmean(aucs)) if aucs else float("nan")


def permutation_null_for_subject(X, labels, n_channels, n_samples, rng,
                                  n_permutations=N_PERMUTATIONS_IF_USED):
    """Not called by main() by default -- see module docstring. Costs
    ~n_permutations x N_SPLITS x ~8s, e.g. ~7 min at n_permutations=50."""
    observed_auc = cv_auc(X, labels, n_channels, n_samples, rng)
    null_aucs = np.array([
        cv_auc(X, rng.permutation(labels), n_channels, n_samples, rng)
        for _ in range(n_permutations)
    ])
    p_value = float((np.sum(null_aucs >= observed_auc) + 1) / (n_permutations + 1))
    return {"auc": observed_auc, "null_mean": float(np.nanmean(null_aucs)), "p_value": p_value}


def paired_vs_lda(eegnet_results, lda_results, subjects, target):
    if lda_results is None:
        return None
    eegnet_aucs = np.array([eegnet_results[target][s]["auc"] for s in subjects])
    lda_aucs = np.array([lda_results["per_subject"][target][s]["auc"] for s in subjects])
    valid = ~(np.isnan(eegnet_aucs) | np.isnan(lda_aucs))
    diff = eegnet_aucs[valid] - lda_aucs[valid]
    t_stat, t_p = stats.ttest_1samp(diff, 0.0)
    try:
        w_stat, w_p = stats.wilcoxon(diff)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    return {
        "n_subjects": int(valid.sum()),
        "mean_diff_eegnet_minus_lda": float(diff.mean()),
        "eegnet_wins": int(np.sum(diff > 0)),
        "lda_wins": int(np.sum(diff < 0)),
        "ttest_p": float(t_p),
        "wilcoxon_p": float(w_p),
    }


def main():
    d = np.load(DATA_PATH, allow_pickle=True)
    X_all, subject = d["X"], d["subject"]
    choice, accuracy, dotdir, confidence, run = (
        d["choice"], d["accuracy"], d["dotdirection"], d["confidence"], d["run"],
    )
    n_channels, n_samples = X_all.shape[1], X_all.shape[2]

    subjects = sorted(set(subject.tolist()), key=lambda s: int(s))
    print(f"Loaded {len(subject)} epochs across {len(subjects)} subjects. "
          f"Input shape per trial: ({n_channels}, {n_samples})")

    results = {"choice": {}, "accuracy": {}, "control_stimulus": {}}
    t0 = time.time()

    for si, s in enumerate(subjects):
        mask = subject == s
        X = X_all[mask]
        rng = np.random.default_rng(RANDOM_STATE + int(s))

        for target_name, labels in [
            ("choice", choice[mask]),
            ("accuracy", accuracy[mask]),
            ("control_stimulus", dotdir[mask]),
        ]:
            labels_binary = (labels == np.unique(labels)[1]).astype(int) if len(set(labels)) == 2 else labels
            auc = cv_auc(X, labels_binary, n_channels, n_samples, rng)
            results[target_name][s] = {"auc": auc}

        elapsed = time.time() - t0
        print(f"[{si+1}/{len(subjects)}] sub-{s} done "
              f"(choice AUC={results['choice'][s]['auc']:.3f}, "
              f"accuracy AUC={results['accuracy'][s]['auc']:.3f}, "
              f"stimulus AUC={results['control_stimulus'][s]['auc']:.3f}) "
              f"-- elapsed {elapsed/60:.1f} min", flush=True)

    lda_results = None
    if os.path.exists(LDA_RESULTS_PATH):
        with open(LDA_RESULTS_PATH) as f:
            lda_results = json.load(f)

    summary = {
        "choice": group_stats([results["choice"][s]["auc"] for s in subjects]),
        "accuracy": group_stats([results["accuracy"][s]["auc"] for s in subjects]),
        "control_stimulus": group_stats([results["control_stimulus"][s]["auc"] for s in subjects]),
        "sequential_effect": sequential_effect(confidence, choice, subject, run),
        "vs_lda_choice": paired_vs_lda(results, lda_results, subjects, "choice"),
        "vs_lda_accuracy": paired_vs_lda(results, lda_results, subjects, "accuracy"),
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump({"per_subject": results, "summary": summary}, f, indent=2)

    print("\n=== EEGNet SUMMARY (group-level only -- see module docstring for why "
          "per-subject significance counts aren't reported here) ===")
    print(json.dumps(summary, indent=2))
    if lda_results is None:
        print("\nNOTE: decode_lda.py hasn't been run yet (no decoding_results.json found), "
              "so the vs_lda_* paired comparison is null. Run decode_lda.py first for that.")


if __name__ == "__main__":
    main()
