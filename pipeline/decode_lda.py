"""
Stage 3 -- reconstruction of the paper's shrinkage-LDA decoding + validation
framework (see the "Detailed Design" / "Implementation" / "Results" slides):

- Features: each epoch (n_channels x 75 samples @ 250Hz) averaged into 3 equal
  time bins -> n_channels*3 features per trial.
- Classifier: LDA with Ledoit-Wolf shrinkage (sklearn's solver='lsqr',
  shrinkage='auto' implements this).
- Standardization fit on training folds only (via sklearn Pipeline, no leakage).
- Validation: 5-fold stratified CV x 5 repeats, per subject (decoding stays
  within-subject -- cross-subject electrode alignment was found unreliable).
- Significance: 200-permutation subject-specific null (labels shuffled within
  subject), plus group-level Wilcoxon signed-rank and one-sample t-test of
  subject AUCs against chance (0.5).
- Control decoder: same pipeline trained on ground-truth stimulus direction
  (dotdirection) instead of choice, to rule out a sensory-input confound.
- RQ4 (sequential effects): does a high-confidence trial change the odds of
  repeating the same choice on the next trial, vs. a low-confidence trial?

Targets: choice (RQ1), accuracy (RQ2). RQ3 (confidence calibration) is not
attempted here -- the post-response ERN/Pe window it needs is outside this
pre-response epoch, per the paper's own conclusion.
"""
import os
import json
import time

import numpy as np
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "eeg_epochs_compact.npz")
RESULTS_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "decoding_results.json")

N_BINS = 3
N_SPLITS = 5
N_REPEATS = 5
N_PERMUTATIONS = 200
RANDOM_STATE = 0

HIGH_CONF = {7, 8, 9}
LOW_CONF = {1, 2, 3}


def bin_features(X):
    """(n_trials, n_channels, n_samples) -> (n_trials, n_channels * N_BINS)."""
    n_trials, n_ch, n_samp = X.shape
    bin_edges = np.linspace(0, n_samp, N_BINS + 1).astype(int)
    bins = [X[:, :, bin_edges[i]:bin_edges[i + 1]].mean(axis=2) for i in range(N_BINS)]
    return np.concatenate(bins, axis=1)  # (n_trials, n_channels * N_BINS)


def make_lda_pipeline():
    return make_pipeline(
        StandardScaler(),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    )


def cv_auc(feats, labels, rng):
    """Mean AUC across N_SPLITS x N_REPEATS stratified CV, no leakage."""
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                  random_state=rng.integers(0, 2**31 - 1))
    aucs = []
    for train_idx, test_idx in cv.split(feats, labels):
        if len(set(labels[train_idx])) < 2 or len(set(labels[test_idx])) < 2:
            continue
        clf = make_lda_pipeline()
        clf.fit(feats[train_idx], labels[train_idx])
        scores = clf.predict_proba(feats[test_idx])[:, 1]
        aucs.append(roc_auc_score(labels[test_idx], scores))
    return float(np.mean(aucs)) if aucs else float("nan")


def subject_decode(feats, labels, rng):
    observed_auc = cv_auc(feats, labels, rng)

    null_aucs = np.empty(N_PERMUTATIONS)
    for i in range(N_PERMUTATIONS):
        perm_labels = rng.permutation(labels)
        null_aucs[i] = cv_auc(feats, perm_labels, rng)

    p_value = float((np.sum(null_aucs >= observed_auc) + 1) / (N_PERMUTATIONS + 1))
    return {
        "auc": observed_auc,
        "null_mean": float(np.nanmean(null_aucs)),
        "null_p95": float(np.nanpercentile(null_aucs, 95)),
        "p_value": p_value,
    }


def sequential_effect(confidence, choice, subject, run):
    """RQ4: does high vs low confidence on trial t change P(repeat choice) at t+1,
    within the same subject+run (so trial order is contiguous)."""
    rep_after_high, rep_after_low = [], []
    for s in set(subject.tolist()):
        for r in set(run[subject == s].tolist()):
            mask = (subject == s) & (run == r)
            c = confidence[mask]
            ch = choice[mask]
            for t in range(len(c) - 1):
                repeated = int(ch[t] == ch[t + 1])
                if c[t] in HIGH_CONF:
                    rep_after_high.append(repeated)
                elif c[t] in LOW_CONF:
                    rep_after_low.append(repeated)
    return {
        "pct_repeat_after_high_conf": 100 * float(np.mean(rep_after_high)) if rep_after_high else None,
        "n_after_high": len(rep_after_high),
        "pct_repeat_after_low_conf": 100 * float(np.mean(rep_after_low)) if rep_after_low else None,
        "n_after_low": len(rep_after_low),
    }


def group_stats(subject_aucs):
    subject_aucs = np.array(subject_aucs)
    subject_aucs = subject_aucs[~np.isnan(subject_aucs)]
    t_stat, t_p = stats.ttest_1samp(subject_aucs, 0.5)
    try:
        w_stat, w_p = stats.wilcoxon(subject_aucs - 0.5)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    return {
        "mean_auc": float(subject_aucs.mean()),
        "sd_auc": float(subject_aucs.std(ddof=1)),
        "n_subjects": int(len(subject_aucs)),
        "ttest_t": float(t_stat), "ttest_p": float(t_p),
        "wilcoxon_w": float(w_stat), "wilcoxon_p": float(w_p),
    }


def main():
    d = np.load(DATA_PATH, allow_pickle=True)
    X, subject = d["X"], d["subject"]
    choice, accuracy, dotdir, confidence, run = (
        d["choice"], d["accuracy"], d["dotdirection"], d["confidence"], d["run"],
    )

    subjects = sorted(set(subject.tolist()), key=lambda s: int(s))
    print(f"Loaded {len(subject)} epochs across {len(subjects)} subjects.")

    results = {"choice": {}, "accuracy": {}, "control_stimulus": {}}
    t0 = time.time()

    for si, s in enumerate(subjects):
        mask = subject == s
        feats = bin_features(X[mask])
        rng = np.random.default_rng(RANDOM_STATE + int(s))

        for target_name, labels in [
            ("choice", choice[mask]),
            ("accuracy", accuracy[mask]),
            ("control_stimulus", dotdir[mask]),
        ]:
            labels_binary = (labels == np.unique(labels)[1]).astype(int) if len(set(labels)) == 2 else labels
            res = subject_decode(feats, labels_binary, rng)
            results[target_name][s] = res

        elapsed = time.time() - t0
        print(f"[{si+1}/{len(subjects)}] sub-{s} done "
              f"(choice AUC={results['choice'][s]['auc']:.3f}, "
              f"accuracy AUC={results['accuracy'][s]['auc']:.3f}, "
              f"stimulus AUC={results['control_stimulus'][s]['auc']:.3f}) "
              f"-- elapsed {elapsed/60:.1f} min", flush=True)

    summary = {
        "choice": group_stats([results["choice"][s]["auc"] for s in subjects]),
        "accuracy": group_stats([results["accuracy"][s]["auc"] for s in subjects]),
        "control_stimulus": group_stats([results["control_stimulus"][s]["auc"] for s in subjects]),
        "sequential_effect": sequential_effect(confidence, choice, subject, run),
        "n_significant_choice": sum(1 for s in subjects if results["choice"][s]["p_value"] < 0.05),
        "n_significant_accuracy": sum(1 for s in subjects if results["accuracy"][s]["p_value"] < 0.05),
    }

    with open(RESULTS_PATH, "w") as f:
        json.dump({"per_subject": results, "summary": summary}, f, indent=2)

    print("\n=== SUMMARY (compare against paper: choice AUC 0.558, accuracy AUC 0.537,"
          " stimulus control AUC 0.510, 8/24 and 4/24 subjects significant) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
