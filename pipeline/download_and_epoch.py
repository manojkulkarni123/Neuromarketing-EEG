"""
Stage 2 (local, automated) -- download each subject's raw EEG from the public
OpenNeuro ds002739 S3 bucket, epoch it, append to a compact local .npz, then
delete the raw files before moving to the next subject.

No Octave, no Colab, no manual upload: scipy.io.loadmat(struct_as_record=False,
squeeze_me=True) reads these MATLAB-5 struct files directly (verified against
sub-09). Only ~1.5GB of raw data is ever on disk at once, since each subject's
raw files are deleted right after epoching -- required because the full
24-subject EEG-only dataset is ~38GB and this machine has ~22GB free.

Epoching parameters are fixed from the team's prior Stage 1 feasibility sweep
(see ../CLAUDE.md): 300ms window ending 150ms before each trial's own response,
downsampled 1000Hz -> 250Hz. This retains 99.5% of trials pooled, >=94.3% per
subject.
"""
import os
import re
import sys
import glob
import gc
import json
import time
import shutil
import subprocess
from collections import Counter

import numpy as np
from scipy.io import loadmat

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_TMP_DIR = os.path.join(PROJECT_ROOT, "data", "raw_tmp")
OUT_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "eeg_epochs_compact.npz")
LOG_PATH = os.path.join(PROJECT_ROOT, "data", "processed", "extraction_log.json")

S3_BUCKET = "s3://openneuro.org/ds002739"
SUBJECTS = [f"{i:02d}" for i in range(1, 25)]  # sub-01 .. sub-24
RUNS = ["01", "02"]

WINDOW_LEN_MS = 300
BUFFER_MS = 150
ORIG_FS = 1000
TARGET_FS = 250
DOWNSAMPLE_FACTOR = ORIG_FS // TARGET_FS
N_SAMPLES_OUT = int(WINDOW_LEN_MS / 1000 * TARGET_FS)


def s3_download(remote_path, local_path):
    if os.path.exists(local_path):
        return
    cmd = ["aws", "s3", "cp", "--no-sign-request", "--only-show-errors", remote_path, local_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not os.path.exists(local_path):
        raise RuntimeError(f"Download failed for {remote_path}: {result.stderr[:500]}")


def load_eeg_raw(mat_path):
    d = loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    Y = d["EEGdata"].Y  # (n_channels, n_samples) at 1000 Hz (eeg.fd == 1000)
    return np.asarray(Y)


def epoch_subject_run(subj, run, data_path, events_path):
    ev = loadmat(events_path)
    tstim = ev["tstim"].squeeze().astype(float)
    confidence = ev["confidence"].squeeze().astype(int)
    accuracy = ev["accuracy"].squeeze().astype(int)
    choice = ev["choice"].squeeze().astype(int)
    dotdir = ev["dotdirection"].squeeze().astype(int)
    RT = ev["RT"].squeeze().astype(float)

    EEG = load_eeg_raw(data_path)
    n_ch, n_samp = EEG.shape
    n_trials = len(tstim)

    X_all, conf_all, acc_all, choice_all, dotdir_all, rt_all, tidx_all = [], [], [], [], [], [], []
    n_kept, n_skip = 0, 0

    for t in range(n_trials):
        # RT (authoritative) rather than tresp, per the team's established note:
        # tresp - tstim disagrees with RT by up to ~84ms due to BIDS timestamp rounding.
        resp_time = tstim[t] + RT[t]
        win_end = int(round(resp_time - BUFFER_MS))
        win_start = win_end - WINDOW_LEN_MS

        if win_start < 0 or win_end > n_samp or win_start < int(tstim[t]):
            n_skip += 1
            continue

        seg = EEG[:, win_start:win_end]
        if seg.shape[1] != WINDOW_LEN_MS:
            n_skip += 1
            continue

        seg = seg[:, : DOWNSAMPLE_FACTOR * N_SAMPLES_OUT]
        seg = seg.reshape(n_ch, N_SAMPLES_OUT, DOWNSAMPLE_FACTOR).mean(axis=2)

        X_all.append(seg.astype(np.float32))
        conf_all.append(confidence[t])
        acc_all.append(accuracy[t])
        choice_all.append(choice[t])
        dotdir_all.append(dotdir[t])
        rt_all.append(RT[t])
        tidx_all.append(t)
        n_kept += 1

    del EEG
    gc.collect()

    if not X_all:
        return None, n_trials, n_kept, n_skip, n_ch

    X = np.stack(X_all)  # (n_epochs, n_channels, n_samples)
    batch = {
        "X": X,
        "subject": np.array([subj] * n_kept),
        "run": np.array([run] * n_kept),
        "confidence": np.array(conf_all),
        "accuracy": np.array(acc_all),
        "choice": np.array(choice_all),
        "dotdirection": np.array(dotdir_all),
        "RT": np.array(rt_all),
        "trial_index": np.array(tidx_all),
    }
    return batch, n_trials, n_kept, n_skip, n_ch


def merge_into(existing_path, batch):
    if batch is None:
        return
    if os.path.exists(existing_path):
        existing = np.load(existing_path, allow_pickle=True)
        existing = {k: existing[k] for k in existing.files}
        ch_existing = existing["X"].shape[1]
        ch_new = batch["X"].shape[1]
        if ch_existing != ch_new:
            min_ch = min(ch_existing, ch_new)
            print(f"  NOTE: channel count differs ({ch_existing} vs {ch_new}); "
                  f"cropping both to {min_ch}.")
            existing["X"] = existing["X"][:, :min_ch, :]
            batch["X"] = batch["X"][:, :min_ch, :]
        merged = {"X": np.concatenate([existing["X"], batch["X"]], axis=0)}
        for k in ["subject", "run", "confidence", "accuracy", "choice", "dotdirection", "RT", "trial_index"]:
            merged[k] = np.concatenate([existing[k], batch[k]])
    else:
        merged = batch

    merged["window_len_ms"] = WINDOW_LEN_MS
    merged["buffer_ms"] = BUFFER_MS
    merged["fs"] = TARGET_FS
    np.savez_compressed(existing_path, **merged)


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    skipped_log = []

    t_start = time.time()
    for subj in SUBJECTS:
        subj_dir = os.path.join(RAW_TMP_DIR, f"sub-{subj}")
        os.makedirs(subj_dir, exist_ok=True)

        for run in RUNS:
            data_name = f"EEG_data_sub-{subj}_run-{run}.mat"
            events_name = f"EEG_events_sub-{subj}_run-{run}.mat"
            data_path = os.path.join(subj_dir, data_name)
            events_path = os.path.join(subj_dir, events_name)

            print(f"[sub-{subj} run-{run}] downloading...", flush=True)
            try:
                s3_download(f"{S3_BUCKET}/sub-{subj}/EEG/{events_name}", events_path)
                s3_download(f"{S3_BUCKET}/sub-{subj}/EEG/{data_name}", data_path)
            except Exception as e:
                print(f"  FAILED download: {e}")
                skipped_log.append({"subject": subj, "run": run, "status": f"download failed: {e}"})
                continue

            print(f"[sub-{subj} run-{run}] epoching...", flush=True)
            try:
                batch, n_trials, n_kept, n_skip, n_ch = epoch_subject_run(subj, run, data_path, events_path)
                merge_into(OUT_PATH, batch)
                print(f"  kept {n_kept}/{n_trials} (skipped {n_skip}), channels={n_ch}")
                skipped_log.append({
                    "subject": subj, "run": run, "total": n_trials,
                    "kept": n_kept, "skipped": n_skip, "channels": n_ch,
                })
            except Exception as e:
                print(f"  FAILED epoching: {e}")
                skipped_log.append({"subject": subj, "run": run, "status": f"epoching failed: {e}"})

            # delete raw files immediately -- disk budget doesn't allow keeping them
            for p in (data_path, events_path):
                if os.path.exists(p):
                    os.remove(p)

        try:
            os.rmdir(subj_dir)
        except OSError:
            pass

        with open(LOG_PATH, "w") as f:
            json.dump(skipped_log, f, indent=2)

        elapsed_min = (time.time() - t_start) / 60
        print(f"=== sub-{subj} done. Elapsed so far: {elapsed_min:.1f} min ===\n", flush=True)

    print("\nAll subjects processed. Final summary:")
    d = np.load(OUT_PATH, allow_pickle=True)
    n_total = len(d["accuracy"])
    n_subjects = len(set(d["subject"]))
    print(f"Total epochs: {n_total}, subjects: {n_subjects} / 24")
    print(f"File size: {os.path.getsize(OUT_PATH) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
