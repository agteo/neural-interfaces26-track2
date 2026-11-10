"""NB-091a: extra training windows from the unused part of every public PROTEUS trial.

Every cue in every public command run (Acquisition and OnlineRaw, Graz and BrainHero; 84 runs,
2655 cues) lasts 8.0 s, but the competition window covers only cue + 1 s to cue + 5 s.  This script
re-runs the exact competition chain (`chain` from NB-089a: notch 50/60 Hz multiples, band-pass
0.1-75 Hz at 500 Hz, resample to 120 Hz, microvolts; fidelity 1.0000 in NB-089a) on every command-run
EDF and cuts, per cue, the competition window (offset 1 s) plus extra windows at offsets 2, 3 and
4 s after the cue (the last one ends at cue + 8 s, the end of the trial).

Matching: the offset-1 window of every cue must reproduce one cached window
(`outputs/NB-056/raw_all.npz`) with correlation >= 0.999 (best of +-2 sample shifts; the same shift
is applied to the extras), with the same label.  Every cached window must be matched exactly once;
otherwise the script stops.  Extras are stored against the cached window's (stream, run, onset) key.

Output: outputs/NB-091/extra_windows.npz with key_stream, key_run, key_onset (cache keys), y,
offsets (2, 3, 4), x_extra (N, 3, 41, 480) float32, valid (N, 3) bool, match_corr (N,).
Per-run parts in outputs/NB-091/parts_a (resumable, atomic).  CPU only, about 10-20 min.
"""
import json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb089a_build_external_cache import PROTEUS_DIR, RAW_CACHE, SFREQ, chain, window  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-091"
PARTS = OUT / "parts_a"
CHANNELS = ROOT / "tracks/bci_decoding/outputs/NB-089/proteus_channels.json"
EXTRA_OFFSETS = (2.0, 3.0, 4.0)
LABELS = {"mi": 0, "sub": 1, "word": 2}
MIN_CORR = 0.999


def atomic_savez(path, **arrays):
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, **arrays); os.replace(tmp, path)


def unit(v):
    v = v.astype(np.float32).ravel(); v = v - v.mean(); return v / (np.linalg.norm(v) + 1e-12)


def build_run(edf, channels, flat, cache_y):
    part = PARTS / (edf.name.replace("_eeg.edf", "") + ".npz")
    if part.exists():
        return
    import mne
    raw = mne.io.read_raw_edf(str(edf), preload=True, verbose="ERROR")
    raw.pick(channels)  # PROTEUS EDF channel order, as fixed by the NB-089a fidelity check
    data = chain(raw).get_data() * 1e6
    ev = pd.read_csv(str(edf).replace("_eeg.edf", "_events.tsv"), sep="\t")
    cues = ev[ev["trial_type"].isin(list(LABELS))]
    shifts = (-2, -1, 0, 1, 2); cand, owner = [], []
    for c, onset in enumerate(cues["onset"].to_numpy()):
        for shift in shifts:
            w = window(data, onset + 1.0 + shift / SFREQ)
            if w is not None:
                cand.append(unit(w)); owner.append((c, shift))
    sims = flat @ np.array(cand).T if cand else np.zeros((len(flat), 0))   # one pass over the cache per run
    top_j, top_s = sims.argmax(0), sims.max(0)
    idx, corr, ys, xs, valid = [], [], [], [], []
    for c, (onset, tt) in enumerate(zip(cues["onset"].to_numpy(), cues["trial_type"].to_numpy())):
        best = (-1.0, 0, -1)
        for k, (cc, shift) in enumerate(owner):
            if cc == c and top_s[k] > best[0]:
                best = (float(top_s[k]), shift, int(top_j[k]))
        if best[2] < 0 or best[0] < MIN_CORR:
            continue  # cue not in the cache (dropped by the kit); no extras
        if cache_y[best[2]] != LABELS[tt]:
            sys.exit(f"{edf.name} cue {onset}: label {tt} != cached label {cache_y[best[2]]}")
        ex, ok = [], []
        for o in EXTRA_OFFSETS:
            w = window(data, onset + o + best[1] / SFREQ)
            ok.append(w is not None); ex.append(w if w is not None else np.zeros((len(channels), 480)))
        idx.append(best[2]); corr.append(best[0]); ys.append(LABELS[tt])
        xs.append(np.stack(ex).astype(np.float32)); valid.append(ok)
    PARTS.mkdir(parents=True, exist_ok=True)
    atomic_savez(part, idx=np.array(idx, int), corr=np.array(corr), y=np.array(ys, int),
                 x=np.array(xs, np.float32).reshape(-1, len(EXTRA_OFFSETS), len(channels), 480),
                 valid=np.array(valid, bool).reshape(-1, len(EXTRA_OFFSETS)))
    print(f"{edf.name}: {len(cues)} cues, {len(idx)} matched, min corr {min(corr) if corr else float('nan'):.5f}", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    channels = json.loads(CHANNELS.read_text(encoding="utf-8"))
    z = np.load(RAW_CACHE); splits = ("train", "val", "test")
    cat = lambda n: np.concatenate([z[f"{s}_{n}"] for s in splits])
    cache_x = cat("x").astype(np.float32)
    flat = cache_x.reshape(len(cache_x), -1); flat = flat - flat.mean(1, keepdims=True)
    flat /= np.linalg.norm(flat, axis=1, keepdims=True) + 1e-12
    del cache_x
    cache_y, stream, run, onset = cat("y"), cat("stream"), cat("run"), cat("onset")
    edfs = sorted(p for p in PROTEUS_DIR.glob("sub-*/ses-*/eeg/*_eeg.edf")
                  if re.search(r"task-(Acquisition|OnlineRaw)(Graz|BH)_", p.name))
    print(f"{len(edfs)} command runs, {len(flat)} cached windows", flush=True)
    for edf in edfs:
        build_run(edf, channels, flat, cache_y)
    del flat
    parts = [np.load(p) for p in sorted(PARTS.glob("*.npz"))]
    idx = np.concatenate([p["idx"] for p in parts])
    counts = np.bincount(idx, minlength=len(cache_y))
    if (counts != 1).any():
        sys.exit(f"matching failed: {(counts == 0).sum()} cached windows unmatched, {(counts > 1).sum()} matched twice")
    x = np.concatenate([p["x"] for p in parts]); valid = np.concatenate([p["valid"] for p in parts])
    corr = np.concatenate([p["corr"] for p in parts]); y = np.concatenate([p["y"] for p in parts])
    assert np.array_equal(y, cache_y[idx])
    atomic_savez(OUT / "extra_windows.npz", key_stream=stream[idx], key_run=run[idx], key_onset=onset[idx],
                 y=y, offsets=np.array(EXTRA_OFFSETS), x_extra=x, valid=valid, match_corr=corr)
    print(f"done: {len(idx)} cached windows matched (min corr {corr.min():.5f}), extras valid per offset "
          f"{valid.sum(0).tolist()} -> {OUT / 'extra_windows.npz'}", flush=True)


if __name__ == "__main__":
    main()
