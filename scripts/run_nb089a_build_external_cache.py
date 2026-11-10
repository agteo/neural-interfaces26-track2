"""NB-089a: build the BNCI 2015-004 (Scherer et al. 2015) external cache in the PROTEUS format.

No training.  Three steps, each resumable:

1. Fidelity check (PROTEUS).  Re-run the competition preprocessing chain in MNE on one public
   PROTEUS recording and confirm it reproduces the cached windows in `outputs/NB-056/raw_all.npz`
   (max correlation >= 0.98 over cache windows, small sample shifts allowed).  This also fixes the
   PROTEUS channel order (EDF order) used for the external data.  Abort if it fails.
2. External cache.  For each BNCI subject and session: same chain (notch 50/60 Hz multiples, band-pass
   0.1-75 Hz at the recorded rate, resample 120 Hz, microvolts); spherical-spline interpolation of the
   22 missing PROTEUS channels from the 30 measured ones (19 overlap); one 4-s window per trial starting
   1 s after the cue (cue at 3 s after the MOABB trial event, so +4.0 s).  Labels by the authors' numeric
   codes (1 WORD, 2 SUB, 3 NAV, 4 HAND, 5 FEET; MOABB's names are wrong): 1 -> 2 (word), 2 -> 1 (sub),
   4 -> 0 (mi); 3 and 5 dropped.  OAS filter-bank covariances are cached too (same estimator as NB-034).
3. Feasibility (pre-declared).  Within-dataset leave-one-subject-out with the existing balanced causal
   covariance pipeline (`covariance_prob`, NB-053).  Mean cell balanced accuracy >= 0.40 is required to
   run Phase B.

Outputs in tracks/bci_decoding/outputs/NB-089/: proteus_channels.json, fidelity.json,
parts/bnci_s<n>.npz, external_bnci2015004.npz, feasibility_nb089a.csv.
"""
import argparse, importlib.util, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "tracks/bci_decoding/outputs/NB-089"
PARTS = OUT / "parts"
PROTEUS_DIR = ROOT / "tracks/bci_decoding/data/neural_compet/Dreyer2026Proteus/download/nm000290"
FIDELITY_RUN = PROTEUS_DIR / "sub-P01/ses-1/eeg/sub-P01_ses-1_task-AcquisitionGraz_run-1"
RAW_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-056/raw_all.npz"
SFREQ, N_TIMES = 120.0, 480
CUE_OFFSET = 3.0 + 1.0            # MOABB event = trial start; cue at +3 s; window starts 1 s after the cue
LABEL_MAP = {1: 2, 2: 1, 4: 0}    # BNCI code -> PROTEUS index (0 mi, 1 sub, 2 word)
STREAM_BASE = 100                 # external stream / subject ids start here (no clash with PROTEUS)
FIDELITY_MIN = 0.98
FEASIBILITY_MIN = 0.40


def atomic_savez(path, **arrays):
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, **arrays); os.replace(tmp, path)


def atomic_text(path, text):
    tmp = path.with_suffix(path.suffix + ".tmp"); tmp.write_text(text, encoding="utf-8"); os.replace(tmp, path)


def chain(raw):
    """The competition chain (NeuralSet neuro extractor): notch, band-pass, resample. Raw in volts."""
    raw.load_data()
    sf = raw.info["sfreq"]
    notch = [f for base in (50.0, 60.0) for f in np.arange(base, min(sf / 2, 301), base)]
    raw.notch_filter(notch, picks="all", phase="zero", filter_length="auto", verbose="ERROR")
    raw.filter(0.1, 75.0 if 75.0 < sf / 2 else None, picks="all", verbose="ERROR")
    raw.resample(SFREQ, verbose="ERROR")
    return raw


def window(data, t_start):
    s = int(round(t_start * SFREQ))
    return data[:, s:s + N_TIMES] if s >= 0 and s + N_TIMES <= data.shape[1] else None


def fidelity():
    """Reproduce cached PROTEUS windows from one EDF with `chain`; return the PROTEUS channel order."""
    path = OUT / "fidelity.json"
    if path.exists() and (OUT / "proteus_channels.json").exists():
        res = json.loads(path.read_text(encoding="utf-8"))
        print(f"skip fidelity (passed={res['passed']}, min max-corr {res['min_max_corr']:.4f})", flush=True)
        if not res["passed"]:
            sys.exit("fidelity check previously FAILED; delete fidelity.json after fixing to re-run")
        return json.loads((OUT / "proteus_channels.json").read_text(encoding="utf-8"))
    import mne
    raw = mne.io.read_raw_edf(str(FIDELITY_RUN) + "_eeg.edf", preload=True, verbose="ERROR")
    raw.pick("eeg")
    channels = list(raw.ch_names)
    if len(channels) != 41:
        sys.exit(f"expected 41 EEG channels in {FIDELITY_RUN.name}, got {len(channels)}: {channels}")
    data = chain(raw).get_data() * 1e6
    ev = pd.read_csv(str(FIDELITY_RUN) + "_events.tsv", sep="\t")
    cues = ev[ev["trial_type"].isin(["mi", "sub", "word"])]["onset"].to_numpy()[:5]
    z = np.load(RAW_CACHE)
    cache = np.concatenate([z[f"{s}_x"] for s in ("train", "val", "test")]).astype(np.float32)
    flat = cache.reshape(len(cache), -1); flat = flat - flat.mean(1, keepdims=True)
    flat /= np.linalg.norm(flat, axis=1, keepdims=True) + 1e-12
    best = []
    for onset in cues:
        top = -1.0
        for shift in (-2, -1, 0, 1, 2):
            w = window(data, onset + 1.0 + shift / SFREQ)
            if w is None:
                continue
            v = w.astype(np.float32).ravel(); v = v - v.mean(); v /= np.linalg.norm(v) + 1e-12
            top = max(top, float((flat @ v).max()))
        best.append(top)
        print(f"  fidelity cue at {onset:.2f} s: max corr with cache {top:.4f}", flush=True)
    del cache, flat
    res = dict(recording=FIDELITY_RUN.name, cues=[float(c) for c in cues], max_corr=best,
               min_max_corr=float(min(best)), threshold=FIDELITY_MIN, passed=bool(min(best) >= FIDELITY_MIN))
    atomic_text(path, json.dumps(res, indent=2))
    if not res["passed"]:
        sys.exit(f"fidelity FAILED (min max-corr {min(best):.4f} < {FIDELITY_MIN}): the MNE chain or the EDF "
                 "channel order does not reproduce the cache; external data would not match. Stopping.")
    atomic_text(OUT / "proteus_channels.json", json.dumps(channels))
    print(f"fidelity passed (min max-corr {min(best):.4f})", flush=True)
    return channels


def build_subject(subject, channels, cov_model):
    path = PARTS / f"bnci_s{subject}.npz"
    if path.exists():
        print("skip subject", subject, flush=True); return
    import mne
    from moabb.datasets import BNCI2015_004
    sessions = BNCI2015_004().get_data(subjects=[subject])[subject]
    xs, ys, streams, onsets, codes = [], [], [], [], []
    measured = None
    for sess_key in sorted(sessions, key=int):
        for run_key, raw in sorted(sessions[sess_key].items()):
            events = mne.find_events(raw, stim_channel="STI", shortest_event=1, verbose="ERROR")
            sf = raw.info["sfreq"]
            eeg = raw.copy().pick("eeg")
            chain(eeg)
            measured = [c for c in channels if c in eeg.ch_names]
            missing = [c for c in channels if c not in eeg.ch_names]
            if missing:
                add = mne.io.RawArray(np.zeros((len(missing), eeg.n_times)),
                                      mne.create_info(missing, SFREQ, "eeg"), verbose="ERROR")
                eeg.add_channels([add], force_update_info=True)
                eeg.set_montage("standard_1005", match_case=False, verbose="ERROR")
                eeg.info["bads"] = missing
                eeg.interpolate_bads(reset_bads=True, mode="accurate", verbose="ERROR")
            data = eeg.get_data(picks=channels) * 1e6
            stream = STREAM_BASE + 2 * (subject - 1) + int(sess_key)
            for sample, _, code in events:
                if int(code) not in LABEL_MAP:
                    continue
                t0 = (sample - raw.first_samp) / sf
                w = window(data, t0 + CUE_OFFSET)
                if w is None:
                    continue
                xs.append(w.astype(np.float32)); ys.append(LABEL_MAP[int(code)]); streams.append(stream)
                onsets.append(t0 + CUE_OFFSET); codes.append(int(code))
    x = np.stack(xs)
    with torch.inference_mode():
        X = torch.from_numpy(x).to(cov_model.band_masks.device)
        X = X - X.mean(-1, keepdim=True); spec = torch.fft.rfft(X, dim=-1)
        cov = torch.stack([cov_model._oas_covariance(torch.fft.irfft(spec * m[None, None, :], n=N_TIMES, dim=-1))
                           for m in cov_model.band_masks], 1).cpu().numpy().astype(np.float32)
    n = len(ys)
    atomic_savez(path, x=x, cov=cov, y=np.array(ys), stream=np.array(streams), onset=np.array(onsets),
                 code=np.array(codes), subject=np.full(n, STREAM_BASE + subject), context=np.zeros(n, np.int64),
                 run=np.ones(n, np.int64), record=np.array(streams), measured=np.array(measured))
    print(f"subject {subject}: {n} windows, classes {np.bincount(ys, minlength=3).tolist()}, "
          f"sessions {sorted(set(streams))}, measured {len(measured)}/41", flush=True)


def combine(subjects):
    out = OUT / "external_bnci2015004.npz"
    parts = [np.load(PARTS / f"bnci_s{s}.npz") for s in subjects]
    keys = [k for k in parts[0].files if k != "measured"]
    atomic_savez(out, **{k: np.concatenate([p[k] for p in parts]) for k in keys}, measured=parts[0]["measured"])
    z = np.load(out)
    print(f"combined: {len(z['y'])} windows, classes {np.bincount(z['y'], minlength=3).tolist()}, "
          f"{len(np.unique(z['stream']))} streams, x {z['x'].shape}, measured {len(z['measured'])}/41 "
          f"-> {out}", flush=True)
    return out


def feasibility(path):
    from run_nb053_temporal_covariance_pilot import covariance_prob
    from run_nb040_robust_session_reference_cv import cell_mean
    z = np.load(path)
    d = dict(cov=z["cov"], y=z["y"], stream=z["stream"], subject=z["subject"], context=z["context"])
    rows = []
    for h in np.unique(d["subject"]):
        train, held = d["subject"] != h, d["subject"] == h
        pred = covariance_prob(d, train, held).argmax(1)
        rows.append(dict(subject=int(h), n=int(held.sum()),
                         cell_mean=cell_mean(d["y"][held], pred, d["stream"][held], d["context"][held])))
        print(f"  feasibility held-out {h}: cell-mean {rows[-1]['cell_mean']:.4f}", flush=True)
    r = pd.DataFrame(rows); tmp = OUT / "feasibility_nb089a.csv.tmp"; r.to_csv(tmp, index=False)
    os.replace(tmp, OUT / "feasibility_nb089a.csv")
    m = r.cell_mean.mean()
    print(f"\nFEASIBILITY: within-BNCI LOSO cell-mean {m:.4f} (chance 0.333; required >= {FEASIBILITY_MIN}) -> "
          f"{'PASS: run Phase B' if m >= FEASIBILITY_MIN else 'FAIL: do not run Phase B'}", flush=True)


def load_cov_model():
    spec = importlib.util.spec_from_file_location("fb_oas", ROOT / "tracks/bci_decoding/solvers/filterbank_oas_logcov.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return mod.FilterBankOASLogCov(n_chans=41, n_times=N_TIMES, n_classes=3, sfreq=SFREQ, device=device).to(device).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1-9", help="e.g. 1-9 or 1,2,3")
    ap.add_argument("--skip-feasibility", action="store_true")
    a = ap.parse_args()
    subjects = (list(range(int(a.subjects.split("-")[0]), int(a.subjects.split("-")[1]) + 1))
                if "-" in a.subjects else [int(s) for s in a.subjects.split(",")])
    OUT.mkdir(parents=True, exist_ok=True); PARTS.mkdir(exist_ok=True)
    channels = fidelity()
    cov_model = load_cov_model()
    for s in subjects:
        build_subject(s, channels, cov_model)
    if len(subjects) == 9:
        path = combine(subjects)
        if not a.skip_feasibility:
            feasibility(path)
    else:
        print("partial subject list: combine and feasibility run only when all 9 subjects are built", flush=True)


if __name__ == "__main__":
    main()
