"""NB-078: causal within-session pseudo-label adaptation of the covariance LR head (LOSO)."""
import argparse, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import DEV, cell_mean, featurize, log_cov_all  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE  # noqa: E402

OUT_DIR = ROOT / "tracks/bci_decoding/outputs/NB-078"
P = {n: ROOT / f"tracks/bci_decoding/outputs/NB-{n}" for n in ("065", "067", "070", "072")}
W_COV = 0.4
PRIMARY = (0.6, 3.0)
GRID = [(0.5, 1.0), (0.5, 3.0), (0.5, 10.0), (0.6, 3.0), (0.7, 1.0), (0.7, 3.0), (0.7, 10.0)]
REFIT_EVERY = 10
m = lambda zz, k: np.mean([zz[f"{k}{i}"] for i in range(3)], 0)


def cov_features(d, train, held):
    logc = torch.as_tensor(log_cov_all(d["cov"]), dtype=torch.float64, device=DEV)
    cov = torch.as_tensor(d["cov"], dtype=torch.float64, device=DEV)
    ref = logc[train].mean(0)
    xt = featurize(logc, cov, d["stream"], ref, np.unique(d["stream"][train]), None)[0][train]
    xh = featurize(logc, cov, d["stream"], ref, np.unique(d["stream"][held]), None)[0][held]
    mean, std = xt.mean(0), xt.std(0) + 1e-6
    return (xt - mean) / std, (xh - mean) / std


def proba(head, z):
    out = np.zeros((len(z), 3)); out[:, head.classes_.astype(int)] = head.predict_proba(z); return out


def adapt(z_tr, y_tr, w_tr, z_h, stream_h, nets, thr, wpl):
    base = LogisticRegression(C=1e-3, max_iter=500).fit(z_tr, y_tr, sample_weight=w_tr)
    fused_pred = np.empty(len(z_h), dtype=int); added = 0; correct_pl = 0
    for s in np.unique(stream_h):
        idx = np.where(stream_h == s)[0]
        head = LogisticRegression(C=1e-3, max_iter=100, warm_start=True)
        head.classes_ = base.classes_; head.coef_ = base.coef_.copy(); head.intercept_ = base.intercept_.copy()
        buf_z, buf_y = [], []
        for k, i in enumerate(idx):
            fused = W_COV * proba(head, z_h[i:i + 1])[0] + nets[i]
            fused_pred[i] = fused.argmax()
            if fused.max() >= thr:
                buf_z.append(z_h[i]); buf_y.append(fused.argmax()); added += 1
            if (k + 1) % REFIT_EVERY == 0 and buf_z:
                z = np.vstack([z_tr, np.array(buf_z)]); y = np.concatenate([y_tr, buf_y])
                w = np.concatenate([w_tr, np.full(len(buf_y), wpl)])
                head.fit(z, y, sample_weight=w)
    return fused_pred, added


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="all"); ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--settings", default="all", help="'primary' or 'all'")
    a = ap.parse_args()
    d, raw = load_joined(COV_CACHE, RAW_CACHE)
    avail = np.unique(d["subject"])
    subjects = avail if a.subjects == "all" else np.array([int(x) for x in a.subjects.split(",")])
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    settings = [PRIMARY] if a.settings == "primary" else GRID
    for h in subjects:
        path = out / f"subject_{h}.csv"
        if path.exists():
            print("skip", h, flush=True); continue
        t0 = time.time()
        train, held = d["subject"] != h, d["subject"] == h
        w65, w67, w70, w72 = (np.load(P[n] / f"probs_subject_{h}.npz") for n in ("065", "067", "070", "072"))
        ms, msa = m(w65, "ms"), m(w72, "msa")
        g6 = [m(w65, "sh"), m(w70, "sha"), m(w67, "shB"), m(w72, "shBa"), m(w67, "fb"), m(w72, "fba")]
        nets = 0.1 * (ms + msa) / 2 + 0.5 * np.mean(g6, 0)
        z_tr, z_h = cov_features(d, train, held)
        y_tr, w_tr = d["y"][train], group_weights(d["subject"][train])
        y_h, st_h, cx_h = d["y"][held], d["stream"][held], d["context"][held]
        rows = []
        base = LogisticRegression(C=1e-3, max_iter=500).fit(z_tr, y_tr, sample_weight=w_tr)
        static = (W_COV * proba(base, z_h) + nets).argmax(1)
        rows.append(dict(setting="static_H", thr=np.nan, wpl=np.nan, heldout=int(h), cell_mean=cell_mean(y_h, static, st_h, cx_h), added=0))
        for thr, wpl in settings:
            pred, added = adapt(z_tr, y_tr, w_tr, z_h, st_h, nets, thr, wpl)
            rows.append(dict(setting=f"thr{thr}_w{wpl}", thr=thr, wpl=wpl, heldout=int(h), cell_mean=cell_mean(y_h, pred, st_h, cx_h), added=added))
            print(h, rows[-1], f"{time.time()-t0:.0f}s", flush=True)
        tmp = path.with_suffix(".tmp"); pd.DataFrame(rows).to_csv(tmp, index=False); os.replace(tmp, path)
        print("done", h, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
