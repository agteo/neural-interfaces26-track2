"""NB-134: does label shift bias our causal re-centering?  ORACLE ceiling for OSPDIM (arXiv 2608.05315).

Basis: OSPDIM argues Riemannian re-centering assumes balanced class priors; in a stream the classes seen so far are
unbalanced, so the running reference is skewed toward the over-represented class.  Before building any label-free
correction, measure the ceiling with TRUE labels:
  ref  causal running reference (NB-036/040 session_features: (N0 m_train + sum_t logC_t) / (N0 + t), plain mean)
  bal  causal class-balanced reference: (N0 m_train + t * mean over classes seen so far of their mean logC) / (N0 + t)
       (true labels of windows <= t; oracle, not deployable)
Light model (NB-036 OAS cache, as NB-133): tangent at the reference, LR C 1e-3 subject-balanced, trained with the
same reference rule on the training sessions.  Score-only on top of that.
Pre-declared: OSPDIM-style label-free correction is worth building only if bal - ref >= +0.01 LOSO (>= 5/8 up)
on the light model.  Otherwise the label-shift line is closed.
CPU (4 threads), < 1 GB RAM, 9 x 2 small fits, about 5 min.  Resumable (npz per unit), atomic.
"""
import os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
from pathlib import Path
import numpy as np, pandas as pd, torch

torch.set_num_threads(4)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import N0, _eig_fn, cell_mean, matrix_log, upper  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, proba  # noqa: E402
from run_nb133_interface_stage0 import load, std_fit  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-134"


def session(logc, cov, y, m, balanced):
    ref = m.clone(); S = {}; feats = []
    for t in range(len(logc)):
        if balanced:
            S.setdefault(int(y[t]), []).append(logc[t]); T = t + 1
            cm = torch.stack([torch.stack(v).mean(0) for v in S.values()]).mean(0)
            ref = (N0 * m + T * cm) / (N0 + T)
        else:
            ref = ref + (logc[t] - ref) / (N0 + t + 1)
        white = _eig_fn(ref, lambda v: torch.exp(-v / 2.0))
        feats.append(upper(matrix_log(white @ cov[t] @ white)).flatten())
    return torch.stack(feats).numpy()


def feats(logc, cov, d, train, balanced):
    m = logc[train].mean(0); X = np.empty((len(logc), logc.shape[1] * 41 * 42 // 2))
    for s in dict.fromkeys(d["stream"].tolist()):
        i = np.flatnonzero(d["stream"] == s); X[i] = session(logc[i], cov[i], d["y"][i], m, balanced)
    return X


def main():
    OUT.mkdir(parents=True, exist_ok=True); cache = {}; rows = []
    for scope, name, splits, subj in JOBS:
        f = OUT / f"{name}.npz"
        if not f.exists():
            t0 = time.time()
            if splits not in cache:
                cache.clear(); cache[splits] = load(splits)
            d, cov, logc = cache[splits]
            held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13)); train = ~held
            w = group_weights(d["subject"][train]); P = {}
            for v, b in (("ref", False), ("bal", True)):
                h, Xs = std_fit(feats(logc, cov, d, train, b), d["y"], train, w); P[v] = proba(h, Xs[held])
            tmp = OUT / f"{name}.tmp.npz"
            np.savez(tmp, y=d["y"][held], st=d["stream"][held], ctx=d["context"][held], **P); os.replace(tmp, f)
            print(f"done {name}: {time.time() - t0:.0f}s", flush=True)
        z = np.load(f)
        for s in (np.unique(z["st"]) if scope == "known" else [None]):
            m = z["st"] == s if s is not None else np.ones(len(z["y"]), bool); unit = name if s is None else f"stream {s}"
            for v in ("ref", "bal"):
                rows.append(dict(scope=scope, unit=unit, variant=v, score=cell_mean(z["y"][m], z[v][m].argmax(1), z["st"][m], z["ctx"][m])))
    r = pd.DataFrame(rows); r.to_csv(OUT / "results.csv.tmp", index=False); os.replace(OUT / "results.csv.tmp", OUT / "results.csv")
    res = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.round(4).to_string())
        dd = t["bal"] - t["ref"]; up = int((dd > 1e-12).sum()); res[scope] = (dd.mean(), up)
        print(f"  bal vs ref {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)}")
    ok = res["loso"][0] >= 0.01 and res["loso"][1] >= 5
    print(f"\nORACLE: {'label shift costs enough -> build label-free OSPDIM-style correction' if ok else 'label-shift line CLOSED'}")


if __name__ == "__main__":
    main()
