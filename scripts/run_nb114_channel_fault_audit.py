"""NB-114: single-channel fault audit and stress test of the NB-110 package (Fable review 2026-11-17, rank 3).

(a) Audit: per stream and channel, the median log-variance of the raw windows.  A channel is flagged
    when its value is more than 3 robust SD (1.4826 * MAD across streams) from the median over streams.
    All public streams (data quality only; nothing is selected).
(b) Stress: the NB-110 package (submissions/NB-104-delay3-adabn-prior) run one window at a time on four
    public streams (4, 5, 12, 13: in the final fit, so the clean score is optimistic) under faults:
      clean; channel zeroed (Cz, C3); channel with 10x Gaussian noise (Cz, C3); 5% of windows replaced by
      bursts (20x amplitude, all channels).
    Reports accuracy and cell-mean per fault, and the drop from clean.
Stop rule (pre-declared): if (a) flags no channel in more than one stream and no fault in (b) costs more
than 0.05, NB-114 is closed with no guard.  Otherwise a causal guard is designed next (dev-neutral:
it must flag nothing on the 2,655 public windows).
CPU or GPU, about 3 GB RAM, about 15-30 min.  Writes outputs/NB-114/*.csv atomically.
"""
import copy, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb079_known_participant_specialists import COV_CACHE, RAW_CACHE, load_all  # noqa: E402

PKG = ROOT / "submissions/NB-104-delay3-adabn-prior"
O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-114"
CH = json.loads((O / "NB-107/ch_names.json").read_text())
STREAMS = (4, 5, 12, 13)


def load_pkg():
    spec = importlib.util.spec_from_file_location("nb110_submission", PKG / "submission.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return mod.Solver().load_model(dict(device=dev, submission_dir=PKG, n_chans=41, n_times=480, n_classes=3, sfreq=120)), dev


def audit(d, raw):
    lv = np.log(raw.var(-1) + 1e-12)                                   # (n, 41)
    st = np.unique(d["stream"]); M = np.stack([np.median(lv[d["stream"] == s], 0) for s in st])
    med = np.median(M, 0); mad = 1.4826 * np.median(np.abs(M - med), 0) + 1e-6; Z = (M - med) / mad
    rows = [dict(stream=int(s), subject=int(d["subject"][d["stream"] == s][0]), channel=CH[c], z=float(Z[i, c]))
            for i, s in enumerate(st) for c in range(41) if abs(Z[i, c]) > 3]
    return pd.DataFrame(rows, columns=["stream", "subject", "channel", "z"]), Z


def fault(x, kind, ch, rng):
    x = x.copy()
    if kind == "zero":
        x[:, ch] = 0.0
    elif kind == "noise10":
        x[:, ch] += 10 * x[:, ch].std() * rng.standard_normal(x[:, ch].shape).astype(np.float32)
    elif kind == "burst5":
        k = rng.choice(len(x), max(1, len(x) // 20), replace=False); x[k] *= 20.0
    return x


def main():
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    d, raw = load_all(COV_CACHE, RAW_CACHE); del d["cov"]
    flags, Z = audit(d, raw)
    tmp = OUT / "audit.csv.tmp"; flags.to_csv(tmp, index=False); os.replace(tmp, OUT / "audit.csv")
    multi = flags.groupby("channel").stream.nunique() if len(flags) else pd.Series(dtype=int)
    print(f"(a) audit: {len(flags)} flagged (stream, channel) pairs out of {Z.size}; max |z| {np.abs(Z).max():.1f}")
    if len(flags):
        print(flags.sort_values("z", key=np.abs, ascending=False).head(15).round(2).to_string(index=False))
    model, dev = load_pkg(); print(f"package loaded on {dev}; {time.time() - t0:.0f}s", flush=True)
    cz, c3 = CH.index("Cz"), CH.index("C3")
    faults = [("clean", None, None), ("zero", cz, "Cz"), ("zero", c3, "C3"), ("noise10", cz, "Cz"),
              ("noise10", c3, "C3"), ("burst5", None, "all")]
    rows = []
    for s in STREAMS:
        idx = np.flatnonzero(d["stream"] == s); y, ctx = d["y"][idx], d["context"][idx]
        for kind, ch, name in faults:
            x = raw[idx] if kind == "clean" else fault(raw[idx], kind, ch, np.random.default_rng(int(s)))
            m = copy.deepcopy(model); m.reset_state()
            pr = np.array([int(m.predict(v[None])[0]) for v in x])
            rows.append(dict(stream=int(s), fault=f"{kind} {name or ''}".strip(), acc=float((pr == y).mean()),
                             cell=cell_mean(y, pr, d["stream"][idx], ctx), counts=np.bincount(pr, minlength=3).tolist()))
            print(f"  stream {s} {rows[-1]['fault']:12s} acc {rows[-1]['acc']:.3f} cell {rows[-1]['cell']:.3f} "
                  f"counts {rows[-1]['counts']}  {time.time() - t0:.0f}s", flush=True)
    r = pd.DataFrame(rows); tmp = OUT / "stress.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "stress.csv")
    t = r.pivot(index="stream", columns="fault", values="cell"); drop = (t["clean"].values[:, None] - t).mean(0)
    print("\n(b) stress, cell-mean by stream:"); print(t.round(3).to_string())
    print("mean drop from clean: " + ", ".join(f"{k} {v:+.3f}" for k, v in drop.items() if k != "clean"))
    bad_audit = bool((multi > 1).any()) if len(multi) else False
    bad_fault = bool((drop.drop("clean") > 0.05).any())
    print(f"\nSTOP RULE: audit channel flagged in > 1 stream: {bad_audit}; any fault drop > 0.05: {bad_fault} -> "
          f"{'design a causal guard (dev-neutral)' if bad_audit or bad_fault else 'CLOSED, no guard'}")


if __name__ == "__main__":
    main()
