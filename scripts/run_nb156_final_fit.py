"""NB-156 package final fit: NB-148 + REVE R4 member (NB-154 recipe, confirmed by NB-155).

Trains R4 exactly as in dev (run_nb154 train / RECIPES["R4_lora_cbn"]) on ALL public windows:
  input  causal per-stream Euclidean alignment in acquisition order, n0 30 (as every dev training set), prior = the
         packaged NB-148 align_prior (checked against the mean shrunk window covariance of all public windows)
  seeds  0 and 1 (averaged in the package); inner validation on one non-P04 / P10 subject for early stopping (as dev)
Writes submissions/NB-156-nb148-reve-r4/weights.pt = NB-148 weights (cov, nets, align_prior bit-identical) +
  "reve": [trainable state per seed: LoRA a / b of every block + head incl. BN running stats], "reve_scale".
Also writes outputs/NB-156/reference.npz: the offline (training-code) REVE probabilities with alignment n0 10 and causal
BN n0 10 on streams 4 and 12 (chronological), for verify_nb156_package.py parity.
GPU, about 6-8 min, about 4 GB RAM.  Atomic; skips if weights.pt exists (--force to refit).
"""
import argparse, hashlib, os, sys, time, warnings
os.environ.setdefault("HF_HUB_OFFLINE", "1")
if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from pathlib import Path
import numpy as np, torch

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb154_reve_ft_sweep import HELD_STREAMS, RECIPES, dev, group_weights, load_raw, train, window_cov  # noqa: E402
from run_nb155_reve_r4_confirm import align, predict_cbn  # noqa: E402

PKG, BASE = ROOT / "submissions/NB-156-nb148-reve-r4", ROOT / "submissions/NB-148-delay3-n0-10-adabn-prior"
OUT = ROOT / "tracks/bci_decoding/outputs/NB-156"
CFG, SEEDS, REF_STREAMS = RECIPES["R4_lora_cbn"], (0, 1), (4, 12)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
    out = PKG / "weights.pt"
    if out.exists() and not a.force:
        print("exists:", out, "(use --force to refit)"); return
    assert dev.type == "cuda", "needs the GPU"
    t0 = time.time(); torch.set_num_threads(os.cpu_count() or 4)
    d, x = load_raw(); del d["cov"]; n = len(x)
    base = torch.load(BASE / "weights.pt", map_location="cpu", weights_only=True)
    prior = base["align_prior"].double().numpy()
    own = window_cov(x.astype(np.float64)).mean(0)
    print(f"windows {n}, streams {len(np.unique(d['stream']))}; align_prior vs mean window cov: max rel diff "
          f"{np.abs(prior - own).max() / np.abs(own).max():.2e}", flush=True)
    xa = align(x, d["stream"], prior, 30)
    protected = set(np.unique(d["subject"][np.isin(d["stream"], HELD_STREAMS)]))
    cands = sorted(s for s in np.unique(d["subject"]) if s not in protected)
    ref_idx = np.flatnonzero(np.isin(d["stream"], REF_STREAMS))
    xr = align(x[ref_idx], d["stream"][ref_idx], prior, 10)
    states, refs, log = [], [], (lambda s: print(s, flush=True))
    for sd in SEEDS:
        vsub = cands[(sd + 7) % len(cands)]; val = d["subject"] == vsub; tr = ~val
        log(f"seed {sd}: train {tr.sum()}, val subject {vsub} ({val.sum()})")
        model, be, curve = train(CFG, xa[tr], d["y"][tr], group_weights(d["subject"][tr]), d["stream"][tr],
                                 xa[val], d["y"][val], 1560 + 31 * sd, log)
        log(f"seed {sd}: best epoch {be}, val {max(curve):.4f}")
        st = model.trainable_state()
        assert all(k.endswith((".a", ".b")) or k.startswith(("chan.", "bn.", "lin.")) for k in st), "unexpected trainable keys"
        assert sum(k.endswith(".a") for k in st) == 44, "expected LoRA on 22 x (to_qkv, to_out)"
        states.append(st); refs.append(predict_cbn(model, xr, d["stream"][ref_idx], 10))
        del model; torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True); tmp = OUT / "reference.tmp.npz"
    np.savez(tmp, p=np.mean(refs, 0), idx=ref_idx, stream=d["stream"][ref_idx], y=d["y"][ref_idx])
    os.replace(tmp, OUT / "reference.npz")
    blob = dict(base); blob["reve"] = states; blob["reve_scale"] = float(CFG["alpha"] / CFG["rank"])
    tmp = out.with_name("weights.tmp.pt"); torch.save(blob, tmp)
    back = torch.load(tmp, map_location="cpu", weights_only=True)
    same = torch.equal(back["align_prior"], base["align_prior"]) and all(
        torch.equal(back["nets"][k][p], base["nets"][k][p]) for k in base["nets"] for p in base["nets"][k]) and all(
        torch.equal(back["cov"][k], base["cov"][k]) for k in base["cov"])
    print(f"check: cov, nets and align_prior identical to NB-148: {same}", flush=True); assert same
    os.replace(tmp, out)
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB) sha256 {sha(out)}  total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
