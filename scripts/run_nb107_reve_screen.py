"""NB-107: pretrained REVE (brain-bzh/reve-base) under the current protocol, as a member of the NB-103 fusion.

REVE was the strongest neural family on the early NeuralBench proxy (NB-017/018) but has never been
scored under the current protocol. Every lever since NB-087 has been worth about +-0.01 or +-0.02. A
pretrained representation is the one untried source that could plausibly be worth more.

Input (as the organisers' reve_probe.py): windows (41, 480) at 120 Hz -> linear interpolation to 800
samples (200 Hz, REVE's pretraining rate) -> per-window per-channel z-score, clamped at +-15.  Channel
positions come from REVE's position bank, for the 41 PROTEUS channel names in cache order.  The order
is read from the EDF header that NB-089a matched to the cache (corr 1.0); the script checks every name
against the bank. Patches of 200 samples with overlap 20 (pretraining) give 4 patches per channel.

Arms (each resumable, one npz per unit in outputs/NB-107/<arm>/, atomic):
  probe_mean, probe_chan  FROZEN encoder.  Features are computed once for all windows: the mean over
          patches gives (41, 512) per window, stored as float16 in outputs/NB-107/reve_feat.npy.  The
          head is the covbal head recipe: causal per-session re-centring (prior = training mean,
          weight N0 30), standardise, LogisticRegression(C 1e-3), subject-balanced.
          probe_mean averages over channels too (512 dims); probe_chan keeps them (20,992 dims).
  ft      FINE-TUNED, linear-probe-then-fine-tune.  Head (flatten -> LayerNorm -> Linear, braindecode
          default) for 5 epochs at lr 1e-3 with the encoder frozen, then everything for 10 epochs:
          AdamW, lr 3e-5 encoder / 3e-4 head, weight decay 0.05, cosine decay, batch 32, bf16 autocast,
          grad-norm clip 1.0, subject-balanced cross-entropy.  One seed.  Stateless at inference.
Reference: NB-103 (submitted, sealed 0.752) = equalise(0.4 delay + 0.1 ms + 0.5 nets), gamma 1, n0 30.

Pre-declared:
  member fusion for every arm:  equalise(0.35 delay + 0.1 ms + 0.35 nets + 0.2 REVE)
  PRIMARY arm: ft.
  STAGE 1 (screen units S1, S4, known = P04 s2/s3 and P10 s2/s3; run with --only S1 / S4 / known):
      continue to the other six folds only if ft alone has mean >= 0.55 over these six units AND the
      paired mean of the ft member vs NB-103 over them is >= 0.  Otherwise stop: NB-107 FAILS.
  STAGE 2 (all units): gate vs NB-103 on the ft member (paired; pass if either):
      A LOSO >= +0.02, >= 5/8 up, known >= -0.01;  B LOSO >= -0.01, known >= +0.02, >= 3/4 up.
  The probe arms are secondary.  A probe pass needs a confirmation re-fit (C 3e-4) before packaging.
GPU (16 GB card; about 4-6 GB used at batch 32).  CPU RAM about 3 GB.  Times are measured on the
first unit: run --arm probe first (one feature pass, then a minute per unit), then --arm ft --only S1.
"""
import argparse, json, math, os, sys, time, warnings
os.environ.setdefault("HF_HUB_OFFLINE", "1")                      # reve-base is in the local HF cache
# run_nb095 / run_nb101 (imported below) setdefault CUDA_VISIBLE_DEVICES="" to hide the GPU; set it first
if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from build_nb101_feature_cache import load as load_raw  # noqa: E402
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb085_cell_diagnostic import meta, units  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import JOBS, KNOWN, proba  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-107"
DELAY = O / "NB-102/delay"
EDF = ROOT / "tracks/bci_decoding/data/neural_compet/Dreyer2026Proteus/download/nm000290/sub-P01/ses-1/eeg/sub-P01_ses-1_task-AcquisitionGraz_run-1_eeg.edf"
N_REVE, N0, C = 800, 30, 1e-3
LP_EPOCHS, FT_EPOCHS, LR_LP, LR_ENC, LR_HEAD, WD, BATCH = 5, 10, 1e-3, 3e-5, 3e-4, 0.05, 32
ARMS = ("probe_mean", "probe_chan", "ft")
SCREEN = ("S1", "S4", "known")
REF, W = "NB-103", (0.35, 0.1, 0.35, 0.2)                          # delay, ms, nets, REVE
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def channel_names():
    path = OUT / "ch_names.json"
    if path.exists():
        return json.loads(path.read_text())
    import mne
    names = mne.io.read_raw_edf(str(EDF), preload=False, verbose="ERROR").pick("eeg").ch_names
    assert len(names) == 41, names
    from braindecode.models.reve import RevePositionBank
    missing = [n for n in names if n not in RevePositionBank().mapping]
    assert not missing, f"not in REVE's position bank: {missing}"
    OUT.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(names)); os.replace(tmp, path)
    return names


_LOADED_OK = False


def reve(n_out):
    """Pretrained REVE with a fresh n_out head.  braindecode loads with strict=False, so the first call
    checks that every encoder tensor really came from the checkpoint (not left at random init)."""
    global _LOADED_OK
    from braindecode.models import REVE
    model = REVE.from_pretrained("brain-bzh/reve-base", n_outputs=n_out, n_chans=41, n_times=N_REVE, sfreq=200,
                                 chs_info=[{"ch_name": c} for c in channel_names()])
    if not _LOADED_OK:
        from huggingface_hub import hf_hub_download
        from safetensors.torch import load_file
        ck = load_file(hf_hub_download("brain-bzh/reve-base", "model.safetensors"))
        sd = {k: v for k, v in model.state_dict().items() if not k.startswith("final_layer")}
        same = [k for k, v in sd.items() if k in ck and ck[k].shape == v.shape and torch.equal(ck[k].float(), v.float())]
        print(f"REVE checkpoint: {len(same)}/{len(sd)} encoder tensors loaded from the checkpoint"
              f" ({len(ck)} in the file)", flush=True)
        assert len(same) >= 0.95 * len(sd), "pretrained weights did not load (key mismatch): stop"
        _LOADED_OK = True
    return model


def prep(x):
    """(B, 41, 480) float32 numpy -> (B, 41, 800) tensor on dev, the organisers' REVE input recipe."""
    x = nn.functional.interpolate(torch.as_tensor(x, dtype=torch.float32, device=dev), size=N_REVE, mode="linear", align_corners=False)
    x = x - x.mean(-1, keepdim=True)
    return (x / x.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)).clamp(-15.0, 15.0)


def amp():
    return torch.autocast("cuda", dtype=torch.bfloat16) if dev.type == "cuda" else torch.autocast("cpu", enabled=False)


# ---------------------------------------------------------------- frozen probe
def frozen_features(x):
    path = OUT / "reve_feat.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    t0 = time.time(); model = reve(3).to(dev).eval(); out = np.empty((len(x), 41, 512), np.float16)
    with torch.inference_mode(), amp():
        for a in range(0, len(x), 64):
            f = model(prep(x[a:a + 64]), return_features=True)["features"]     # (B, 41, patches, 512)
            out[a:a + 64] = f.float().mean(2).cpu().numpy()
    tmp = path.with_name("reve_feat.tmp.npy")
    with open(tmp, "wb") as fh:
        np.save(fh, out)
    os.replace(tmp, path); print(f"frozen REVE features {out.shape} {time.time() - t0:.0f}s", flush=True)
    del model; torch.cuda.empty_cache(); return out


def recentre(F, stream, prior):
    G = np.empty_like(F)
    for s in np.unique(stream):
        ref = prior.copy()
        for t, i in enumerate(np.flatnonzero(stream == s)):
            ref += (F[i] - ref) / (N0 + t + 1); G[i] = F[i] - ref
    return G


def probe(F, d, train, held):
    F = F.astype(np.float64); F = recentre(F, d["stream"], F[train].mean(0))
    mu, sd = F[train].mean(0), F[train].std(0) + 1e-6; F = (F - mu) / sd
    h = LogisticRegression(C=C, max_iter=1000).fit(F[train], d["y"][train], sample_weight=group_weights(d["subject"][train]))
    return proba(h, F[held])


# ---------------------------------------------------------------- fine-tune
def fine_tune(x, y, w, seed, log):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); model = reve(3).to(dev)
    yt, wt = torch.as_tensor(y, dtype=torch.long), torch.as_tensor(w, dtype=torch.float32)
    head = list(model.final_layer.parameters()); hid = {id(p) for p in head}
    enc = [p for p in model.parameters() if id(p) not in hid]

    def epoch(opt, sched):
        model.train(); perm = rng.permutation(len(x)); tot = 0.0
        for s in range(0, len(x), BATCH):
            b = perm[s:s + BATCH]
            if len(b) < 2: continue
            with amp():
                logit = model(prep(x[b]))
            loss = (nn.functional.cross_entropy(logit.float(), yt[b].to(dev), reduction="none") * wt[b].to(dev)).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if sched is not None: sched.step()
            tot += loss.item() * len(b)
        return tot / len(x)

    for p in enc: p.requires_grad_(False)
    opt = torch.optim.AdamW(head, lr=LR_LP, weight_decay=WD)
    for e in range(LP_EPOCHS):
        log(f"    LP epoch {e + 1}/{LP_EPOCHS} loss {epoch(opt, None):.4f}")
    for p in enc: p.requires_grad_(True)
    opt = torch.optim.AdamW([{"params": enc, "lr": LR_ENC}, {"params": head, "lr": LR_HEAD}], weight_decay=WD)
    steps = FT_EPOCHS * math.ceil(len(x) / BATCH)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 0.5 * (1 + math.cos(math.pi * min(k, steps) / steps)))
    for e in range(FT_EPOCHS):
        log(f"    FT epoch {e + 1}/{FT_EPOCHS} loss {epoch(opt, sched):.4f}")
    return model.eval()


def predict(model, x):
    out = []
    with torch.inference_mode(), amp():
        for a in range(0, len(x), 64):
            out.append(torch.softmax(model(prep(x[a:a + 64])).float(), 1).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


# ---------------------------------------------------------------- units
def run_unit(arm, scope, name, splits, subj, cache, un):
    path = OUT / arm / f"{name}.npz"
    if path.exists():
        print("skip", arm, name, flush=True); return
    t0 = time.time(); keep = np.isin(cache["d"]["split"], splits)
    d = {n: cache["d"][n][keep] for n in ("y", "subject", "stream")}; m = meta(splits)
    for n in ("y", "subject", "stream"):
        assert np.array_equal(d[n], m[n]), f"{name}: {n} order differs from the NB-085 meta"
    held = d["subject"] == subj if subj is not None else np.isin(d["stream"], (4, 5, 12, 13)); train = ~held
    us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
    assert np.array_equal(np.concatenate([u[2] for u in us]), d["y"][held]), f"{name}: order mismatch with units()"
    log = lambda s: print(s, flush=True)
    if arm == "ft":
        x = cache["x"][keep]
        model = fine_tune(np.ascontiguousarray(x[train]), d["y"][train], group_weights(d["subject"][train]),
                          1070 + sum(map(ord, name)) % 97, log)
        p = predict(model, np.ascontiguousarray(x[held])); del model; torch.cuda.empty_cache()
    else:
        F = np.asarray(cache["feat"][np.flatnonzero(keep)])
        F = F.mean(1) if arm == "probe_mean" else F.reshape(len(F), -1)
        p = probe(F, d, train, held)
    path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, p=p, y=d["y"][held], stream=d["stream"][held]); os.replace(tmp, path)
    print(f"done {arm} {name}: {time.time() - t0:.0f}s", flush=True)


def paired(t, a, b):
    dd = t[a] - t[b]; return dd.mean(), int((dd > 1e-12).sum()), len(dd), dd.std(ddof=1) / np.sqrt(len(dd))


def score(un):
    rows = []
    for scope, name, *_ in JOBS:
        zd = np.load(DELAY / f"{name}.npz"); us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]
        yy = np.concatenate([u[2] for u in us]); assert np.array_equal(zd["y"], yy)
        z = {a: np.load(OUT / a / f"{name}.npz") for a in ARMS if (OUT / a / f"{name}.npz").exists()}
        if not z: continue
        assert all(np.array_equal(v["y"], yy) for v in z.values()), f"{name}: order mismatch"
        off = 0
        for u in us:
            _, unit, y, st, ctx, run, br = u; sl = slice(off, off + len(y)); off += len(y)
            ms, nets, d2 = br["ms"], br["nets"], zd["p"][sl]
            fuse = lambda q: equalise(q, st, 1.0, N0, False); sc = lambda q: cell_mean(y, q.argmax(1), st, ctx)
            ref = fuse(0.4 * d2 + 0.1 * ms + 0.5 * nets); rows.append(dict(scope=scope, unit=unit, arm="ref", variant=REF, score=sc(ref)))
            rows.append(dict(scope=scope, unit=unit, arm="ref", variant="delay alone", score=sc(d2)))
            rows.append(dict(scope=scope, unit=unit, arm="ref", variant="nets alone", score=sc(nets)))
            for a, v in z.items():
                q = v["p"][sl]; rr, nr = ref.argmax(1) == y, q.argmax(1) == y
                for k, s in (("member", sc(fuse(W[0] * d2 + W[1] * ms + W[2] * nets + W[3] * q))), ("alone", sc(q)),
                             ("right where NB-103 wrong", np.mean(nr & ~rr)), ("wrong where NB-103 right", np.mean(~nr & rr))):
                    rows.append(dict(scope=scope, unit=unit, arm=a, variant=k, score=s))
    r = pd.DataFrame(rows)
    if r.empty or (r.arm != "ref").sum() == 0:
        print("nothing to score yet"); return
    tmp = OUT / "results_nb107.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb107.csv")
    r["col"] = np.where(r.arm == "ref", r.variant, r.arm + " " + r.variant)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    for arm in ARMS:
        if not (r.arm == arm).any(): continue
        g = r[(r.arm == arm) | (r.arm == "ref")]; units_done = set(r[r.arm == arm].unit)
        g = g[g.unit.isin(units_done)]; t = g.pivot_table(index="unit", columns="col", values="score")
        print(f"\n######## {arm} (units {len(t)})"); print(t.round(4).to_string())
        scr = t.loc[[u for u in t.index if u in ("S1", "S4") + KNOWN]]
        if arm == "ft" and len(scr) == 6:
            alone, (m, up, n, se) = scr["ft alone"].mean(), paired(scr, "ft member", REF)
            ok = alone >= 0.55 and m >= 0
            print(f"STAGE 1 (S1, S4, known): ft alone {alone:.4f} (>= 0.55), member vs NB-103 {m:+.4f} up {up}/{n} (>= 0)"
                  f" -> {'CONTINUE to all folds' if ok else 'STOP: NB-107 FAILS'}")
        gate = {}
        for scope in ("loso", "known"):
            ts = g[g.scope == scope].pivot_table(index="unit", columns="col", values="score")
            if len(ts) < (8 if scope == "loso" else 4): continue
            m, up, n, se = paired(ts, f"{arm} member", REF); gate[scope] = (m, up, n)
            print(f"  {scope}: member vs NB-103 {m:+.4f} (SE {se:.4f}) up {up}/{n}; alone {ts[f'{arm} alone'].mean():.4f}"
                  f" (delay {ts['delay alone'].mean():.4f}, nets {ts['nets alone'].mean():.4f})")
        if len(gate) == 2:
            print(gate_line(f"{'GATE' if arm == 'ft' else 'secondary'} [{arm} member]", gate["loso"], gate["known"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("probe", "ft"), default=None, help="probe = both frozen-probe arms")
    ap.add_argument("--only", default=None, help="one unit: S<h> or known")
    ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(); un = {u[1]: u for u in units()}
    if not a.score_only:
        assert a.arm, "--arm probe or --arm ft"
        assert a.arm == "probe" or dev.type == "cuda", "fine-tuning needs the GPU, but torch sees none: stop"
        torch.set_num_threads(os.cpu_count() or 4)                   # undo the imports' 4-thread cap
        print("channels:", channel_names(), flush=True)
        d, x = load_raw(); del d["cov"]; cache = {"d": d, "x": x}
        print(f"windows {len(x)}, device {dev}", flush=True)
        arms = ("probe_mean", "probe_chan") if a.arm == "probe" else ("ft",)
        if a.arm == "probe":
            cache["feat"] = frozen_features(x)
        for scope, name, splits, subj in JOBS:
            if a.only is None or a.only == name:
                for arm in arms:
                    run_unit(arm, scope, name, splits, subj, cache, un)
    score(un)


if __name__ == "__main__":
    main()
