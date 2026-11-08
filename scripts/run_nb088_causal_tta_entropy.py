"""NB-088: causal test-time entropy minimisation (TENT-style) on the BatchNorm affine parameters of
the six BatchNorm net families of hybrid H, on top of causal AdaBN (n0 = 30) and the NB-086 prior
equalisation.  No retraining: re-uses the NB-083 LOSO checkpoints and the NB-079 global checkpoints.

Per stream (state reset at every stream): for each window in acquisition order, one forward pass
with the causal AdaBN statistics (current + earlier windows, detached), the prediction is recorded,
then one Adam step on the BatchNorm weight / bias only, minimising
    loss = H(p_t)                       ("ent")
    loss = H(p_t) - H(p_bar_t)          ("entdiv": p_bar_t = EMA of predicted probabilities, gradient
                                         through p_t's contribution; discourages class collapse)
Later windows never affect earlier predictions.  Label-free, no metadata.

Resumable: one npz per unit (LOSO fold / known configuration), written atomically.  Scoring is
done at the end (or with --score-only) against the NB-087 configuration (H_adabn30 + equalisation).
"""
import argparse, copy, os, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import DEV, cell_mean  # noqa: E402
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, ShallowNet  # noqa: E402
from run_nb067_bandpower_diversity_cv import FBNet, WideShallow, znorm  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402
from run_nb079_known_participant_specialists import HELD_STREAMS, RAW_CACHE as RAW_ALL, load_all  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"
OUT = O / "NB-088"
NB083_PARTS, NB079_PARTS = O / "NB-083/parts", O / "NB-079/parts"
FAMILIES = {"sh": ShallowNet, "shB": WideShallow, "fb": FBNet}
FAMS = ("sh", "sha", "shB", "shBa", "fb", "fba")
N0 = 30.0
LRS = (3e-4, 1e-3, 3e-3)
LOSSES = ("ent", "entdiv")
PRIMARY = ("entdiv", 1e-3)
EMA = 0.9
SESSION = {4: "P04 s2", 5: "P04 s3", 12: "P10 s2", 13: "P10 s3"}
dev = torch.device(DEV)
m3 = lambda z, k, suf="": np.mean([z[f"{k}{i}{suf}"] for i in range(3)], 0)


class BNState:
    """Causal AdaBN running sums for one BatchNorm layer (one session)."""

    def __init__(self, bn):
        self.bn = bn; c = bn.num_features
        self.mu = torch.zeros(1, c, 1, 1, device=dev); self.ex2 = torch.zeros(1, c, 1, 1, device=dev); self.n = 0

    def __call__(self, f):
        bn = self.bn
        mu0 = bn.running_mean.view(1, -1, 1, 1); var0 = bn.running_var.view(1, -1, 1, 1)
        with torch.no_grad():
            mu_w = f.mean((2, 3), keepdim=True); ex2_w = (f ** 2).mean((2, 3), keepdim=True)
            self.mu += mu_w; self.ex2 += ex2_w; self.n += 1
            mean = (N0 * mu0 + self.mu) / (N0 + self.n)
            var = ((N0 * (var0 + mu0 ** 2) + self.ex2) / (N0 + self.n) - mean ** 2).clamp_min(1e-8)
        return (f - mean) / torch.sqrt(var + bn.eps) * bn.weight.view(1, -1, 1, 1) + bn.bias.view(1, -1, 1, 1)


def forward_causal(model, x, states):
    """Logits of one window with causal AdaBN; gradients flow to the BN affine parameters only."""
    if isinstance(model, FBNet):
        h = states["bn2"](model.spatial(states["bn1"](model.temporal(x)))).squeeze(2)
        t = h.shape[-1] // model.chunks * model.chunks
        v = h[..., :t].reshape(h.shape[0], h.shape[1], model.chunks, -1).pow(2).mean(-1)
        return model.head(torch.log(v.clamp_min(1e-6)).flatten(1))
    h = states["bn"](model.spatial(model.temporal(x)))
    return model.head(torch.log(model.pool(h ** 2).clamp_min(1e-6)).flatten(1))


def tta_predict(model, x, stream, lr, loss_kind):
    """Causal TTA over the windows of each stream; returns the pre-update probabilities per window."""
    out = np.zeros((len(x), 3)); init = copy.deepcopy(model.state_dict())
    bn_names = [n for n, m in model.named_modules() if isinstance(m, nn.BatchNorm2d)]
    for p in model.parameters():
        p.requires_grad_(False)
    for s in np.unique(stream):
        model.load_state_dict(init); model.eval()
        params = [getattr(model, n).weight for n in bn_names] + [getattr(model, n).bias for n in bn_names]
        for p in params:
            p.requires_grad_(True)
        opt = torch.optim.Adam(params, lr=lr)
        states = {n: BNState(getattr(model, n)) for n in bn_names}
        pbar = torch.full((3,), 1 / 3, device=dev)
        for i in np.where(stream == s)[0]:
            xs = znorm(torch.from_numpy(x[i:i + 1]).to(dev))[:, None]
            logits = forward_causal(model, xs, states); p = torch.softmax(logits, 1)[0]
            out[i] = p.detach().cpu().numpy()
            loss = -(p * torch.log(p.clamp_min(1e-9))).sum()
            if loss_kind == "entdiv":
                pb = EMA * pbar + (1 - EMA) * p                   # gradient through the current window only
                loss = loss + (pb * torch.log(pb.clamp_min(1e-9))).sum()
                pbar = pb.detach()
            opt.zero_grad(); loss.backward(); opt.step()
        for p in params:
            p.requires_grad_(False)
    model.load_state_dict(init)
    return out


def run_unit(name, raw, held, stream_held, parts, prefix):
    path = OUT / f"probs_{name}.npz"
    if path.exists():
        print("skip", name, flush=True); return
    res = {}
    for fam, cls in FAMILIES.items():
        for suffix, xx in (("", raw), ("a", ALIGNED[name])):
            for i in range(3):
                key = f"{fam}{suffix}{i}"
                state = torch.load(parts / f"{prefix}_{key}.pt", map_location="cpu", weights_only=True)
                model = cls(xx.shape[1]).to(dev); model(torch.from_numpy(xx[:2]).to(dev)); model.load_state_dict(state); model.eval()
                for lk in LOSSES:
                    for lr in LRS:
                        res[f"{key}_{lk}_lr{lr:g}"] = tta_predict(model, xx[held], stream_held, lr, lk)
                print(name, key, flush=True)
    tmp = path.with_suffix(".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path); print("done", name, flush=True)


ALIGNED = {}


def score():
    rows = []; ref_name = "NB-087 (H_adabn30 + eq)"
    variants = [f"{lk}_lr{lr:g}" for lk in LOSSES for lr in LRS]

    def add(scope, unit, y, st, ctx, cb, ms, msa, nets_ref, nets_tta):
        sc = lambda p: cell_mean(y, equalise(p, st, 1.0, 30, False).argmax(1), st, ctx)
        H = lambda nets: 0.4 * cb + 0.1 * (ms + msa) / 2 + 0.5 * np.mean([nets[f] for f in FAMS], 0)
        rows.append(dict(scope=scope, unit=unit, variant=ref_name, score=sc(H(nets_ref))))
        for v in variants:
            rows.append(dict(scope=scope, unit=unit, variant=v, score=sc(H({f: nets_tta[f"{f}_{v}"] for f in FAMS}))))

    for f in sorted(OUT.glob("probs_subject_*.npz")):
        h = int(f.stem.split("_")[-1]); z = np.load(f); z83 = np.load(O / f"NB-083/probs_subject_{h}.npz")
        w, b = (np.load(O / f"NB-{n}/probs_subject_{h}.npz") for n in ("065", "072"))
        nets_ref = {fam: m3(z83, fam, "_adabn30") for fam in FAMS}
        nets_tta = {f"{fam}_{v}": np.mean([z[f"{fam}{i}_{v}"] for i in range(3)], 0) for fam in FAMS for v in variants}
        add("loso", f"S{h}", z83["y"], z83["stream"], z83["context"], w["covbal"], m3(w, "ms"), m3(b, "msa"), nets_ref, nets_tta)
    kp = OUT / "probs_known.npz"
    if kp.exists():
        z = np.load(kp); z83 = np.load(O / "NB-083/probs_known.npz"); g = np.load(O / "NB-079/global_probs.npz"); cv = np.load(O / "NB-079/cov_probs.npz")
        for s in sorted(SESSION):
            m = z83["stream"] == s
            nets_ref = {fam: m3(z83, fam, "_adabn30")[m] for fam in FAMS}
            nets_tta = {f"{fam}_{v}": np.mean([z[f"{fam}{i}_{v}"] for i in range(3)], 0)[m] for fam in FAMS for v in variants}
            add("known", SESSION[s], z83["y"][m], z83["stream"][m], z83["context"][m], cv["covbal"][m], m3(g, "ms")[m], m3(g, "msa")[m], nets_ref, nets_tta)
    r = pd.DataFrame(rows); tmp = OUT / "results_nb088.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results_nb088.csv")
    pd.set_option("display.width", 250); gate = {}; prim = f"{PRIMARY[0]}_lr{PRIMARY[1]:g}"
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score")
        if t.empty: continue
        print(f"\n== {scope} (n = {len(t)}) == reference {ref_name} mean {t[ref_name].mean():.4f}")
        summ = []
        for v in variants:
            if v not in t: continue
            dd = t[v] - t[ref_name]
            summ.append(dict(variant=v, mean=t[v].mean(), delta=dd.mean(), se=dd.std(ddof=1) / np.sqrt(len(dd)), up=int((dd > 0).sum()), n=len(dd)))
            if v == prim: gate[scope] = (dd.mean(), int((dd > 0).sum()))
        print(pd.DataFrame(summ).sort_values("delta", ascending=False).round(4).to_string(index=False))
        if scope == "known" and prim in t:
            print("\nper session, primary:"); print(t[[prim, ref_name]].round(4).to_string())
    if len(gate) == 2:
        ok = gate["loso"][0] >= -0.01 and gate["known"][0] >= 0.02 and gate["known"][1] >= 3
        print(f"\nGATE ({prim}): LOSO {gate['loso'][0]:+.4f} (>= -0.01), known {gate['known'][0]:+.4f} up {gate['known'][1]}/4 (>= +0.02, >= 3/4) -> {'PASS' if ok else 'FAIL'}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--score-only", action="store_true"); ap.add_argument("--skip-known", action="store_true")
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    if not a.score_only:
        if not a.skip_known:
            d, raw = load_all(COV_CACHE, RAW_ALL); held = np.isin(d["stream"], HELD_STREAMS)
            ALIGNED["known"] = causal_align(raw, d["stream"], window_cov(raw.astype(np.float64))[~held].mean(0))
            run_unit("known", raw, held, d["stream"][held], NB079_PARTS, "global")
            del d, raw; ALIGNED.clear()
        d, raw = load_joined(COV_CACHE, RAW_CACHE)
        for h in np.unique(d["subject"]):
            name = f"subject_{h}"; held = d["subject"] == h
            if (OUT / f"probs_{name}.npz").exists():
                print("skip", name, flush=True); continue
            ALIGNED[name] = causal_align(raw, d["stream"], window_cov(raw.astype(np.float64))[~held].mean(0))
            run_unit(name, raw, held, d["stream"][held], NB083_PARTS, name)
            ALIGNED.clear()
    score()


if __name__ == "__main__":
    main()
