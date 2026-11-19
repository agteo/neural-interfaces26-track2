"""NB-136: train the six net families with eyes-open REST as a fourth class (research 2026-11-19, option 1).

Basis: the official Track 02 scientific FAQ allows training on the eyes-open / eyes-closed baseline runs (28 runs,
never sent to predict).  A rest class gives the nets a task-free contrast in every training session: features that
separate rest from all three tasks are session-general "task engagement"; the three-way head must then carry the
task-specific differences.  Eyes-open only (PRIMARY, pre-declared): the tasks are performed eyes open, and the
eyes-closed alpha would be a trivially separable class.

Data: every session's BaselineOE EDF through the exact competition chain (NB-089a `chain`, fidelity 1.0000),
non-overlapping 4-s windows from baseline start + 0.5 s (5.5 s) to the stop marker (185 s): about 44 per session.
Stream ids follow the cache (sessions in (participant, session) order; checked against the cache subjects).
Training (per unit, as NB-083: 3 families sh / shB / fb x raw / causally aligned input x 3 seeds, 45 epochs,
lr 1e-3, batch 64, NB-083 seeds): task windows of the training streams plus the rest windows of the SAME training
streams (never the held unit's).  Rest label 3; weights: subject-balanced task weights as NB-083, and each
subject's rest windows together weigh one task class (1/3 of that subject's task weight); renormalised to mean 1.
Aligned family: rest windows whitened by their stream's full task-window reference (training data, so non-causal
is allowed).  Head: 4 logits; at test the rest logit is dropped (softmax over the three task logits).
Held-out probabilities plain and with causal AdaBN n0 30 (task windows only, as at test).

Pre-declared.  Reference NB-116 = urn(equalise(0.4 d3 + 0.1 ms + 0.5 nets)) with the NB-083 nets.
  PRIMARY NB-136 = the same with nets = the rest-class nets (6-family mean, AdaBN30).  GATE A or B vs NB-116.
  Also: nets alone vs NB-083 nets alone.
GPU (CUDA 0), about 2 GB RAM, 162 small nets, about 45-90 min.  Resumable (one .pt per net, npz per unit), atomic.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import cell_mean  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb053_temporal_covariance_pilot import load_joined  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE, RAW_CACHE, SEED_OFFSETS  # noqa: E402
from run_nb067_bandpower_diversity_cv import FBNet, znorm  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import N0 as AN0, causal_align, window_cov  # noqa: E402
from run_nb079_known_participant_specialists import HELD_STREAMS, RAW_CACHE as RAW_ALL, load_all, train_net  # noqa: E402
from run_nb083_adabn_full_hybrid import FAMILIES, causal_bn, dev  # noqa: E402
from run_nb085_cell_diagnostic import units, FAMS  # noqa: E402
from run_nb086_causal_prior_equalisation import equalise  # noqa: E402
from run_nb089a_build_external_cache import PROTEUS_DIR, chain, window  # noqa: E402
from run_nb095_causal_pseudolabel_covbal import KNOWN  # noqa: E402
from run_nb100_run_urn_prior import apply  # noqa: E402
from run_nb101_phase_connectivity import gate_line  # noqa: E402

O = ROOT / "tracks/bci_decoding/outputs"; OUT = O / "NB-136"; PARTS = OUT / "parts"; D3 = O / "NB-104/delay3"
REST = OUT / "rest_oe.npz"; CHANNELS = O / "NB-089/proteus_channels.json"
m3 = lambda z, k, suf="": np.mean([z[f"{k}{i}{suf}"] for i in range(3)], 0)
REF, PRIMARY = "NB-116", "NB-136 (primary)"


def build_rest():
    if REST.exists():
        return
    import mne
    channels = json.loads(CHANNELS.read_text(encoding="utf-8"))
    sessions = sorted({(p.parts[-4], p.parts[-3]) for p in PROTEUS_DIR.glob("sub-*/ses-*/eeg/*_eeg.edf")})
    xs, st, sj = [], [], []
    for s, (sub, ses) in enumerate(sessions):
        edf = next(PROTEUS_DIR.glob(f"{sub}/{ses}/eeg/*task-BaselineOE_*_eeg.edf"))
        raw = mne.io.read_raw_edf(str(edf), preload=True, verbose="ERROR"); raw.pick(channels)
        data = chain(raw).get_data() * 1e6
        ev = pd.read_csv(str(edf).replace("_eeg.edf", "_events.tsv"), sep="\t")
        t0 = float(ev.loc[ev.trial_type == "OVTK_StimulationId_BaselineStart", "onset"].iloc[0]) + 0.5
        t1 = float(ev.loc[ev.trial_type == "OVTK_StimulationId_BaselineStop", "onset"].iloc[0])
        n = 0; t = t0
        while t + 4.0 <= t1:
            w = window(data, t)
            if w is not None:
                xs.append(w.astype(np.float32)); st.append(s); sj.append(int(sub[-2:]) - 1); n += 1
            t += 4.0
        print(f"{edf.name}: {n} rest windows", flush=True)
    OUT.mkdir(parents=True, exist_ok=True); tmp = REST.with_name("rest_oe.tmp.npz")
    np.savez(tmp, x=np.stack(xs), stream=np.array(st), subject=np.array(sj)); os.replace(tmp, REST)


def four(cls):
    class Four(cls):
        def __init__(self, c):
            super().__init__(c); self.head = nn.LazyLinear(4)
    return Four


def task_probs(logits):
    return torch.softmax(logits[:, :3], 1).cpu().numpy()


def predict3(model, x):
    out = []
    with torch.no_grad():
        for s in range(0, len(x), 128):
            out.append(task_probs(model(torch.from_numpy(x[s:s + 128]).to(dev))))
    return np.concatenate(out)


def adabn3(model, x, stream, n0):
    """NB-083 adabn_predict with the rest logit dropped."""
    out = np.zeros((len(x), 3))
    with torch.no_grad():
        for s in np.unique(stream):
            idx = np.where(stream == s)[0]
            xs = torch.cat([znorm(torch.from_numpy(x[idx[i:i + 128]]).to(dev))[:, None] for i in range(0, len(idx), 128)])
            if isinstance(model, FBNet):
                h = causal_bn(model.temporal(xs), model.bn1, n0)
                h = causal_bn(model.spatial(h), model.bn2, n0).squeeze(2)
                t = h.shape[-1] // model.chunks * model.chunks
                v = h[..., :t].reshape(h.shape[0], h.shape[1], model.chunks, -1).pow(2).mean(-1)
                logits = model.head(torch.log(v.clamp_min(1e-6)).flatten(1))
            else:
                h = causal_bn(model.spatial(model.temporal(xs)), model.bn, n0)
                logits = model.head(torch.log(model.pool(h ** 2).clamp_min(1e-6)).flatten(1))
            out[idx] = task_probs(logits)
    return out


def align_rest(xr, sr, raw, d, train, prior):
    """Whiten each rest window by its stream's full task reference (as causal_align at the end of the session)."""
    c = window_cov(raw.astype(np.float64)); out = np.empty_like(xr)
    for s in np.unique(sr):
        m = train & (d["stream"] == s); ref = (AN0 * prior + c[m].sum(0)) / (AN0 + m.sum())
        w, v = np.linalg.eigh(ref); white = (v * (w.clip(1e-10) ** -0.5)) @ v.T
        i = sr == s; out[i] = np.einsum("cd,ndt->nct", white, xr[i].astype(np.float64)).astype(np.float32)
    return out


def run_unit(name, d, raw, train, held, rest, epochs):
    path = OUT / f"probs_{name}.npz"
    if path.exists():
        print("skip", name, flush=True); return
    PARTS.mkdir(parents=True, exist_ok=True); t0 = time.time()
    tr_streams = np.unique(d["stream"][train]); rm = np.isin(rest["stream"], tr_streams)
    xr, sr, jr = rest["x"][rm], rest["stream"][rm], rest["subject"][rm]
    for s in tr_streams:   # stream -> subject consistency with the cache
        assert (jr[sr == s] == d["subject"][d["stream"] == s][0]).all(), f"stream {s}: rest subject mismatch"
    prior = window_cov(raw.astype(np.float64))[train].mean(0)
    aligned = causal_align(raw, d["stream"], prior); xra = align_rest(xr, sr, raw, d, train, prior)
    wt = group_weights(d["subject"][train]); sj = d["subject"][train]; wr = np.empty(len(xr))
    for j in np.unique(jr):
        wr[jr == j] = wt[sj == j].sum() / 3.0 / (jr == j).sum()
    w = np.concatenate([wt, wr]); w /= w.mean(); y = np.concatenate([d["y"][train], np.full(len(xr), 3)])
    st_held = d["stream"][held]; res = dict(y=d["y"][held], stream=st_held, context=d["context"][held])
    print(f"{name}: {train.sum()} task + {len(xr)} rest windows from {len(tr_streams)} sessions", flush=True)
    for fam, (cls, wd, base) in FAMILIES.items():
        c4 = four(cls)
        for suffix, x, x_rest in (("", raw, xr), ("a", aligned, xra)):
            xt = np.ascontiguousarray(np.concatenate([x[train], x_rest]))
            for i, off in enumerate(SEED_OFFSETS):
                key = f"{fam}{suffix}{i}"; part = PARTS / f"{name}_{key}.pt"
                if part.exists():
                    state = torch.load(part, map_location="cpu", weights_only=True)
                else:
                    state = train_net(c4, wd, base + off + (0 if suffix else 50) + sum(map(ord, name)) % 97,
                                      xt, y, w, epochs, 1e-3, 64, dev)
                    tmp = part.with_suffix(".tmp"); torch.save(state, tmp); os.replace(tmp, part)
                model = c4(x.shape[1]).to(dev); model(torch.from_numpy(x[:2]).to(dev)); model.load_state_dict(state); model.eval()
                res[key] = predict3(model, x[held]); res[f"{key}_adabn30"] = adabn3(model, x[held], st_held, 30.0)
            print(f"  {name} {fam}{suffix}: {time.time() - t0:.0f}s", flush=True)
            del xt
    tmp = path.with_name(path.stem + ".tmp.npz"); np.savez(tmp, **res); os.replace(tmp, path); print("done", name, flush=True)


def score():
    un = {u[1]: u for u in units()}; rows = []
    jobs = [("loso", f"S{h}", f"probs_subject_{h}") for h in (0, 1, 2, 4, 5, 6, 7, 9)] + [("known", "known", "probs_known")]
    for scope, name, fn in jobs:
        z = np.load(OUT / f"{fn}.npz"); z3 = np.load(D3 / f"{name}.npz")["p"]
        us = [un[name]] if scope == "loso" else [un[k] for k in KNOWN]; off = 0
        nets_new = np.mean([m3(z, f, "_adabn30") for f in FAMS], 0)
        assert np.array_equal(np.concatenate([u[2] for u in us]), z["y"]), f"{name}: order mismatch"
        for u in us:
            _, unit, yy, st, ctx, run, br = u; n = len(yy); sl = slice(off, off + n); off += n
            sc = lambda p: cell_mean(yy, p.argmax(1), st, ctx)
            fu = lambda nets: apply(equalise(0.4 * z3[sl] + 0.1 * br["ms"] + 0.5 * nets, st, 1.0, 30, False), st, run, "sched", 1.0)
            V = {REF: sc(fu(br["nets"])), PRIMARY: sc(fu(nets_new[sl])), "nets alone, NB-083": sc(br["nets"]),
                 "nets alone, rest-class": sc(nets_new[sl])}
            for k, s in V.items():
                rows.append(dict(scope=scope, unit=unit, variant=k, score=s))
    r = pd.DataFrame(rows); tmp = OUT / "results.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "results.csv")
    pd.set_option("display.width", 220); g = {}
    for scope in ("loso", "known"):
        t = r[r.scope == scope].pivot(index="unit", columns="variant", values="score"); print(f"\n== {scope} =="); print(t.round(4).to_string())
        for a, b in ((PRIMARY, REF), ("nets alone, rest-class", "nets alone, NB-083")):
            dd = t[a] - t[b]; up = int((dd > 1e-12).sum()); g.setdefault(a, {})[scope] = (dd.mean(), up, len(dd))
            print(f"  {a:24s} vs {b:20s} {dd.mean():+.4f} (SE {dd.std(ddof=1) / np.sqrt(len(dd)):.4f}) up {up}/{len(dd)}")
    print(); print(gate_line(f"GATE [{PRIMARY} vs {REF}]", g[PRIMARY]["loso"], g[PRIMARY]["known"]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--epochs", type=int, default=45); ap.add_argument("--score-only", action="store_true")
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True)
    if not a.score_only:
        build_rest(); rest = dict(np.load(REST))
        d, raw = load_all(COV_CACHE, RAW_ALL); held = np.isin(d["stream"], HELD_STREAMS)
        run_unit("known", d, raw, ~held, held, rest, a.epochs); del d, raw
        d, raw = load_joined(COV_CACHE, RAW_CACHE)
        for h in (0, 1, 2, 4, 5, 6, 7, 9):
            run_unit(f"subject_{h}", d, raw, d["subject"] != h, d["subject"] == h, rest, a.epochs)
    score()


if __name__ == "__main__":
    main()
