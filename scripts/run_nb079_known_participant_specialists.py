"""NB-079: known-participant specialists gated by a causal covariance fingerprint.

Holds out P04 sessions 2/3 (streams 4, 5) and P10 sessions 2/3 (streams 12, 13),
trains the hybrid-H global nets on the other ten session-1 streams, fine-tunes
per-participant specialists on P04/P10 session 1, fits a subject fingerprint on
static log-covariance, and saves every probability so blends and gates are
scored offline by ``analyze_nb079.py``.  Resumable: each net is a checkpoint
part; result files are written atomically.
"""
import os, sys, json
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb040_robust_session_reference_cv import DEV, featurize, log_cov_all  # noqa: E402
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb054_multiscale_temporal_cv import MultiScaleTemporalNet  # noqa: E402
from run_nb065_diverse_fusion_cv import ShallowNet  # noqa: E402
from run_nb067_bandpower_diversity_cv import FBNet, WideShallow  # noqa: E402
from run_nb070_causal_aligned_bandpower_cv import causal_align, window_cov  # noqa: E402

COV_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-036/oas_cov_run.npz"
RAW_CACHE = ROOT / "tracks/bci_decoding/outputs/NB-056/raw_all.npz"
OUT = ROOT / "tracks/bci_decoding/outputs/NB-079"
HELD_STREAMS = (4, 5, 12, 13)                 # P04 s2, P04 s3, P10 s2, P10 s3
SPECIALISTS = {3: 3, 9: 11}                   # participant -> its session-1 stream
SEED_OFFSETS = (0, 17, 34)
SPECS = {"ms": (MultiScaleTemporalNet, 3e-3, 5500), "sh": (ShallowNet, 1e-2, 6600),
         "shB": (WideShallow, 1e-2, 7700), "fb": (FBNet, 1e-2, 8800)}
EPOCHS, FT_EPOCHS, FT_LR, FT_BATCH, SPEC_COV_WEIGHT = 45, 20, 3e-4, 32, 5.0


def load_all(cov_path, raw_path):
    covz, rawz = np.load(cov_path), np.load(raw_path)
    splits = ("train", "val", "test")
    cov = {n: np.concatenate([covz[f"{s}_{n}"] for s in splits]) for n in
           ("cov", "y", "subject", "record", "stream", "context", "onset", "run")}
    raw = {n: np.concatenate([rawz[f"{s}_{n}"] for s in splits]) for n in
           ("x", "y", "subject", "record", "stream", "context", "onset", "run")}
    key = lambda d: np.rec.fromarrays([d["subject"], d["record"], d["stream"], d["run"], np.round(d["onset"], 4)],
                                      names="subject,record,stream,run,onset")
    co, ro = (np.argsort(key(d), order=("subject", "record", "stream", "run", "onset")) for d in (cov, raw))
    cov = {n: v[co] for n, v in cov.items()}; raw = {n: v[ro] for n, v in raw.items()}
    assert np.array_equal(key(cov), key(raw)) and np.array_equal(cov["y"], raw["y"]), "cache join failed"
    order = np.lexsort((cov["onset"], cov["run"], cov["stream"]))
    return {n: v[order] for n, v in cov.items()}, raw["x"][order].astype(np.float32)


def make(cls, x, device):
    model = cls(x.shape[1]).to(device); model(torch.from_numpy(x[:2]).to(device)); return model


def train_net(cls, wd, seed, x, y, w, epochs, lr, batch, device, init=None):
    torch.manual_seed(seed); np.random.seed(seed)
    model = make(cls, x, device)
    if init is not None:
        model.load_state_dict(init)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)),
                                      torch.from_numpy(w.astype(np.float32))),
                        batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    model.train()
    for _ in range(epochs):
        for xb, yb, wb in loader:
            loss = (nn.functional.cross_entropy(model(xb.to(device)), yb.to(device), reduction="none") * wb.to(device)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def predict(cls, state, x, device):
    model = make(cls, x, device); model.load_state_dict(state); model.eval(); out = []
    with torch.no_grad():
        for s in range(0, len(x), 128):
            out.append(torch.softmax(model(torch.from_numpy(x[s:s + 128]).to(device)), 1).cpu().numpy())
    return np.concatenate(out)


def cov_head(d, logc, cov, train, held, weights):
    ref = logc[train].mean(0)
    xt = featurize(logc, cov, d["stream"], ref, np.unique(d["stream"][train]), None)[0][train]
    xh = featurize(logc, cov, d["stream"], ref, np.unique(d["stream"][held]), None)[0][held]
    mean, std = xt.mean(0), xt.std(0) + 1e-6
    head = LogisticRegression(C=1e-3, max_iter=500).fit((xt - mean) / std, d["y"][train], sample_weight=weights)
    full = np.zeros((held.sum(), 3)); full[:, head.classes_.astype(int)] = head.predict_proba((xh - mean) / std)
    return full


def fingerprint_features(logc_np):
    iu = np.triu_indices(logc_np.shape[-1])
    return logc_np[:, :, iu[0], iu[1]].reshape(len(logc_np), -1).astype(np.float64)


def save(path, **arrays):
    tmp = path.with_suffix(".tmp.npz"); np.savez(tmp, **arrays); os.replace(tmp, path)


def main():
    device = torch.device(DEV)
    OUT.mkdir(parents=True, exist_ok=True); parts = OUT / "parts"; parts.mkdir(exist_ok=True)
    d, raw = load_all(COV_CACHE, RAW_CACHE)
    held = np.isin(d["stream"], HELD_STREAMS); train = ~held
    print("train windows", train.sum(), "held", held.sum(), "subjects", np.unique(d["subject"][train]), flush=True)
    aligned = causal_align(raw, d["stream"], window_cov(raw.astype(np.float64))[train].mean(0))
    inputs = {"": raw, "a": aligned}
    meta = dict(y=d["y"][held], stream=d["stream"][held], context=d["context"][held], subject=d["subject"][held])

    # 1) global nets and 2) specialists -------------------------------------------------
    global_path, spec_path = OUT / "global_probs.npz", OUT / "specialist_probs.npz"
    if not (global_path.exists() and spec_path.exists()):
        gprobs, sprobs = {}, {}
        w_train = group_weights(d["subject"][train])
        for name, (cls, wd, base) in SPECS.items():
            for suffix, x in inputs.items():
                for i, off in enumerate(SEED_OFFSETS):
                    key = f"{name}{suffix}{i}"; part = parts / f"global_{key}.pt"
                    if part.exists():
                        state = torch.load(part, map_location="cpu", weights_only=True)
                    else:
                        state = train_net(cls, wd, base + off, x[train], d["y"][train], w_train, EPOCHS, 1e-3, 64, device)
                        tmp = part.with_suffix(".tmp"); torch.save(state, tmp); os.replace(tmp, part)
                    gprobs[key] = predict(cls, state, x[held], device)
                    for subj, s1 in SPECIALISTS.items():
                        spart = parts / f"spec{subj}_{key}.pt"; own = d["stream"] == s1
                        if spart.exists():
                            sstate = torch.load(spart, map_location="cpu", weights_only=True)
                        else:
                            sstate = train_net(cls, wd, base + off + 1000 + subj, x[own], d["y"][own], np.ones(own.sum()),
                                               FT_EPOCHS, FT_LR, FT_BATCH, device, init=state)
                            tmp = spart.with_suffix(".tmp"); torch.save(sstate, tmp); os.replace(tmp, spart)
                        sprobs[f"s{subj}_{key}"] = predict(cls, sstate, x[held], device)
                    print("done", key, flush=True)
        save(global_path, **meta, **gprobs); save(spec_path, **meta, **sprobs)
        del gprobs, sprobs
    del aligned

    # covariance heads --------------------------------------------------------------------
    cov_path = OUT / "cov_probs.npz"
    logc_np = log_cov_all(d["cov"])
    logc = torch.as_tensor(logc_np, dtype=torch.float64, device=device)
    cov = torch.as_tensor(d["cov"], dtype=torch.float64, device=device)
    if not cov_path.exists():
        base_w = group_weights(d["subject"][train])
        res = {"covbal": cov_head(d, logc, cov, train, held, base_w)}
        for subj, s1 in SPECIALISTS.items():
            w = base_w.copy(); w[d["subject"][train] == subj] *= SPEC_COV_WEIGHT
            res[f"s{subj}_covbal"] = cov_head(d, logc, cov, train, held, w / w.mean())
        save(cov_path, **meta, **res); print("done covariance heads", flush=True)
    del logc, cov

    # 3) fingerprint on static log-covariance + 5) leave-one-participant-out false-match ----
    fp_path = OUT / "fingerprint.npz"
    if not fp_path.exists():
        X = fingerprint_features(logc_np); del logc_np

        def fit(mask):
            mu, sd = X[mask].mean(0), X[mask].std(0) + 1e-6
            clf = LogisticRegression(C=1e-2, max_iter=3000).fit((X[mask] - mu) / sd, d["subject"][mask])
            return lambda m: (clf.classes_, clf.predict_log_proba((X[m] - mu) / sd))

        classes, logp_held = fit(train)(held)
        res = {"classes": classes, "logp_held": logp_held}
        for subj in np.unique(d["subject"]):
            m_train = train & (d["subject"] != subj); m_test = d["subject"] == subj
            c, lp = fit(m_train)(m_test)
            res[f"loo{subj}_classes"], res[f"loo{subj}_logp"] = c, lp
            res[f"loo{subj}_stream"] = d["stream"][m_test]
            print("fingerprint loo", subj, flush=True)
        save(fp_path, **meta, **res); print("done fingerprint", flush=True)
    (OUT / "run.json").write_text(json.dumps(dict(epochs=EPOCHS, ft_epochs=FT_EPOCHS, ft_lr=FT_LR, ft_batch=FT_BATCH,
                                                   spec_cov_weight=SPEC_COV_WEIGHT, held_streams=HELD_STREAMS,
                                                   n_train=int(train.sum())), indent=2) + "\n")
    print("all done", flush=True)


if __name__ == "__main__":
    main()
