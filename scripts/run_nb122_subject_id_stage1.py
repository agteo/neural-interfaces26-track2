"""NB-122 stage 1: can an AdaBN subject-ID net recognise a known participant's LATER session, and stay
unsure on unseen subjects?  (Fable review 2026-11-18: the one untried dispatch route.)

NB-079 closed dispatch for static covariance fingerprints: P04's later sessions are farther from P04 s1
than from other participants.  Hypothesis: a ShallowNet trained to classify SUBJECT, with causal AdaBN at
test time (per-session BatchNorm statistics), learns session-invariant subject features.

Design (per LOSO fold h in 0, 1, 2, 4, 5, 6, 7, 9):
  train   a subject-ID ShallowNet (raw z-scored windows, no alignment: alignment removes subject
          covariance) on every stream except subject h's and except the known later sessions 4, 5, 12, 13
          (so P04 s1 and P10 s1 are in training; P10 = subject 9 is itself unseen in fold 9).
          30 epochs, AdamW lr 1e-3, wd 1e-2, batch 64, subject-balanced loss, 1 seed.
  test    causal AdaBN n0 30 per stream; cumulative subject posterior over windows 1..60
          (sum of log-probabilities, softmax), per stream:
            known streams 4, 5 (subject 3) and 12, 13 (subject 9, when 9 is in training);
            unseen: subject h's own streams.
Pre-declared STAGE 1 PASS only if BOTH:
  (a) every known stream's argmax at window 60 is its own subject, in every fold (P04 must be right);
  (b) one threshold on the max posterior separates all known streams from all unseen streams
      (min known max-posterior > max unseen max-posterior, pooled over folds).
Otherwise NB-122 FAILS and dispatch is closed for good.  A pass leads to stage 2 (specialist fusion),
which needs its own design and about 1.5 days of packaging.
GPU, about 1.5 GB RAM, about 5 min.  Writes outputs/NB-122/stage1.csv atomically; checkpoints per fold.
"""
import os
if not os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_nb048_head_screen_cv import group_weights  # noqa: E402
from run_nb065_diverse_fusion_cv import COV_CACHE  # noqa: E402
from run_nb079_known_participant_specialists import HELD_STREAMS, RAW_CACHE as RAW_ALL, load_all  # noqa: E402
import run_nb099_architecture_screen as nb099  # noqa: E402

OUT = ROOT / "tracks/bci_decoding/outputs/NB-122"
EPOCHS, LR, WD, BATCH, T_ID = 30, 1e-3, 1e-2, 64, 60
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); nb099.dev = dev


class SubjectShallow(nn.Module):
    def __init__(self, n_out, n_chans=41, filters=40, kernel=25):
        super().__init__()
        self.temporal = nn.Conv2d(1, filters, (1, kernel), padding=(0, kernel // 2), bias=False)
        self.spatial = nn.Conv2d(filters, filters, (n_chans, 1), bias=False)
        self.bn = nn.BatchNorm2d(filters)
        self.pool = nn.AvgPool2d((1, 60), stride=(1, 15))
        self.drop = nn.Dropout(0.5)
        self.head = nn.LazyLinear(n_out)

    def forward(self, x):
        x = x - x.mean(-1, keepdim=True); x = x / x.std(-1, keepdim=True).clamp_min(1e-6)
        x = self.bn(self.spatial(self.temporal(x[:, None])))
        return self.head(self.drop(torch.log(self.pool(x ** 2).clamp_min(1e-6)).flatten(1)))


def make(n_out):
    m = SubjectShallow(n_out).to(dev)
    with torch.no_grad():
        m(torch.zeros(2, 41, 480, device=dev))
    return m


def train(seed, x, y, w, n_out):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); model = make(n_out)
    xt, yt, wt = torch.from_numpy(x), torch.from_numpy(y.astype(np.int64)), torch.from_numpy(w.astype(np.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD); model.train()
    for _ in range(EPOCHS):
        perm = rng.permutation(len(x))
        for s in range(0, len(x), BATCH):
            b = torch.from_numpy(perm[s:s + BATCH])
            if len(b) < 2: continue
            loss = (nn.functional.cross_entropy(model(xt[b].to(dev)), yt[b].to(dev), reduction="none") * wt[b].to(dev)).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); return model


def predict_adabn_n(model, x, stream, n_out):
    """nb099.predict_adabn is hard-wired to 3 outputs; same causal AdaBN, n_out classes."""
    m, wrappers = nb099.with_causal_bn(model, 30.0); out = np.zeros((len(x), n_out))
    with torch.no_grad():
        for s in np.unique(stream):
            idx = np.flatnonzero(stream == s)
            for w in wrappers: w.reset()
            for i in range(0, len(idx), 64):
                j = idx[i:i + 64]; out[j] = torch.log_softmax(m(torch.from_numpy(x[j]).to(dev)), 1).cpu().numpy()
    return out


def main():
    assert dev.type == "cuda", "NB-122 expects the GPU"
    OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    d, raw = load_all(COV_CACHE, RAW_ALL); del d["cov"]
    subj, stream = d["subject"].astype(int), d["stream"]
    rows = []
    for h in (0, 1, 2, 4, 5, 6, 7, 9):
        tr = (subj != h) & ~np.isin(stream, HELD_STREAMS)
        subs = np.unique(subj[tr]); lab = np.searchsorted(subs, subj[tr])
        model = train(12200 + h, np.ascontiguousarray(raw[tr]), lab, group_weights(subj[tr]), len(subs))
        test_streams = [s for s in HELD_STREAMS if subj[stream == s][0] in subs] + sorted(np.unique(stream[subj == h]).tolist())
        for s in test_streams:
            i = np.flatnonzero(stream == s)[:T_ID]
            lp = predict_adabn_n(model, np.ascontiguousarray(raw[i]), stream[i], len(subs)).sum(0)
            post = np.exp(lp - lp.max()); post /= post.sum()
            own = int(subj[stream == s][0]); kind = "known" if s in HELD_STREAMS else "unseen"
            rows.append(dict(fold=h, stream=int(s), kind=kind, own=own, top=int(subs[post.argmax()]), max_post=float(post.max()),
                             own_post=float(post[np.searchsorted(subs, own)]) if own in subs else np.nan))
        print(f"fold {h}: " + "; ".join(f"s{r['stream']} {r['kind']} top {r['top']} ({r['max_post']:.2f})" for r in rows if r["fold"] == h)
              + f"  {time.time() - t0:.0f}s", flush=True)
        del model; torch.cuda.empty_cache()
    r = pd.DataFrame(rows); tmp = OUT / "stage1.csv.tmp"; r.to_csv(tmp, index=False); os.replace(tmp, OUT / "stage1.csv")
    k, u = r[r.kind == "known"], r[r.kind == "unseen"]
    a = bool((k.top == k.own).all()); b = bool(k.max_post.min() > u.max_post.max())
    print(f"\nknown streams correct: {int((k.top == k.own).sum())}/{len(k)} (P04: {int(((k.top == k.own) & (k.own == 3)).sum())}/{int((k.own == 3).sum())});"
          f" known max-post min {k.max_post.min():.3f}, unseen max-post max {u.max_post.max():.3f}")
    print(f"STAGE 1: (a) all known right {a}; (b) one threshold separates {b} -> {'PASS -> design stage 2' if a and b else 'FAIL: dispatch closed'}")


if __name__ == "__main__":
    main()
