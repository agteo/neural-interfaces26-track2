# NB-084 — NB-074 hybrid H re-packaged with causal AdaBN

Status: submitted 2026-11-07; warm-up leaderboard 0.737 (cell-mean balanced accuracy; pooled balanced accuracy 0.737; accuracy 0.737; 429 s).

Weights are byte-identical to NB-074 (`weights.pt` SHA-256
912F3B089C22472F6230A9CB88060F70686C5FABC111DE556749135BD3F3C536). The only
change is in `submission.py`: every BatchNorm layer of the twelve Shallow,
wide-Shallow and FBCNet-style nets (unaligned and aligned) normalises with the
training statistics (30 pseudo-windows) blended with the cumulative per-window
mean and second moment of the current session (NB-081/083, n0 = 30). The
multiscale nets (GroupNorm) and the covariance branch are unchanged. The running
sums live in `FusionModel._bn_state`, are cleared by `reset_state()`, and use
only the current and earlier windows of the session. No labels or metadata.

Package: `submissions/NB-084-hybrid-adabn/` and `.zip` (gitignored), root entries
`submission.py` (SHA-256 ED2E951516320570B968E12317BFD563DD40F5C1281AA999D3D05568DBFE010E)
and `weights.pt`; ZIP SHA-256 7F8057D4362AF070ACC6078EB6DD9FB98B597794196D0E8F9311EE07EB51DAB0.

Local checks (`scripts/verify_nb084_package.py`): package AdaBN matches the
NB-083 offline code to 4e-7 for Shallow, wide-Shallow and FBCNet nets; batched
and one-window predictions are identical; deep copy plus reset reproduces the
sequence exactly; reset restores first-window behaviour. In-sample replay on the
four P04/P10 later streams is class-balanced (not a score: those streams were
in the all-public fit). Full Benchopt replay remains blocked by the missing
`benchmark_utils.metrics`, as for NB-045/069/074.

Evidence: NB-083 combined gate (LOSO -0.009, P04/P10 later sessions +0.039,
3/4). Expected effect on the sealed split: little change on unseen participants,
a few points on known participants' later sessions.

## Leaderboard (2026-11-07)

Submitted. Warm-up score 0.737 cell-mean balanced accuracy (pooled balanced
accuracy 0.737, accuracy 0.737, runtime about 429 s), against NB-069's 0.683
and the first submission's 0.64. The warm-up split scores the public test
participants (P04, three sessions, and subject 8), whose windows were in the
all-public fit, so the level is partly in-sample; the +0.054 over NB-069 is
like-for-like under the same conditions and is consistent with the NB-073
(+0.040 LOSO) and NB-083 (+0.039 known sessions) development gains. Warm-up
scores are indicative only and did not select any choice.
