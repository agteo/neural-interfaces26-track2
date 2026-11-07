# NB-084 — NB-074 hybrid H re-packaged with causal AdaBN

Status: submitted 2026-11-07 to the SEALED phase (3rd of 5 team submissions); sealed leaderboard 0.737 (cell-mean balanced accuracy; pooled 0.737; accuracy 0.737; 429 s); rank 55, leader 0.838.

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

## Leaderboard (2026-11-07, corrected the same day)

Submitted. Score 0.737 cell-mean balanced accuracy (pooled 0.737, accuracy
0.737, about 429 s); rank 55 on the sealed leaderboard, leader 0.838. This is a
SEALED-phase score: the organisers' pages (fetched 2026-11-07) state the warm-up
closed on 2026-11-01 and the sealed phase runs 2026-11-05 to 2026-11-21 23:59 CET
on private later sessions and new participants. Proof that it is not the public
warm-up data: replaying this exact package through the organisers' streaming
evaluator on the local public test participants (seed 42, subjects 3 and 8)
scores 0.9974 (`scripts/replay_official_stream.py`), i.e. in-sample. The earlier
0.64 and NB-069's 0.683 were also sealed scores. 0.737 sits inside the
pre-registered sealed expectation of 0.70--0.76. Sealed quota: 5 submissions per
team per track in total, at most 1 per day, best eligible score counts; this was
the team's 3rd, so 2 remain.
