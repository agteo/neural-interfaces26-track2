# NB-074 — all-public final fit of hybrid H

Status: packaged; local replay passed; not scored (no held-out data remains).

Frozen hybrid H (NB-073): 0.40 balanced causal covariance, 0.10 mean(ms, ms_a),
0.50 mean of six band-power ensembles (sh, sh_a, shB, shB_a, fb, fb_a). The 12
unaligned nets and the covariance head are reused unchanged from NB-069. The 12
aligned nets are fitted on all 2,655 public windows, causally whitened in
acquisition order with prior = mean shrunk window covariance of all public
windows (n0=30, alpha 0.1, per-session reset at inference). No competition score
may change any choice.

Package: `submissions/NB-074-hybrid-fusion/` and `.zip` (gitignored), root entries
`submission.py`, `weights.pt` (24 nets + covariance head + alignment prior).
weights SHA-256 912F3B089C22472F6230A9CB88060F70686C5FABC111DE556749135BD3F3C536; ZIP SHA-256 387E5FA70CD4818CFA90CFEB4B8330DB4DFA6CFE2476001CFA05F1B1FDBB9787.
Local checks: submission alignment matches training-time `causal_align` exactly
(max diff 0.0); one-window replay with deep copy and per-session reset is
deterministic and class-balanced (253/252/252); reset restores first-window
behaviour. In-sample accuracy 0.9987 is not a score. Full Benchopt replay is
still blocked by the missing `benchmark_utils.metrics`.
Evidence for H: LOSO 0.6719 (NB-067 0.6318), P10 0.7670 / 0.8383 (same-run
NB-067 0.7354 / 0.8086). Leaderboard reference: NB-069 scored 0.683.
Not submitted; submission is the user's call.
