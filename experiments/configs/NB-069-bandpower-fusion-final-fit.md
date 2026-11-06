# NB-069 — all-public streamed final fit of the NB-067 fusion

Status: packaged; local replay passed; not scored (no held-out data remains).

Frozen blend from LOSO (NB-067, 0.6318) and P10 guard (NB-068): 0.40 causal
subject-balanced OAS covariance LR, 0.10 multiscale-temporal 3-seed ensemble,
0.50 mean of three band-power 3-seed ensembles (Shallow, wide Shallow,
FBCNet-style). Probabilities are averaged, argmax taken. All 12 nets (45 epochs,
inverse-subject weighting) and the covariance head are fitted on all 2,655
labelled public windows. Nothing was tuned on a competition score.

Package: `submissions/NB-069-bandpower-fusion/` (`submission.py`, `weights.pt`),
ZIP `submissions/NB-069-bandpower-fusion.zip`, root entries verified.
weights SHA-256 6E1FAB5B43BDC1A3943B2CBD5A2412BF08BA0CE7059119727D160D258234A95B;
ZIP SHA-256 4FCDF0656252161D37797A5BB0F43291412B82CE5C32C050C90AF05A0D8F9AA8.

Local replay: the Solver loads, runs one (1,41,480) window at a time with
per-session `reset_state()` and a deep copy, is deterministic across two
replays, and predicts all three classes evenly. In-sample accuracy (0.98 on 757
windows) is not a score. Full Benchopt replay is still blocked by the missing
`benchmark_utils.metrics`, as for NB-045.

Expectation: LOSO 0.63 for new participants; P10-style known participants
0.73-0.81. Sealed mix unknown; plan on roughly 0.55-0.70, not a measurement.
