# NB-105: NB-103 delay-covariance + causal AdaBN + prior equalisation package

## Candidate

NB-087 (hybrid fusion, causal AdaBN, causal class-prior equalisation) with the
covbal branch replaced by the NB-102 time-delay covariance branch, as selected in
NB-103: `equalise(0.4 delay + 0.1 ms + 0.5 nets)`, gamma 1, n0 30. Per band, the
delay branch takes the OAS covariance of `[x(t); x(t + lag)]` (82 x 82), with lags of
12, 5, 3, 2, 1, 1 and 1 samples. It then takes the matrix log, re-centres it
causally per session on the source reference, and applies a logistic regression.

## Evidence (development only)

NB-103 vs NB-087, paired: LOSO `+0.0066` (6/8), known later sessions `+0.0225`
(4/4); gate B passed. The confirmation re-fit at C 3e-4 gave `+0.0066` /
`+0.0238` (3/4). The swap was chosen after NB-102's units had been seen, and it
passed by small margins. NB-104 (order-3 embedding) did not meet the selection bar
over NB-103. No competition score was used to select anything.

## Package

- `submissions/NB-103-delay-adabn-prior/` and `.zip` (gitignored): `submission.py`, `weights.pt`.
- Final fit: `scripts/run_nb103_final_fit.py`. Only the delay head is fitted: on all
  2,655 public windows, replayed in order through the package's own `_step`, at
  C 1e-3 with subject-balanced weights. The nets and alignment prior are copied
  bit-identical from NB-087. Three checks run before saving, and all passed:
  - the package's covariances match the NB-102 cache;
  - the package's features match the offline pipeline;
  - the nets and alignment prior are identical to NB-087's.
- weights SHA-256 `EA4E06CF0C0C24418B826197CFDC826C439E0FC53545C3258B5DDC83D3C7A6BF`.
- submission.py SHA-256 `CE400BCB63D27F8C4FA47705ED9FF42C1668C7EE1F9459191AD6E73DB2225D55`.
- ZIP SHA-256 `EF79C0603C242A2F671A7367B9C53EDB862F8273781A740FCEC029EFEA085AC6`.
- Mutable per-session state, all cleared by `reset_state()`:
  - the delay branch's running log reference;
  - the alignment running covariance sum;
  - the AdaBN running sums;
  - the fused-probability running sum and count.

## Replay status

`scripts/verify_nb103_package.py` and `scripts/replay_official_stream.py --package
submissions/NB-103-delay-adabn-prior` were run by the user, with
`TRACK2_DATA_DIR=C:\Users\alext\Documents\BCI\data` set. The replay fails
without it, because benchopt's data path is only defined inside a benchopt run.

## Leaderboard

Submitted 2026-11-14. SEALED cell-mean balanced accuracy `0.752` (balanced
`0.752`, accuracy `0.752`), duration 566.8 s. Rank 102. The previous best was
NB-084 at `0.734` after the Nov 10 rerun. NB-087 was never submitted, so the
`+0.018` cannot be split between prior equalisation and the delay branch. The
gain lies inside the range development predicted (0.74 to 0.78 for NB-087, plus
about 0.01). 4 of 7 sealed submissions used; one per day until 2026-11-21.
