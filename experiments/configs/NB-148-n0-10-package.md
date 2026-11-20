# NB-148 — NB-110 with cold-start priors 10 (package)

Status: SUBMITTED 2026-11-21 by the user: SEALED 0.756 (cell-mean BA = BA = accuracy 0.756, 620 s), best sealed score; built and verified by Claude.
ZIP: submissions/NB-148-delay3-n0-10-adabn-prior.zip, 5,116,401 bytes, sha256 E0A792708C16124C4DB79183CA5F6A90811C8BCE51E3A2B70E73799B4DC225A9
(submission.py + weights.pt at the root, contents byte-checked). weights.pt sha256 CEFAB579B5FB2B2187C593992BCA6EA1541969EEE10AAE28D40844805C0C48A6;
submission.py sha256 71AFB25BB1082D2E03D9287A124CAB721D97EBC0369913E69BAC4DBC38288BA5.

## Why

The sealed order is no longer chronological (NB-141). NB-110 (no urn) and NB-116 both scored 0.753 sealed.
Fable 2026-11-21 option 2: the only variant positive on shuffled dev is the cold-start set n0 10 for delay3
re-centering, causal AdaBN and causal input alignment (NB-144 'all-10': LOSO -0.0013 (2/8), known +0.0133 (4/4);
delay3 alone +0.013 / +0.023, NB-143). Expected sealed about +0.003 +- 0.006.

## Package

- submission.py = NB-110's with SessionRecenteredOASLogCov.N0 10, BN_N0 10.0, ALIGN_N0 10 (PRIOR_N0 stays 30; no urn).
- scripts/run_nb148_final_fit.py: delay head refit on all 2,655 public windows replayed through the package's
  own _step at N0 10, each session in a fixed within-session shuffle (seed 0); nets and align_prior copied from NB-110.
  Checks: constants; covariances vs cache rel err 0; features vs offline featurize at N0 10 4.5e-08; nets identical. 139 s.
- scripts/verify_nb148_package.py: constants; NB-110 code with constants patched to 10 + NB-148 weights reproduces
  NB-148 fused exactly (0.0); equalise parity 3e-16; batch == one-window; reset / deepcopy; timing 0.0714 vs 0.0697
  s/window, sealed estimate 660 s (limit 3600).
- Official replay (seed 42, in-sample streams 3, 4, 5, 10): runs cleanly, 1.000 (as NB-110).

Logs: tracks/bci_decoding/outputs/NB-148-final-fit.log, NB-148-verify.log, NB-148-replay.log.
