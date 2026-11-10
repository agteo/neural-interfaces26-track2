# NB-093 — session-specific BatchNorm during training (train as AdaBN tests)

Status: CLOSED 2026-11-10. Gates FAILED, neutral: LOSO -0.0020 (3/8), known -0.0013 (1/4). Without AdaBN -0.012 / -0.025.

## Why

Causal AdaBN (NB-083) re-normalises every BatchNorm layer with the test session's own statistics. It
lifted known participants' later sessions by +0.039 but was neutral on unseen subjects (LOSO -0.009),
and the nets never saw that normalisation in training: their batches mixed all subjects and sessions.
Domain-specific BatchNorm (each batch from one domain, e.g. Kobler et al. 2022 SPDDSMBN for
inter-session / inter-subject EEG) trains the features to be read after per-session normalisation,
which is exactly what the NB-087 package does at test time. It changes no input distribution, unlike
NB-089 to NB-091, which all hurt.

## Method

- Units, nets, hyper-parameters, 45 epochs, seed formula, subject-balanced loss weights: as NB-083.
  The known unit is retrained (the NB-079 checkpoints were trained with mixed batches).
- Batches: per epoch, each training stream's windows are shuffled and split into near-equal chunks of
  about 64 (smoke test: sizes 48-64, every batch single-session, every window once per epoch); the
  chunk order is shuffled across streams. BatchNorm in train mode therefore uses one session's
  statistics per step; the running statistics become the AdaBN prior.
- Inference: unchanged NB-087 path (causal AdaBN n0 30, fusion, prior equalisation). So a pass needs
  only new `weights.pt`; `submission.py` stays NB-087's.
- Also reported (not promotable): the same nets without AdaBN; nets only.

## Pre-declared gate (paired per unit; pass if either holds)

- A, unseen-subject: LOSO >= ref + 0.02 with >= 5/8 up, and known >= ref - 0.01;
- B, session-shift: LOSO >= ref - 0.01, and known >= ref + 0.02 with >= 3/4 up.

Reference: NB-087 configuration from the saved NB-083 nets.

## Command (PowerShell, repo root)

```powershell
Remove-Item Env:COMPET_SUBMISSION_DIR -ErrorAction SilentlyContinue
.venv\Scripts\python.exe scripts/run_nb093_session_bn_nets.py
```

Re-score only: `--score-only`. Resumable (one checkpoint per net, one npz per unit, atomic). Expected
about 1.5-2 h on the RTX 4060 Ti (162 nets, same data size as NB-083) and about 1.5 GB RAM.

## If it passes

NB-094: final fit of the 18 nets on all public data with session batches; package with NB-087's
`submission.py` and new weights; verify and replay as NB-087.
