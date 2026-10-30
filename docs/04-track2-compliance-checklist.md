# Track 2 compliance checklist

Use this checklist before implementing, running, packaging, or uploading a
competition-facing experiment.

## Data and training

- Use only public datasets whose licences permit competition use.
- Record every external corpus, pretrained model, licence, and training-compute
  estimate for the eventual method description and reproducibility audit.
- Never access the sealed split, its labels, hidden paths, or score outputs
  beyond the permitted aggregate leaderboard feedback.
- Never modify, replace, or bypass the scoring/ingestion harness.

## Model-facing inference

- `predict(X)` receives EEG only. Do not rely on participant, session, run,
  interface, labels, file paths, dataset names, or any undocumented metadata.
- Accept the supplied fixed `(1, 41, 480)` EEG window contract through
  `meta`; do not require raw 500 Hz recordings or auxiliary channels.
- Return one integer class index per window.
- Do not download data or weights during `load_model` or `predict`.
- Do not write into the read-only submission directory at evaluation time.
- Use only dependencies already in the evaluator image; package inference code
  in root-level `submission.py` plus non-Python artifacts such as weights.

## Causal adaptation

- A session begins from a fresh deep copy of the submitted model and invokes
  `reset_state()` when available.
- Adaptation may use only the current window and windows already observed in
  that same session, without labels.
- Never use future windows, whole-recording fitted test statistics, hidden
  labels, or state carried across sessions.
- Ensure the submitted model supports `copy.deepcopy` and that every mutable
  adaptation buffer is reset at a session boundary.

## Resources and submissions

- Keep total evaluation inference below 60 minutes on one A100 GPU.
- Keep uploaded storage within the profile's shared 15 GB limit.
- Validate the exact ZIP locally before upload. ZIP root must contain
  `submission.py` and all required artifacts.
- Preserve code revision, resolved config, data/pretraining disclosure,
  checkpoint hashes, and compute estimate for every promoted candidate.
- Treat sealed-phase submissions as scarce: one per day and five total per
  participant/track. Do not use them for iterative hyperparameter tuning.

## NB-024 design gate

The proposed causal-normalization experiment is compliant only if its running
statistics are updated from the current/past window within `predict`, are
stored only on the per-session model copy, are reset by `reset_state()`, and
are never fitted over an entire evaluation recording. Its base classifier must
remain global because identity metadata are unavailable to `predict`.

## Sources

- `codabench/pages/terms.md` — data, compute, quota, disclosure, and audit
  rules.
- `codabench/pages/participate.md` — submission packaging and worker rules.
- `codabench/pages/scientific_faq_bci.md` — Track 2 input and causal-adaptation
  contract.
