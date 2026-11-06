# NB-062 — causal temporal embedding alignment

Status: planned; conditional on NB-061.

If NB-061 supplies a stronger temporal embedding, maintain a current-plus-past
session embedding mean and subtract only a source-calibrated nuisance shift
before its classifier. The temporal encoder remains frozen during streaming;
only the running unlabeled mean changes and resets per session. This avoids the
P10 failure mode of direct logit centering.

Compare source-only, fixed causal alignment strengths under LOSO, then run P10
only for a promoted variant.
