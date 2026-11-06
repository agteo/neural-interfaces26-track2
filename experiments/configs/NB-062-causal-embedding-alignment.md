# NB-062 — causal temporal embedding alignment

Status: completed; feasibility failed.

If NB-061 supplies a stronger temporal embedding, maintain a current-plus-past
session embedding mean and subtract only a source-calibrated nuisance shift
before its classifier. The temporal encoder remains frozen during streaming;
only the running unlabeled mean changes and resets per session. This avoids the
P10 failure mode of direct logit centering.

Compare source-only, fixed causal alignment strengths under LOSO, then run P10
only for a promoted variant.

Run at user direction on the validated NB-054 encoder after NB-061 failed.
Subject 0 improved from 0.532090 to 0.558132, but subject 1 fell from 0.696718
to 0.682482. The two-subject non-negative feasibility gate failed; close it.
