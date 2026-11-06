# NB-072 — causal alignment for all net families

Status: completed; used as hybrid ingredient (NB-073).

NB-070 aligned only the Shallow net (+0.0443 alone, blend +0.0240). NB-072 applies
the identical causal whitening (n0=30, alpha 0.1, source-only prior, per-session
reset) to the multiscale (ms), wide-Shallow (shB) and FBCNet-style (fb) nets,
3 seeds each, with unchanged architectures and hyper-parameters.

Pre-declared primary: 0.40 covbal + 0.10 ms_a + 0.50 mean(sh_a, shB_a, fb_a).
Reference: NB-070 blend 0.6558. Improvement = +0.01 and >=5/8 folds, then a P10
guard before packaging. Other blends reported only.

Result: all-aligned primary LOSO 0.672300 vs NB-070 blend 0.655800 (+0.0165, SE
0.0095; 5/8) and vs NB-067 0.6318 (+0.0405, 8/8). Aligned alone: msa 0.4766, shBa
0.6075, fba 0.6071. Not promoted alone (P10 caution from NB-071); see NB-073.

Result: all-aligned primary LOSO 0.672300 vs NB-070 blend 0.655800 (+0.0165, SE
0.0095; 5/8) and vs NB-067 0.6318 (+0.0405, 8/8). Aligned alone: msa 0.4766, shBa
0.6075, fba 0.6071. Not promoted alone (P10 caution from NB-071); see NB-073.
