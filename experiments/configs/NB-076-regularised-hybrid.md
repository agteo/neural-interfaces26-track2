# NB-076 — regularised aligned nets inside the hybrid

Status: completed; H2 missed the LOSO gate by 0.0005; P10 not run; not promoted.

NB-075 (aligned Shallow variants) found: A+B+C ensemble LOSO 0.6629 (+0.0336 over
aligned Shallow 0.6293, 7/8), B (channel dropout + noise) 0.6539 (+0.0246, 7/8),
A mixup 0.6271 and C wd+SWA 0.6332 near-neutral alone. NB-076 adds A, B, C as
three more band-power ensembles to hybrid H.

Pre-declared H2: 0.40 covbal + 0.10 mean(ms, ms_a) + 0.50 equal-weighted mean of
nine band-power ensembles (sh, sh_a, shB, shB_a, fb, fb_a, A, B, C).
Promotion: LOSO >= H + 0.015 with >=5/8 folds, and no P10 session more than 0.02
below H in the same run. Variants (reported only): replace sh/sh_a by A/B/C;
A/B/C only; cov-weight changes.

Result: H2 LOSO 0.686400 vs H 0.671900 (+0.0145, SE 0.0065; 6/8), below the
pre-declared +0.015. Variants (reported only): replace sh/sha 0.6836 (+0.0117);
A/B/C + cov 0.6728 (+0.0008); H2 cov .3 0.6787; H2 no ms 0.6787. Gate not adjusted.
