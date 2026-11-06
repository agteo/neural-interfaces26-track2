# NB-073 — aligned + unaligned hybrid, LOSO and P10

Status: completed; hybrid H passed LOSO and P10.

NB-072 (all nets causally aligned) reached LOSO 0.6723, but NB-071 showed aligned
Shallow loses on P10 session 3. NB-073 saves P10 session 2/3 probabilities for all
net families aligned and unaligned (3 seeds each) plus balanced covariance, so
hybrids can be scored on LOSO (NB-065/067/070/072 probabilities) and P10.

Pre-declared hybrid H: 0.40 covbal + 0.10 mean(ms, ms_a) + 0.50 mean of six
band-power ensembles (sh, sh_a, shB, shB_a, fb, fb_a).
Promotion: LOSO >= NB-067 + 0.015 with >=5/8 folds, and no P10 session more than
0.02 below the same-run NB-067 blend. Other blends are reported only.

Result: H LOSO 0.671900 vs NB-067 0.631800 (+0.0401, SE 0.0091; 8/8). P10 (same-run
NB-067 0.7354 / 0.8086): H 0.7670 / 0.8383 (+0.0316 / +0.0297). All-aligned P10
0.7725 / 0.8075. Non-declared variants (bp-only 0.6731) are reported, not selected.
Note P10 seed noise: NB-067 session 3 was 0.8338 in NB-071 and 0.8086 here.
H is promoted for an all-public final fit (NB-074).

Result: H LOSO 0.671900 vs NB-067 0.631800 (+0.0401, SE 0.0091; 8/8). P10 (same-run
NB-067 0.7354 / 0.8086): H 0.7670 / 0.8383 (+0.0316 / +0.0297). All-aligned P10
0.7725 / 0.8075. Non-declared variants (bp-only 0.6731) are reported, not selected.
Note P10 seed noise: NB-067 session 3 was 0.8338 in NB-071 and 0.8086 here.
H is promoted for an all-public final fit (NB-074).
