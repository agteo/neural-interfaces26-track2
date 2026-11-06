# NB-077 — channel dropout + noise for wide-Shallow and FBCNet-style nets

Status: completed; failed the gate; not promoted.

NB-075 showed channel dropout (p 0.15) + Gaussian noise (0.1 sd) lifts the aligned
Shallow ensemble by +0.0246 (7/8). shB and fb also reach ~1.0 train accuracy.
NB-077 trains aligned shB_r and fb_r (3 seeds each, same augmentation).
Pre-declared H3: H2 plus shB_r and fb_r as two more equal-weight band-power
ensembles (11 groups), 0.40 covbal / 0.10 mean(ms, ms_a) / 0.50 band-power.
Gate vs H2 (0.6864): +0.01 with >=5/8 folds; then P10 (no session >0.02 below H).

Result: shB_r alone 0.6327 (unregularised 0.6075), fb_r 0.6125 (0.6071). H3 blend
0.681800 vs H2 0.686400 (-0.0046, SE 0.0050; 4/8) and +0.0099 vs H (6/8). Replacing
the unregularised aligned shB/fb with regularised ones: 0.6798. The blend is
saturated; extra similar band-power members add no diversity. P10 not run.
