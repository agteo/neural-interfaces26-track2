# NB-077 — channel dropout + noise for wide-Shallow and FBCNet-style nets

Status: running.

NB-075 showed channel dropout (p 0.15) + Gaussian noise (0.1 sd) lifts the aligned
Shallow ensemble by +0.0246 (7/8). shB and fb also reach ~1.0 train accuracy.
NB-077 trains aligned shB_r and fb_r (3 seeds each, same augmentation).
Pre-declared H3: H2 plus shB_r and fb_r as two more equal-weight band-power
ensembles (11 groups), 0.40 covbal / 0.10 mean(ms, ms_a) / 0.50 band-power.
Gate vs H2 (0.6864): +0.01 with >=5/8 folds; then P10 (no session >0.02 below H).
