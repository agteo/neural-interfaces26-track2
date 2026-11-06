# NB-067 — band-power learner diversity

Status: completed; passes LOSO gate, P10 guard (NB-068) pending.

NB-065/066 showed the Shallow-ConvNet ensemble is the strongest single learner
(LOSO 0.585, P10 0.724/0.819). NB-067 adds two band-power-style variants, 3 seeds
each, saved per LOSO fold: shB (40 filters, 51-sample temporal kernel) and fb
(FBCNet-style: shared 16-filter temporal bank, per-band spatial filters,
log-variance over 4 time chunks). Reuses NB-065 saved probabilities.

Pre-declared primary: 0.40 covbal + 0.10 MS ens + 0.50 mean(sh, shB, fb ens).
Reference: NB-065 primary 0.6131. Improvement = +0.01 and >=5/8 folds; otherwise
NB-065 stays. Other blends are reported, not selected on.

Result: primary 0.631800 vs NB-065 0.613100 (paired +0.0187, SE 0.0113; 6/8).
Alone: shB ens 0.5947, fb ens 0.5537, bandpower3 ens 0.6017. The wide-Shallow and
FBCNet-style nets are individually weaker than Shallow but add blend diversity.
Gate (+0.01, >=5/8) met.
