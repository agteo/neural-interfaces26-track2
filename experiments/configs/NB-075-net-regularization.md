# NB-075 — regularising the aligned Shallow net

Status: completed; B and A+B+C met the gate (P10 not run alone; see NB-076).

Shallow nets reach ~1.0 training accuracy (overfit), and the nets are the least
tuned part of the pipeline. On causally aligned input (NB-070 baseline: 3-seed
ensemble LOSO 0.6293) test three pre-declared variants, 3 seeds each:
A mixup (alpha 0.4) + label smoothing 0.1; B random channel dropout (p 0.15)
+ Gaussian noise (0.1 sd on z-scored input); C weight decay 5e-2, dropout 0.7,
and SWA over the last 10 of 45 epochs.
A variant is a lead if its ensemble beats 0.6293 by +0.015 with >=5/8 folds;
leads then need a P10 check and blend test. Probabilities are saved per fold.

Result (aligned Shallow baseline 0.6293): A 0.6271 (-0.0022, 3/8); B 0.6539
(+0.0246, 7/8); C 0.6332 (+0.0039, 5/8); A+B+C ensemble 0.6629 (+0.0336, SE 0.0085;
7/8). Channel dropout + noise is the clear lever; A and C help only in the average.
