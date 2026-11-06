# NB-065 — balanced covariance + multiscale + shallow-ConvNet fusion

Status: completed; passes LOSO promotion gate, P10 guard pending.

Fusion gains so far came from diversity (a weak 0.46 temporal learner added
+0.032), and subject-balanced LR was a separate +0.0105 never combined with it.
NB-065 saves per-fold probabilities for: causal-OAS covariance LR (plain and
inverse-subject weighted), the unchanged NB-054 multiscale net (3 seeds as
NB-057), and a new Shallow-ConvNet-style net (temporal conv, spatial conv,
square, avg-pool, log; 3 seeds, bandpower-like inductive bias).

Pre-declared primary: 0.50 covbal + 0.25 MS ensemble + 0.25 Shallow ensemble.
Secondary (reported, not selected on): covbal+MS 65/35; cov+MS 65/35 (NB-057
replication); cov+MS+Shallow 50/25/25; MS+Shallow 50/50.
Improvement = primary beats NB-057 (0.583388) on LOSO mean with >=5/8 folds;
promotion additionally needs +0.015 and a P10 guard. No public score is read.

Result: primary LOSO 0.613100 versus NB-057 0.583200 (paired +0.0299, SE 0.0118;
8/8 folds), and +0.0723 over covariance-only 0.5408. Shallow-ConvNet ensemble
alone scored 0.5851 (stronger than the multiscale net's 0.5048). Subject-balanced
covariance alone +0.0105. Notable: cov+MS+Shallow 50/25/25 reached 0.6104 (6/8),
so the Shallow learner supplies most of the gain; balancing adds ~+0.003.
Next: P10 chronological guard (NB-066) before any packaging; no public score read.
