# NB-155 — R4 fresh-seed confirmation and NB-148-configuration rescore

Status: DONE 2026-11-21, DECISION PROCEED to package (both pre-declared conditions met). Run by Claude at the user's request.

Script `scripts/run_nb155_reve_r4_confirm.py`: NB-154 R4 retrained with fresh seeds 2 and 3 (averaged), predictions in
chronological order (n0 30, vs NB-103) and in the NB-142 shuffle (alignment and causal BN n0 10, vs the NB-148
configuration as NB-151). About 33 min GPU.

| Comparison | LOSO (8) | known (4) |
|---|---|---|
| CONFIRM member w0.2 vs NB-103 (chronological) | **+0.0242** (SE 0.0099, 6/8) | -0.0053 (SE 0.0076, 2/4) |
| NB-148 config member w0.2 (decision) | **+0.0159** (SE 0.0113, 6/8) | -0.0045 (SE 0.0130, 3/4) |
| NB-148 config w0.1 (post hoc) | +0.0133 (7/8) | -0.0018 (2/4) |
| NB-148 config w0.3 (post hoc) | +0.0132 (5/8) | -0.0044 (3/4) |

Conditions: (1) confirm gate A PASS (LOSO >= +0.02, 6/8 up, known >= -0.01); (2) NB-148 bar LOSO >= +0.005 and
known >= -0.005: ok (-0.0045 is close to the edge). R4 alone 0.66 LOSO / 0.61 known. Seeds 0/1 (NB-154) and 2/3
agree (+0.017 / +0.024 LOSO). Package uses weight 0.2. Sealed transfer has run at about 1/6 of dev (expect ~+0.003).
