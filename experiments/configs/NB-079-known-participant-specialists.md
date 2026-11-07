# NB-079 — known-participant specialists gated by an EEG covariance fingerprint

Status: completed; failed the safety gate; closed.

## Motivation

The sealed test mixes later sessions of the ten public participants with ten
unseen participants. Hybrid H (NB-073/074) is one global model. Offline analysis
of the saved H probabilities (2026-11-07) showed: (1) the remaining errors are a
motor-imagery collapse that is subject-specific (held-out P10 MI recall 0.05;
known P10 MI recall 0.43 / 0.69 while the other two classes exceed 0.88); (2)
subject identity is decodable label-free from the static OAS log-covariance
(0.999 within session, 1.00 / 0.985 per window on P10 sessions 2 / 3, 100% after
five accumulated windows). A per-participant specialist can therefore be
dispatched from EEG alone, causally, inside a session.

## Compliance

- `predict` receives EEG only. The fingerprint is a classifier fitted on public
  labelled data; its posterior is accumulated causally over the current session
  only and reset at every new session (`reset_state`). No participant, session,
  run or interface metadata is used, and no labels are used at inference.
- Specialists are fine-tuned offline on public labelled sessions only. No
  sealed-participant calibration is assumed.
- Unseen participants must fall back to the global model: the gate requires
  identity confidence above a threshold, and the false-match rate on held-out
  subjects is measured and gated below.
- The FAQ permits "statistics-based alignment or gradient updates inside
  `predict`" using current and earlier windows of the session; identity gating
  is a statistics-based, label-free, session-bounded adaptation.

## Design

Data: all 14 public streams (`NB-056/raw_all.npz` joined to
`NB-036/oas_cov_run.npz`). Held out: P04 sessions 2 / 3 (streams 4, 5; map in
`NB-080-p04-stream-map.csv`) and P10 sessions 2 / 3 (streams 12, 13; map in
`NB-043-p10-stream-map.csv`). Train: the other ten streams (ten participants,
session 1 each; 1,889 windows). Acquisition order is preserved in every stream.

1. Global nets: ms, sh, shB, fb × {unaligned, causally aligned (n0 30, alpha 0.1,
   train-only prior)} × 3 seeds, 45 epochs, as in NB-073. Global balanced
   covariance head as in NB-065. This global H scored on the four held sessions
   is the NB-080 P04 guard and a P10 re-run.
2. Specialists for P04 and P10: each global net is fine-tuned on that
   participant's session-1 windows (lr 3e-4, 20 epochs, batch 32, same weight
   decay, uniform weights). Specialist covariance head: the global balanced LR
   re-fitted with that participant's session-1 windows weighted 5x.
3. Fingerprint: multinomial LR (C 1e-2) on standardised upper-triangular
   log-covariance features (7 bands) with subject labels over the ten training
   streams. At inference the per-window log-posterior is accumulated within the
   session (uniform prior over the ten known participants); confidence c_t is
   the running posterior of the leading participant.
4. Gated blend: p = w·p_specialist(leader) + (1 − w)·p_global with
   w = c_t if c_t ≥ 0.9 else 0. Specialists exist only for P04 and P10 here, so
   a leader without a specialist uses the global model (w = 0).
5. False-match check: for each of the ten participants, re-fit the fingerprint
   without that participant and record c_t on its windows (it is then an
   unseen participant). Report the fraction of windows with c_t ≥ 0.9.

## Pre-declared rules

- Primary: mean over the four known sessions of the gated blend versus global H,
  paired per session. Promote if ≥ +0.02 with ≥ 3/4 sessions improved.
- Safety gate: false-match rate (c_t ≥ 0.9 on unseen participants) ≤ 5% of
  windows. If it fails, the gate threshold is not tuned on these data; the
  branch is closed or redesigned.
- NB-080 (P04 guard of global H): report P04 sessions 2 / 3 cell scores and
  per-class recall; a no-collapse check against the LOSO level (0.67), not a
  selector.
- Non-declared variants (specialist alone, w = 1 oracle dispatch, running
  threshold 0.5) are reported, not selected on.

## Result

Specialists help when dispatched by an oracle: mean over the four known later
sessions 0.6849 vs global H 0.6570 (+0.0279, 4/4; P04 +0.022 / +0.042, P10
+0.032 / +0.015), mostly through MI recall (P10 s3 0.67 -> 0.76). But the gate
cannot be deployed:

- The closed-set fingerprint identifies P10 (own posterior 0.92 / 0.64) but
  mis-identifies P04's later sessions almost entirely (leader = participant 7 on
  166/189 windows of session 2, participant 8 on 106/188 of session 3; own
  posterior 0.08 / 0.17). The gated primary therefore gains only on P10
  (+0.0119 mean, 2/4) and fails the +0.02 / 3-of-4 rule.
- False-match rate on unseen participants at tau 0.9: 0.916 of windows (gate
  <= 0.05); every held-out participant reaches confidence 1.0, because a
  cumulative softmax posterior saturates on any input.
- Open-set check (standardised log-covariance, distance of the 20-window session
  mean to participant centroids): known later sessions sit 48--63 from their own
  centroid and 51--62 from the nearest other participant, while unseen
  participants sit 42--56 from the nearest centroid. Cross-session drift is as
  large as between-participant distance, so no threshold separates "known,
  later session" from "unseen" in this feature space. P04's later sessions are
  closer to other participants than to P04 session 1.

Decision: the fingerprint-gated specialist is closed. The specialist gain exists
but is unreachable without a reliable open-set identifier; the within-session
covariance fingerprint found in the exploratory analysis (0.999) was in-session
and does not survive the session shift that is the competition's actual test.
Outputs: `tracks/bci_decoding/outputs/NB-079` (results_nb079.csv,
false_match_nb079.csv, all probabilities and checkpoints).
