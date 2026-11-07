# NB-080 — P04 chronological guard for hybrid H

Status: completed; P04 later sessions are far below P10; diagnostic recorded.

P04 (subject 3, streams 3 / 4 / 5) exposes three public sessions but has never
been used as a known-participant guard; all known-participant evidence so far is
P10 alone. The map in `NB-080-p04-stream-map.csv` was validated by matching every
run's label sequence to the BIDS `trial_type` order (6/6 runs per session, and
0/6 against the other sessions); the same check reconfirmed the P10 map.

Design: the NB-079 global hybrid H (24 nets + balanced covariance; trained on the
ten session-1 streams, i.e. without P04 sessions 2 / 3 and P10 sessions 2 / 3) is
scored on P04 sessions 2 and 3 and, in the same run, on P10 sessions 2 and 3.
Report cell-mean balanced accuracy, per-class recall and first-20-window
accuracy. This is a no-collapse diagnostic against the LOSO level (0.67) and the
earlier P10 guard (0.767 / 0.838 in NB-073); it does not select a model.

P04 is a public warm-up test participant. Its labels are read here offline as a
chronological guard only; the public-stream Benchopt score is not read.

## Result

Global H (trained on ten session-1 streams, 1,889 windows):

| session | cell | recall MI / sub / word | first-20 acc |
|---|---:|---|---:|
| P04 s2 | 0.5681 | 0.69 / 0.34 / 0.68 | 0.55 |
| P04 s3 | 0.4709 | 0.92 / 0.14 / 0.35 | 0.40 |
| P10 s2 | 0.7516 | 0.41 / 0.89 / 0.95 | 0.85 |
| P10 s3 | 0.8374 | 0.67 / 0.91 / 0.94 | 0.75 |

P10 reproduces NB-073 (0.767 / 0.838) to within seed noise. P04 does not pass a
no-collapse check: session 3 is near chance on mental subtraction (0.14) and word
generation (0.35), below the LOSO level (0.67). The covariance fingerprint
confirms the cause: P04's later sessions are farther from its own session 1 than
from other participants. Known-participant transfer is therefore
participant-dependent, and P10 alone was an optimistic guard. Both P04 and P10
later sessions must be used as the guard from now on, and the sealed expectation
should be revised down (the known half is not uniformly near 0.8).
