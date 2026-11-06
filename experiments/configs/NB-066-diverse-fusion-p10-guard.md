# NB-066 — P10 session-transfer guard for NB-065

Status: completed; guard passed.

Trains on all non-P10 development windows plus P10 session 1, evaluates P10
sessions 2/3 (streams 12/13). Rule declared beforehand: the NB-065 primary may
not drop either session by more than 0.02 against covariance-only or the
NB-057-style fusion. Offline chronology diagnostic only; no identity-dependent
inference.

Result (s2 / s3): covariance 0.6211 / 0.6071; NB-057 fusion 0.6855 / 0.6921;
Shallow ensemble 0.7243 / 0.8187; NB-065 primary 0.7337 / 0.8176. Guard passed:
primary is +0.048 / +0.125 over the NB-057 fusion. NB-065 is promoted to the
active candidate; next is an all-public streamed final-fit package.
