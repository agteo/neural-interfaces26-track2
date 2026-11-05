# NB-049 — subject-balanced LR P10 chronology guard

Status: **designed; running**.

Compare ordinary and inverse-subject-weighted LR on the frozen causal covariance
features. Train on available session-1 streams including P10 session 1; evaluate
P10 sessions 2/3. This is diagnostic only. Subject-balanced LR is viable only
if its two-session mean is no more than 0.010 below ordinary LR.
