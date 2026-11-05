# NB-044 — known-participant training composition (P10 diagnostic)

Status: **designed; not run**.

NB-043 showed strong transfer from session-1 data to P10 sessions 2/3. This
diagnostic isolates whether including P10 session 1 in a global training fit
creates that benefit.

Use the NB-043 validated P10 map and hold streams 12/13 out entirely. Keep OAS
features, seven bands, causal affine-invariant re-centering (`n0=30`), and LR
`C=1e-3` fixed. Do not read `test_*` fields.

| Variant | Training data |
|---|---|
| `global_without_p10` | Available non-P10 session-1 streams |
| `global_with_p10_s1` | Above plus P10 session 1 |
| `p10_s1_only` | P10 session 1 only |

Report causal cell-mean balanced accuracy and class recall separately for P10
sessions 2/3 plus their mean. This is offline only: identity is never exposed
to `predict`. It does not select NB-037. If `global_with_p10_s1` improves both
sessions by at least `+0.03` over `global_without_p10` and beats `p10_s1_only`
on their mean, it supports including permissible early-session data in a later
final global fit; otherwise retain the global-only default.
