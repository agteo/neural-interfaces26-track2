# NB-044 — known-participant training composition (P10 diagnostic)

Status: **completed (2026-11-05); diagnostic supports inclusion**.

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

## Command

```powershell
.venv\Scripts\python.exe scripts\run_nb044_known_participant_composition.py
```

## Result

`global_without_p10` scored 0.4360 / 0.4293 on P10 sessions 2 / 3. Adding P10
session 1 raised these to 0.6211 / 0.6071 (`+0.1851` / `+0.1778`) and produced
a 0.6141 mean, slightly above P10-only training (0.6102). Class-0 mean recall
rose from 0.0705 to 0.4993. This supports a later all-permissible global final
fit, while remaining one-participant diagnostic evidence.
