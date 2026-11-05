# NB-043 — P10 chronological diagnostic

Status: **completed (2026-11-05); diagnostic only**.

Result: causal re-centering scored 0.6211 / 0.6071 on P10 sessions 2 / 3;
static reference scored 0.5309 / 0.3989. The +0.0902 / +0.2081 gains support
temporal robustness for one represented participant and motivate NB-044.

This is not a candidate-selection experiment. It tests temporal robustness on
the only repeated development participant retained in the OAS cache.

The validated map in `NB-043-p10-stream-map.csv` pairs streams 11/12/13 with
P10 sessions 1/2/3: their cached window counts uniquely match BIDS command-event
counts 192/186/199. Train a global base model on all available session-1
development streams (all non-P10 streams plus P10 stream 11); evaluate causal
and static-reference variants on P10 streams 12 and 13. Report results only;
do not select a model, alter NB-037, or upload a package.

```powershell
.venv\Scripts\python.exe scripts\run_nb043_p10_chronological_audit.py
```
