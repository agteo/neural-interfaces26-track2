# NB-156 — NB-148 + REVE R4 member package

Status: BUILT AND VERIFIED 2026-11-21; not submitted (submission is the user's call). Built by Claude at the user's request.

ZIP: `submissions/NB-156-nb148-reve-r4.zip` (9.4 MB; root `submission.py`, `weights.pt`)
sha256 ZIP C51ADFE75450D62B44C72888A8F27FB0DCAF6E3FE7790232DD28F130D59C3471
sha256 weights.pt FF4014D1F2DEBFCCD299A97FBC44D98680DC3CACBEFC3860557AB716ECFA92B0
sha256 submission.py A255BA377EB5279271FFE12B3D2B71E6D731CD7A31184B29E4BDDDF820E0312D

## What changed vs NB-148

- `fused = 0.8 * NB-148 mix + 0.2 * REVE`, then NB-148's causal prior equalisation (unchanged).
- REVE member: `brain-bzh/reve-base` loaded with `REVE.from_pretrained` from the worker's staged HF cache (as the
  organisers' `reve_probe.py`; `requirements = ["pip::braindecode", "pip::safetensors"]`), LoRA r8 deltas merged into
  to_qkv / to_out at load, per-channel head with causal BatchNorm (n0 10), 2 seeds. Input = the package's own causal
  alignment (ALIGN_N0 10). Channel order hard-coded (`CH_NAMES`, the cache order all packaged models use).
- cov, nets and align_prior bit-identical to NB-148.

Final fit (`scripts/run_nb156_final_fit.py`, 392 s GPU): R4 on all 2,655 public windows, chronological n0 30
alignment, seeds 0 / 1, inner-validation early stop (val subjects 8 and 0).

## Checks (`scripts/verify_nb156_package.py`, official replay, ZIP extract)

- cov / nets / align_prior identical to NB-148: True; package mix == NB-148 fused: max |diff| 0.0
- REVE package vs training code (streams 4, 12): max |dp| 0.021 (bf16 after LoRA merge), argmax agreement 1.0
- fused == 0.8 mix + 0.2 REVE: 0.0; predict == offline equalise(fused): True
- batch == one-window, deepcopy + reset, reset restores first window: True
- timing 0.171 vs 0.108 s/window (local 4060 Ti) -> sealed estimate 980 s (limit 3,600 s); load 7.8 s
- in-sample replay streams 4 / 5 / 12 / 13: 1.0 / 0.995 / 1.0 / 1.0; official replay (seed 42) 0.9987 in-sample
- extracted ZIP predicts identically to the package directory: True

## Expected effect and risks

Dev (NB-155, NB-148 configuration): LOSO +0.0159 (6/8), known -0.0045 (3/4). Sealed transfer has been about 1/6 of
dev, so expect roughly +0.003, with known-participant cells possibly slightly worse. Risks: the worker's REVE cache or
braindecode version differs from local 1.8.1 (load would fail or positions differ); not testable locally.

**Sealed result (2026-11-21):** 0.775 cell-mean BA (BA 0.774, accuracy 0.774), 944 s. +0.019 over NB-148; loaded and ran cleanly on the worker.
