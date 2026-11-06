# NB-070 — causal spatial alignment before band-power nets

Status: completed; gate met, P10 guard (NB-071) pending.

Causal covariance re-centering is the strongest mechanism found (NB-036), but
the band-power nets see unaligned raw windows. NB-070 whitens each raw window by
R_t^{-1/2}, R_t = (30*C_prior + sum_{s<=t} C_s)/(30+t), C = shrunk (alpha 0.1)
window covariance, C_prior = source-train mean covariance, running over the
window's own session only (reset per session; current and earlier windows only).
Training sessions are aligned the same way. Then the unchanged Shallow net
(3 seeds) is trained. Source-only fitting; no labels at inference.

Pre-declared test: aligned Shallow ensemble vs unaligned Shallow ensemble
(LOSO 0.5851): promote to blend if +0.015 and >=5/8 folds. Blend then re-scored
with NB-067 weights, replacing Shallow by aligned Shallow (reported only).

Result: aligned Shallow ensemble 0.629300 vs unaligned 0.585100 (paired +0.0443,
SE 0.0239; 6/8). Blend with aligned Shallow replacing Shallow in the NB-067
weights: 0.655800 vs NB-067 0.631800 (+0.0240, SE 0.0040; 8/8). Adding the
aligned net as a fourth member: 0.6530. Largest gains on subjects whose
unaligned nets were weak (subject 1: 0.536 -> 0.735). Gate (+0.015, >=5/8) met.
