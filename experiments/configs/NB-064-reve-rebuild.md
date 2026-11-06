# NB-064 — REVE operational rebuild

Status: completed; operational check only.

The retained REVE fine-tuned checkpoints were absent, but the cached
`brain-bzh/reve-base` foundation model remained available. This run rebuilds
the official NeuralBench REVE seed-33 proxy experiment to restore a verified
checkpoint and validate the 200 Hz/channel-mapping/LoRA pipeline.

Result: public-proxy streamed balanced accuracy 0.361413, below the historical
NB-017 result of 0.368659. It is not current LOSO/P10 selection evidence. The
value of this run is a restored, local checkpoint for a future current-protocol
REVE feature-probe implementation.
