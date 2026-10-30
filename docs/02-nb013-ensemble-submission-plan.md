# NB-013 ensemble submission plan

NB-013 is the current leading public result (`test/bal_acc_stream_mean =
0.3669995368`). Its three retained CTNet members are staged for eventual
submission in `submissions/NB-013-ctnet-ensemble/`; this is not yet a ZIP or
an upload.

## Submission behavior

The wrapper recreates three default CTNet architectures, loads the retained
NB-004/005/006 Lightning checkpoints, averages pre-softmax logits, and emits
one class index for each streamed window. It holds no adaptive state, so the
Track 2 session-reset rule is naturally satisfied.

## Gate before packaging

1. Copy only the three manifest-matched checkpoints into the staging folder.
2. Verify SHA-256 against `weights.manifest.json`.
3. Run the official local Benchopt replay on the public PROTEUS selector.
4. Confirm the flat ZIP layout and no unnecessary files.
5. Upload only after that replay succeeds.

The initial NB-013 ZIP was invalid because it placed files beneath an enclosing
directory and omitted every checkpoint. Future packaging uses
`scripts/package_nb013_ctnet_ensemble.py`, which validates the three manifest
hashes and writes only root-level files into a new ZIP. It does not upload.

NB-014 (`0.35493`) is a valid fourth CTNet replication but is not part of this
candidate until a separate four-member ensemble has been evaluated.
