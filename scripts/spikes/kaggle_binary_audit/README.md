# Static OpenMP provenance comparison

Phase 0 Q-51 audit only. `run_comparison.py` reads the exact Torch 2.6.0 wheel
and CentOS 7 libgomp RPM as data in private Kaggle CPU scratch. It does not
install packages, load libraries, use models or execute the inspected binaries.
This audit does not authorize runtime use of additional components.

`compare_elf.py` implements bounded RPM/CPIO extraction and ELF64 inspection
using the Python standard library. It verifies the selected member hashes and
compares ELF identity, GNU build ID, every executable section and `.rodata`.
All section differences are retained. A match is neither whole-file identity,
RPM signature verification, a reproducible build nor a license clearance.

Limits: 1 GiB explicit download budget; 2 GiB free scratch at start; 900-second
download deadline; 2 MiB library members; 16 MiB expanded RPM payload. The
submitted launcher runs a child with `python -S`, a 1,100-second timeout and a
1,200-second Kaggle cap. Binary archives stay under `/tmp` and are removed on
normal completion. A forced platform termination cannot prove immediate remote
erasure. Only `comparison.json`, `launcher.json` and sanitized status logs belong
in saved outputs.

Local checks do not download or execute binaries:

```bash
python3 -S -m unittest discover -s tests/spikes -p 'test_kaggle_binary*.py' -v
```

The first reviewed submission is the private, CPU-only notebook
`mohammadkaifsaiyad/voxshift-binary-audit`, version 1, with no attached inputs.
`out/run1-submission.json` pins the exact uploaded source and module hashes;
`submissions/run1/` is generated and ignored. Reconcile the remote version/status
before any retry. Pull and verify privacy, disabled GPU/TPU, empty source lists
and the uploaded source hash, then fetch JSON only. The first result is stored
under `out/run1/`; retain separate directories and receipts for any later run.

Source evidence and the approved audit boundary are in
`docs/audits/2026-11-07-q51-torch.md` and
`docs/audits/2026-11-06-q51-plan.md`. The scope proposal remains an owner decision.
