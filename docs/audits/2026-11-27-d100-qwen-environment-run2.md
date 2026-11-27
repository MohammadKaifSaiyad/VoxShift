# D-100 Qwen environment-only probe, run 2: failed in the probe on a guard defect

Recorded 2026-11-27. Scope: `docs/proposals/2026-11-27-qwen-environment-only-trial.*`
(D-100, one rerun of D-99). Evidence: `scripts/spikes/kaggle_qwen_probe/out/`
(`env-run2-submission.json`, `env-run2-runner-snapshot.py`, `env-run2/`). Run 1 is
[`2026-11-27-d99-qwen-environment-run1.md`](2026-11-27-d99-qwen-environment-run1.md).

## Result

**Failed after 137 s in the import probe, before any model or Perth
construction.** Every environment check now passed; the probe process then
exited with an error after 13.2 s. No model was downloaded and nothing was
synthesized. D-100's single rerun is consumed; **no resubmission was made and
none is authorized.**

| Item | Observation |
| --- | --- |
| Notebook | `mohammadkaifsaiyad/voxshift-qwen-environment`, version 2, private, no inputs, `NvidiaTeslaT4` |
| Pushed source | SHA256 `992d1516…be1ad9b75a`; pulled back and matched; returned launcher receipt carries the same hash and the submitted profile |
| Pushed / running / error | 2026-11-27 06:31:07 / ≤ 06:31:24 / ≤ 06:34:02 UTC; no queue |
| Runner elapsed | 137.40 s (launcher 138.89 s); GPU quota 29.95 h → 29.91 h |
| Downloads | 3,031,977,435 bytes, as planned; all hashes verified |
| Scratch cleanup | source, runtime scratch and probe directory reported removed |

## What passed

| Stage | Seconds | Result |
| --- | ---: | --- |
| Offline install | 62.07 | 63 wheels, no resolution or builds |
| Installed audit | 18.82 | 63 distributions verified against the baseline |
| Installed tree | — | 22,534 site files, 0 unrecorded, 1 recorded wheel `.pyc`, 63 direct sources verified |
| Dependency check | 1.20 | only `torch → triton` missing, as expected |
| Import probe | 13.21 | **exit 1** |

Run 1's runner defect is therefore fixed in practice: the installed-tree check
passed on the real environment.

## Cause

The Qwen 12Hz model source imports `use_kernel_forward_from_hub` from
`transformers.integrations`. In the pinned Transformers 4.57.3
`integrations/hub_kernels.py`, that module runs `try: from kernels import (...)`
and falls back on `except ImportError:` (read from the public v4.57.3 tag). The
probe's execution guard answered any import of the excluded `kernels`,
`flash_attn`, `gradio`, `pykakasi` or `pkuseg` packages by raising its own
`ProbeError`, which is not an `ImportError`. The exception escaped Transformers'
fallback and the Qwen import failed. A local regression reproduces the exact
error, `excluded_import_attempt`. Triton had always been treated as absent
(`ModuleNotFoundError`); the other excluded packages were not.

This is inferred, not read from the run. The probe wrote its fixed-code
`probe.json`, but the runner raised on the non-zero exit and then deleted the
probe directory during cleanup. The inference rests on the 13.2 s timing (long
enough to import Torch and Transformers), the static import path above and the
local reproduction. It does not rule out a second, later defect in the probe.

## Follow-up made locally (not run remotely)

- Excluded packages now behave as absent: imports raise `ModuleNotFoundError`
  and `find_spec` returns `None`, counted as `excluded_absence_checks` (allowed
  and bounded, like `triton_absence_checks`). Their code is still never loaded,
  and the installed audit independently proves they are not installed.
- On a probe failure the runner now returns the probe's bounded report as
  `probe-failure.json` and records its fixed `probe_error` code before cleanup.
- Two test-first regressions (one reproduces the run's error); 480 stdlib spike
  tests pass. The profile pins the corrected runner and probe and is unapproved.

Still unverified: whether any imported library spawns a subprocess at import
(the probe deliberately denies that and would now report it as
`compiler_execution_attempt`), and everything the probe exists to show.
