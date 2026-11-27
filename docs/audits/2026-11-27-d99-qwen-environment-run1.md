# D-99 Qwen environment-only probe, run 1: failed on a runner check before any import

Recorded 2026-11-27. Scope: `docs/proposals/2026-11-27-qwen-environment-only-trial.*`
(D-99). Evidence: `scripts/spikes/kaggle_qwen_probe/out/` (`env-run1-submission.json`,
`env-run1-runner-snapshot.py`, `env-run1/`).

## Result

**Failed after 150 s, before any Qwen, Perth or Torch import.** The install and
the installed audit passed; the next check, the runner's installed-tree scan,
rejected a file that the environment legitimately contains. No model was
downloaded and nothing was synthesized. D-99's single run is consumed; **no
resubmission was made and none is authorized.**

| Item | Observation |
| --- | --- |
| Notebook | `mohammadkaifsaiyad/voxshift-qwen-environment`, version 1, private, no inputs, `NvidiaTeslaT4` |
| Pushed source | SHA256 `5e3bcccb…9de0ae7`; pulled back and matched; the returned launcher receipt carries the same hash |
| Pushed / running / error | 2026-11-27 03:58:44 / ≤ 03:58:55 / ≤ 04:21:56 UTC (status poll) |
| Runner elapsed | 149.98 s (launcher 151.30 s); GPU quota 30.00 h → 29.95 h |
| Downloads | 3,031,977,435 bytes, exactly the planned figure; interpreter and all 63 wheels full-hash verified |
| Allocation | two T4s allocated, index 0 visible |
| Scratch cleanup | source, runtime scratch and probe output reported removed |

## What passed

- Interpreter archive verified, venv created, Python 3.11.16 confirmed.
- Offline install of the 63 pinned wheels in 63.7 s with no resolution or build.
- Installed audit (19.0 s): 63 distributions, 22,506 verified RECORD rows,
  no errors, no unrecorded native files; the contract matched every
  distribution against the bound baseline (`installed_audit.status: verified`).
- 21 supplementary notices copied and hash-verified.

## Cause

The runner's `verify_installed_tree` rejects every `.pyc` file in site-packages.
numpy 1.26.4's own wheel ships one,
`numpy/distutils/__pycache__/conv_template.cpython-311.pyc` (14,202 bytes), listed
in numpy's RECORD and hash-verified by the collector. The same file was present
in the D-95 to D-98 environments, whose runners had no such scan. The model-free
tests used a synthetic site without it.

The child stage records only `environment_stage_failed`, so the code was
inferred, not read. The inference is strong: the file is certainly present, so
the check certainly fails once reached. The only earlier check in the same
function, the per-wheel `direct_url.json` comparison, is consistent with passing:
all 63 recorded `direct_url.json` sizes equal exactly the size the check expects.
Whether the remaining set comparison (every site file recorded) would pass is
not observed.

## Follow-up made locally (not run remotely)

- A `.pyc` is now accepted only when it appears in a distribution's RECORD with
  status `verified`; unrecorded or unverified bytecode and `sitecustomize`/
  `usercustomize` are still rejected.
- The child now exports its fixed failure code (`error_code`), never messages
  or paths, so a future failure is diagnosable from the evidence.
- Three test-first regressions; 478 stdlib spike tests pass.
- The profile pins the corrected runner and is back to unapproved. The submitted
  profile (`0f0a4bc4…`) and runner (`2ace4277…`) remain embedded in the run 1
  snapshot.

## Still open

Everything the probe was meant to show: that the 12Hz Qwen APIs and the real
Perth class import under the guards, and the fixed FP16 CUDA checks. A rerun
needs a new owner decision. Qwen synthesis still needs an eligible consented
reference.
