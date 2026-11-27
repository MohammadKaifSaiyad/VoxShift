# D-101 Qwen environment-only probe, run 3: one denied compiler-guard call during imports

Recorded 2026-11-27. Scope: `docs/proposals/2026-11-27-qwen-environment-only-trial.*`
(D-101). Evidence: `scripts/spikes/kaggle_qwen_probe/out/` (`env-run3-submission.json`,
`env-run3-runner-snapshot.py`, `env-run3/`, including `probe-failure.json`).
Earlier runs: [run 1](2026-11-27-d99-qwen-environment-run1.md),
[run 2](2026-11-27-d100-qwen-environment-run2.md).

## Result

**Failed after 120 s in the import probe with `compiler_execution_attempt`,
read directly from the returned probe report.** Every environment check passed
again. No model was downloaded and no Qwen or Perth model was constructed.
D-101's run is consumed; **no resubmission was made and none is authorized.**

| Item | Observation |
| --- | --- |
| Notebook | `mohammadkaifsaiyad/voxshift-qwen-environment`, version 3, private, no inputs, `NvidiaTeslaT4` |
| Pushed source | SHA256 `9ba33efa…eb54a348`; pulled back and matched; launcher, profile and probe hashes in the returned files match the submission |
| Pushed / running / error | 2026-11-27 09:52:08 / ≤ 09:52:25 / ≤ 09:54:31 UTC; no queue |
| Runner elapsed | 119.84 s; GPU quota 29.91 h → 29.88 h |
| Environment stages | install 62.06 s, audit 18.42 s, tree scan, dependencies 0.60 s: all passed |
| Probe | exit 1 after 12.01 s; probe's own elapsed 9.99 s |

Returned counters: `compiler_attempts: 1`, `excluded_absence_checks: 1`,
`triton_absence_checks: 3`, network, hub and model-load attempts all 0.

## What this shows

- **Run 2's fix worked.** The one excluded-package check is Transformers'
  optional `kernels` import, now answered as absent; Transformers continued.
- **One guarded compiler entry was called during imports**, after that
  `kernels` check (counters are cumulative and the first denial aborts the
  import), so it came from the remaining Transformers 4.57.3 imports reached by
  the Qwen sources, or from Perth. The guarded set is `subprocess.Popen`,
  `os.system` and the Torch compile/JIT/inductor/cpp-extension entries.
- The pinned Qwen sources contain no JIT, compile or subprocess calls. The D-98
  V3 worker guarded the same Torch entries with zero attempts while importing
  Torch, torchaudio, librosa, Perth and Transformers 5.2, but it did not guard
  `subprocess.Popen`/`os.system`. A subprocess call (for example a CPU or
  library probe) or a Transformers-4.57.3-only JIT path are the leading
  possibilities. **Which entry and which caller is not in this evidence.**

## Follow-up made locally (not run remotely)

- The guard now records each denied call as fixed-format diagnostics: the
  guarded entry name, the program basename for a subprocess, and up to three
  calling module names (bounded to eight records). The runner requires that
  list to be empty on success.
- Two test-first regressions; 482 stdlib spike tests pass. The probe still fails
  closed: no guarded entry is relaxed or allowlisted.

A further run would identify the call. If it proves benign (for example a
`uname` CPU query), allowing it would be a scope decision for the owner; if it
is a real compilation path, the probe has done its job.
