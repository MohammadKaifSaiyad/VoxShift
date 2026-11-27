# D-102 Qwen environment-only probe, run 4 (diagnostic): the denied call is NumPy's `lscpu` check

Recorded 2026-11-27. Scope: `docs/proposals/2026-11-27-qwen-environment-only-trial.*`
(D-102). Evidence: `scripts/spikes/kaggle_qwen_probe/out/` (`env-run4-submission.json`,
`env-run4-runner-snapshot.py`, `env-run4/`, including `probe-failure.json`).
Earlier: [run 3](2026-11-27-d101-qwen-environment-run3.md).

## Result

The diagnostic run did what it was for: it **named the single denied call**.
The probe still failed closed, as expected. Every environment check passed for
the fourth time. No model was downloaded and nothing was constructed or
synthesized. D-102's run is consumed; no resubmission was made.

| Item | Observation |
| --- | --- |
| Notebook | `mohammadkaifsaiyad/voxshift-qwen-environment`, version 4, private, no inputs, `NvidiaTeslaT4` |
| Pushed source | SHA256 `cc180ff8…93495e4a6b2`; pulled back and matched; returned profile and probe hashes match |
| Pushed / running / error | 2026-11-27 10:46:58 / ≤ 11:03:39 / ≤ 11:06:48 UTC; about **16.5 minutes queued** |
| Runner elapsed | 162.65 s; GPU quota 29.88 h → 29.83 h |
| Probe | exit 1 after 11.61 s; probe's own elapsed 10.68 s |

Returned probe report:

```json
"denied_calls": [{"entry": "subprocess.Popen", "program": "lscpu",
  "callers": ["numpy.testing._private.utils", "numpy.testing", "numpy"]}]
"execution": {"compiler_attempts": 1, "excluded_absence_checks": 1,
  "hub_calls": 0, "model_load_attempts": 0, "triton_absence_checks": 3}
"network": {"blocked_calls": 0}
```

## What the call is

NumPy 1.26.4's `numpy/testing/_private/utils.py` (read in full from the public
v1.26.4 tag) defines:

```python
def check_support_sve():
    import subprocess
    cmd = 'lscpu'
    try:
        output = subprocess.run(cmd, capture_output=True, text=True)
        return 'sve' in output.stdout
    except OSError:
        return False

_SUPPORTS_SVE = check_support_sve()
```

It runs at import of `numpy.testing`, which one of the imported libraries pulls
in; the three recorded callers are NumPy's own frames, so the importing library
is not identified. `lscpu` is a read-only CPU-information tool; SVE is an ARM
feature, absent on the x86 T4 host. NumPy catches `OSError` and returns `False`,
and nothing else in that file reads `_SUPPORTS_SVE`. It is not a compiler,
network or model path. It is the only import-time subprocess call in that file.

The same import almost certainly ran `lscpu` unguarded in the D-95 to D-98 V3
environments (same NumPy), whose workers did not block subprocesses.

## What remains unknown

The first denial aborts the import, so calls that would follow `lscpu` are not
observed. The Qwen 12Hz/Perth import contract and the FP16 CUDA checks are still
unexercised.

## Proposed change, needing an owner decision

Make the guard answer an exact `lscpu` call from `numpy.testing._private.utils`
as "program not found" (`FileNotFoundError`, an `OSError`), never executing it,
counted separately as an allowed `subprocess_absence_checks`. NumPy's own
fallback then sets `_SUPPORTS_SVE = False`, which is correct for this host.
Answer every other subprocess or `os.system` call also with `FileNotFoundError`
instead of a probe error, so imports continue and the run collects **all**
remaining denials at once; those still count as attempts and still fail the
probe. Torch compile/JIT entries, network, hub and model loads stay unchanged.
