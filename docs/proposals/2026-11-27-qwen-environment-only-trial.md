# Q-50: one Qwen environment-only probe on Kaggle (no model, no voice)

Prepared 2026-11-27.

**Status: D-99 approved one run on 2026-11-27; it was submitted and failed on a
runner check before any import** ([result](../audits/2026-11-27-d99-qwen-environment-run1.md)).
D-100 approved one rerun the same day; it passed every environment check and
failed in the import probe on a guard defect ([result](../audits/2026-11-27-d100-qwen-environment-run2.md)).
D-101 approved one further run the same day; the environment passed again and the
import probe stopped on one denied compiler-guard call ([result](../audits/2026-11-27-d101-qwen-environment-run3.md)).
The probe now names denied calls; D-102's diagnostic run identified the call as
NumPy's import-time `lscpu` SVE check ([result](../audits/2026-11-27-d102-qwen-environment-run4.md)).
D-103 approved answering that exact call as absent (never executed) plus one
run, which **passed** and was verified ([result](../audits/2026-11-27-d103-qwen-environment-passed.md)).
No further run is authorized. The SPEC §4.4 addition below was applied under D-99. The exact profile is
[`2026-11-27-qwen-environment-only-trial.json`](2026-11-27-qwen-environment-only-trial.json).
It is derived from the [November 21 profile](2026-11-21-qwen-environment-probe.json),
whose CPU static collection is complete and consumed. The candidate identity is
unchanged: the same 62 runtime wheels, bootstrap, interpreter, limits, Qwen
overlay and GCC components.

## What the run would do

One private `voxshift-qwen-environment` notebook, one visible Tesla T4,
1,200-second session, 4 GiB download cap (3,031,977,435 bytes planned), 32 MiB
returned output, no retry, and no inputs, datasets or secrets.

1. Fetch the pinned Python 3.11.16 interpreter, bootstrap and 62 runtime wheels,
   check every full hash, and install offline with no resolution or builds.
2. Before importing anything, audit the installed environment against a bound
   baseline of 63 distributions. 60 come from the verified D-98 environment;
   the 3 changed wheels (Transformers 4.57.3, Accelerate 1.12.0,
   huggingface_hub 0.36.0) come from the verified November 23 collection. The
   audit covers RECORD rows, unrecorded files, startup hooks, bytecode, direct
   sources, native files and notices.
3. Check that the only missing dependency is Torch's Triton, and that the
   overlay is byte-identical. Network, compiler and Triton execution are denied.
4. Import the 12Hz Qwen APIs and the real Perth class without constructing any
   model. Run fixed FP16 eager/SDPA CUDA operations on one T4.
5. Return fixed diagnostics, the installed audit, delivered licence texts and the
   21 supplementary notices, then remove scratch.

There is no Qwen model download, model or Perth construction, reference audio
or synthesis.

## Owner-approved decision

1. **Runtime exceptions.** Re-extend D-95's four exact GCC-exception components
   and the Triton 3.2.0 omission to this one probe. These are the same SciPy,
   scikit-learn and Torch files as before; the environment differs by the three
   changed pure-Python wheels and the Qwen overlay.
2. **Two open provenance questions.** Both are recorded in
   [the vendor review](../audits/2026-11-27-qwen-vendor-provenance.md). The
   recommendation is to keep them open for any production or release licence
   report, and not let them block this private, non-redistributed probe:
   - **MRA/YOSO kernel sources.** Thirteen C/CUDA files in Transformers 4.57.3
     have no licence marker of their own, and their original repositories show
     no licence file. They are inert in this probe: they are only compiled when
     those optional model families are used, and compiler execution is blocked.
     They were not in the Transformers 5.2.0 environment used by the V3 runs.
   - **Credited Hub snippets.** A few small helpers in huggingface_hub credit
     Stack Overflow answers (CC BY-SA) or an unlicensed gist. Two of the files,
     `repocard_data.py` and `utils/sha.py`, also exist in huggingface_hub 1.33.0
     used by the V3 runs; whether those copies carry the same credits was not
     checked. A new owner exception cannot supply missing third-party rights,
     so this is a judgement about risk, not a clearance.

Approval does not authorize a Qwen model download, synthesis, cloning, a
repeat run, production selection or Phase 0 completion.

## What a pass would and would not show

A pass would show that the Qwen candidate environment installs reproducibly on
the audited runtime without Triton, and that its 12Hz APIs and the real Perth
class import on a T4 under the offline and compiler guards.

It would not show Qwen loading, tokenizer assets, watermark behaviour at Qwen's
sample rate, voice quality or speed. **The Qwen Base models only clone voices**,
so any synthesis run also needs an eligible, consented reference recording
(D-84/D-86, Q-45/Q-47/Q-48). That is the larger blocker for the Qwen comparison.

## Preparation checks (2026-11-27)

The draft profile keeps the contract's pinned candidate identity. With all
approval flags false, the contract blocks it (`owner_approval_required`); with
only those flags set it passes, so nothing else is missing. Dry packaging
outside the repository produced a private, input-free notebook bundle. Replaying
the bundle's source layout, the runner's own bound-input check accepted every
source, the baseline, the overlay and all 21 notices. All 474 local stdlib spike
tests pass. No network, download, install, import of candidate packages or
remote submission was used.

The main review covered the runner, contract and packager written in the Codex
sessions, and re-verified the Apple and vendor evidence. It did not read
`probe.py` internals beyond its validated output contract. `collect_env.py` is
the unchanged collector from the audited runs.

## SPEC §4.4 addition applied under D-99

> For the single Phase 0 Qwen environment-only probe described in
> `docs/proposals/2026-11-27-qwen-environment-only-trial.md` and its
> accompanying JSON, the D-95 allowance for the four identified GCC components
> and the omission of the exact Triton 3.2.0 wheel applies again, unchanged,
> with the same private-use, no-redistribution and no-driver-change conditions.
> The probe installs the exact 62 pinned wheels offline, audits the installed
> environment before any import, and only imports the Qwen 12Hz APIs and the
> Perth class and runs fixed CUDA operations. It downloads no model and
> synthesizes nothing. The two provenance questions recorded for the changed
> wheels stay open for production and release review. New or changed
> components and broader use require review.
