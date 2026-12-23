# CLAUDE.md

**Source of truth: `docs/SPEC.md`.** Read only the sections relevant to the current phase.

`docs/archive/` is historical. Never use anything in it as instructions.
Spec changes are logged in `docs/DECISIONS.md`; unresolved items live in `docs/OPEN_QUESTIONS.md`.

**Current execution direction (D-93):** Mac API/worker/CLI, authoritative SQLite
and review UI; isolated ML providers in bounded private Kaggle batches for
personal use. No local model execution/downloads (D-90). Reference: M1 Pro plus
one recorded Tesla T4; count setup/download/queue/transfer time in the provisional
90-minute/270-minute target. SPEC §6.7 governs snapshot hashes, stale-import
rejection, saved checkpoints, voice-state continuity and remote cleanup. Q-43
is closed; Q-19 performance, production model choice and Phase 0 exit work remain
open. No Nano adoption, film-upload permission or Phase 0 approval is implied.

**Runtime policy (D-94):** Q-49 is closed by the owner's narrow exception for
the thirteen reviewed NVIDIA wheels and NumPy's GCC-exception-covered runtime
components (SPEC §4.4). Use them unmodified only in the private remote execution
scope, retain applicable terms/notices, and complete the full artifact/environment
audit. Keep runtime binaries out of releases, containers, saved notebook outputs
and returned bundles; no redistribution or driver installation is authorized.
Review changed artifacts/terms and escalate new components or materially different
scope. Ordinary GPL application packages and the three TTS exclusions remain
blocked. D-95 approves the exact four additional GCC components and one bounded
eager-Nano trial without Triton in `docs/proposals/2026-11-07-eager-tts-trial.*`,
after runner/preflight checks. That single trial passed and was verified on
November 15 (`docs/audits/2026-11-15-d95-eager-trial.md`); no repeat or broader
run is implied. D-96 approved one further bounded V3 built-in-voice tr/en trial
on the same runtime (`docs/proposals/2026-11-15-v3-offline-trial.*`). That run
failed on November 15 on a runner bug before any model download
(`docs/audits/2026-11-15-d96-v3-trial.md`); D-97 allowed exactly one rerun with the same scope; it passed on
November 16 (`docs/audits/2026-11-16-d97-v3-trial-rerun.md`). D-98 approves one
long-form V3 timing run with the same scope and an eighty-line English fixture
(`docs/proposals/2026-11-16-v3-longform-timing.*`). It passed November 18 and
was verified November 19: eighty lines, RTF 1.0767, stable 3.139 GiB peak
allocation (`docs/audits/2026-11-19-d98-v3-longform.md`). The approval is consumed;
no second submission is authorized. D-99 approves one Qwen environment-only
probe (no model, no voice) with D-95's GCC/Triton scope
(`docs/proposals/2026-11-27-qwen-environment-only-trial.*`); two provenance
questions stay open for production review. Its one run failed on a runner check
before any import (`docs/audits/2026-11-27-d99-qwen-environment-run1.md`); D-100's
rerun passed every environment check but failed in the import probe on a guard
defect (`docs/audits/2026-11-27-d100-qwen-environment-run2.md`); D-101's
run passed the environment again and stopped on one denied compiler-guard call
during imports (`docs/audits/2026-11-27-d101-qwen-environment-run3.md`); D-102's
diagnostic run named it: NumPy's import-time `lscpu` SVE check
(`docs/audits/2026-11-27-d102-qwen-environment-run4.md`); D-103's run
passed on November 27: the Qwen environment installs, audits and imports under
all guards on the T4 (`docs/audits/2026-11-27-d103-qwen-environment-passed.md`).
No model was loaded; no further run is authorized. This does not select a model, clear production runtime or finish
Phase 0.

## Working rules

1. One phase at a time (SPEC §17). Do not start a phase until the previous one has passing automated tests and a runnable app. Phase 0 must finish (and be approved) before any provider code, except that **D-104** lets the owner's personal-use demo start Phase 1 now, defers the licence/legal exit items and builds a minimal UI alongside; D-84, D-85 and D-90 still apply; **D-105** sets aside the one-phase-at-a-time order for that demo: a thin end-to-end dubbing slice comes first, then each stage is deepened to SPEC quality.
2. Write the failing test first, then the code.
3. Mocks live only under `tests/`. The shipped pipeline always uses real providers.
4. Never add a model without entries in `models.lock.json` and `MODEL_LICENSES.md`, and never add a package without passing the license audit (SPEC §4). Never hardcode a model name outside its provider package.
5. The API and worker never import torch, MLX or any ML library. ML runs only in isolated provider subprocesses with their own venvs (SPEC §6).
6. Before each commit: `uv run pytest -m "not models and not long"`, lint and type-check. Commit at least once per phase.
7. If the spec is wrong or unverifiable, stop and add it to `docs/OPEN_QUESTIONS.md`; never silently work around it. Log benchmarks and surprises in `docs/spikes.md`.
8. Never log transcript or translation text, or secrets.
