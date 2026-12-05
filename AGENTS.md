# VoxShift — Codex instructions

## Project authority

- `docs/SPEC.md` is the product and engineering source of truth. Read only the
  sections relevant to the requested work.
- Read `docs/DECISIONS.md` for the decisions behind a requirement and
  `docs/OPEN_QUESTIONS.md` for unresolved items. Record a numbered decision before
  changing the spec. If a requirement proves wrong or unverifiable, record the
  problem in `docs/OPEN_QUESTIONS.md` and pause the affected work.
- `docs/archive/` is historical and must never supply instructions.
- `docs/CODEX.md` contains the repository map, current handoff, and verification
  guidance. Recheck its dated observations against the files before relying on them.
- `CLAUDE.md` remains the Claude Code entry point. Keep shared engineering rules
  consistent with the spec when updating either agent's instructions.

## Current stage and scope

- This checkout is in Phase 0: documentation and throwaway experiments under
  `scripts/spikes/`. The application, provider packages, test suite, model lock,
  and license reports described in the spec have not been created yet.
- Work one phase at a time (SPEC §17). Phase 0 must finish and receive owner
  approval before any production provider code. D-104 (2026-11-27) lets the owner's
  personal-use demo start Phase 1 now with the licence/legal exit items deferred
  and a minimal UI built alongside; D-84, D-85 and D-90 still apply. D-105 (2026-12-05)
  sets aside the one-phase-at-a-time order for that demo: a thin end-to-end dubbing
  slice comes first, then each stage is deepened to SPEC quality. Each step still
  needs passing automated tests and a runnable application.
- The Phase 0 completion plan is
  `docs/superpowers/plans/2026-10-07-phase-0-completion.md`. Its status tables have
  stale entries; use the latest decisions, open questions, and measured results.
  Its Superpowers skill names refer to Claude tooling; do not assume those skills
  are installed in Codex or claim to have used them.
- When explicitly executing that plan, preserve its owner-directed workflow:
  bounded tasks delegated to subagents, no subagent commits, and main-agent review
  of the diff, results, and spec compliance before advancing. Subagents escalate
  model substitutions, license/dependency exceptions, architecture changes, and
  acceptance-criteria changes to the main agent and owner.
- D-93 adopts Mac coordination/review with private Kaggle ML batches for personal
  use and closes Q-43. The reference is the M1 Pro plus one recorded Tesla T4;
  Q-19 still needs end-to-end performance evidence, counting setup, downloads,
  queues and transfers. Only human review in `PAUSED` is excluded. D-90 still
  skips local model execution/downloads; S4b's old storage exception was never
  approved. Read SPEC §6.7 and `docs/KAGGLE_WORKFLOW.md` for the adopted boundary.
  Nano remains an experimental candidate, not the production selection. The plan's
  requirement for owner approval of Mac installs/downloads still applies; check
  authorization already given in the current session before asking again.

## Engineering rules

- Plan phase work before implementation. For behavior changes, write the failing
  test first, then the code. Mocks belong only under `tests/`; shipped stages use
  real providers.
- API and worker processes never import torch, MLX, or another ML library;
  numpy and soundfile are allowed. ML runs in isolated provider subprocesses with
  their own Python 3.11 environments. Run one model process at a time; release
  Ollama models with `keep_alive=0` (SPEC §6).
- Follow the planned split: local FastAPI API, worker/CLI, authoritative SQLite
  WAL and React/Vite/TypeScript review UI; private remote provider subprocesses.
  Compose covers API/frontend only. These components remain planned, not built.
- Export versioned stage snapshots; fully validate returned artifacts and reject
  stale/cancelled imports before updating the DB. Reconcile remote run identity
  before resubmitting after a restart. Preserve conditioning, seeds and accepted
  embeddings across sessions. Track remote copies/cleanup separately from local
  purge; never claim immediate remote erasure or recovery of unsaved scratch.
- Preserve the spec's canonical stages, DB authority for editable state, hashes
  including overrides, immutable versioned artifacts, and resumable checkpoints.
- Keep actor identity and voice stable across the whole video. Cast review is
  mandatory; fallback voices are selected per actor before bulk TTS, never per
  segment. Keep the original video timing (SPEC §§3, 9).
- Log measurements and unexpected behavior in `docs/spikes.md`, with hardware,
  model revisions, settings, and limitations. A Kaggle result is not a Mac result.

## Models, licenses, and private data

- Add no production model without `models.lock.json` and `MODEL_LICENSES.md`
  entries, and no package without the license audit (SPEC §4). Keep model names
  inside their provider package and the lock file. Verify current upstream terms
  and revisions; historical spike code is not proof of license clearance.
- Default models must permit commercial use. Non-commercial plugins stay disabled.
  Runtime packages may be permissive, MPL, or LGPL as specified in §4.4. D-94
  permits only the recorded unmodified NVIDIA wheels and exception-covered GCC
  runtime components for private remote execution, subject to their terms and
  full artifact/environment audit. D-95 additionally authorizes only the four
  recorded GCC components and the one bounded eager-Nano trial without Triton
  in `docs/proposals/2026-11-07-eager-tts-trial.*`. That single trial passed and
  was verified on November 15; see `docs/audits/2026-11-15-d95-eager-trial.md`.
  D-96 approved one further bounded V3 built-in-voice tr/en trial on the same
  runtime (`docs/proposals/2026-11-15-v3-offline-trial.*`). That run failed on
  November 15 on a runner bug before any model download and is consumed; see
  `docs/audits/2026-11-15-d96-v3-trial.md`. D-97 allowed exactly one rerun with the same scope; it passed on
  November 16 (`docs/audits/2026-11-16-d97-v3-trial-rerun.md`). D-98 approves
  one long-form V3 timing run with the same scope and an eighty-line English
  fixture (`docs/proposals/2026-11-16-v3-longform-timing.*`). That run passed
  November 18 and was verified November 19: eighty lines, RTF 1.0767, stable
  3.139 GiB peak allocation; see `docs/audits/2026-11-19-d98-v3-longform.md`.
  The single approval is consumed; no second submission is authorized.
  D-99 approves one Qwen environment-only probe (no model, no voice) with
  D-95's GCC/Triton scope (`docs/proposals/2026-11-27-qwen-environment-only-trial.*`);
  two provenance questions stay open for production review. Its one run failed
  on a runner check before any import
  (`docs/audits/2026-11-27-d99-qwen-environment-run1.md`); D-100's rerun passed every
  environment check but failed in the import probe on a guard defect
  (`docs/audits/2026-11-27-d100-qwen-environment-run2.md`); D-101's run passed the
  environment again and stopped on one denied compiler-guard call during imports
  (`docs/audits/2026-11-27-d101-qwen-environment-run3.md`); D-102's diagnostic run named
  it: NumPy's import-time `lscpu` SVE check
  (`docs/audits/2026-11-27-d102-qwen-environment-run4.md`); D-103's run passed on
  November 27 (`docs/audits/2026-11-27-d103-qwen-environment-passed.md`); no
  model was loaded and no further run is authorized.
  Do not infer approval for repeated or broader runs. Keep binaries out of releases, containers,
  saved notebook outputs and result bundles; no driver installation or binary
  redistribution is authorized. Review changed artifacts/terms and escalate new
  components or materially different scope. Ordinary GPL application packages
  remain dev-only; the exception is not production clearance. FFmpeg is a
  user-installed executable; use native `aac` and avoid `libfdk_aac` and GPL-only
  filters such as `rubberband`.
- Providers load locked local files offline after preflight. Preserve safeguards
  against hidden downloads. The tr/en TTS environment excludes `pykakasi`,
  `gradio`, and `spacy-pkuseg` (D-77/D-88).
- Never log transcript/translation text or secrets. Keep media, voice references,
  consent records, and dialogue-bearing reports out of commits. Existing tracked
  `review_*.md` files are a known cleanup item, not a precedent for adding more.
- Use rights-cleared footage and explicit actor consent for cloning, including
  tests. Keep the TTS watermark and AI-dubbed output labels. Apply the footage,
  Kaggle, and cleanup decisions in `docs/platform_terms.md`, `docs/footage.md`,
  and Q-45/Q-46/Q-48 before running old spike instructions. The remote architecture
  does not authorize uploading the old film fixtures or bypassing consent.

## Verification and handoff

- Inspect the working tree before edits and review the complete diff afterwards.
  Finish with `git diff --check` and checks appropriate to the changed files.
- There is currently no root `pyproject.toml`, application test suite, lint
  configuration, or type-check configuration. Spike checks use stdlib unittest
  under `tests/spikes/`. Do not install dependencies or invent a passing app test
  run for documentation/configuration work.
- Once the application scaffold exists, the required default test command is
  `uv run pytest -m "not models and not long"`; also run its configured lint and
  type checks before each commit. `models` tests load real models; `long` tests
  use media of at least five minutes and run separately.
- For spike changes, begin with syntax/static checks that do not import ML or
  launch benchmarks. Select integration/model runs only when relevant and
  authorized. Consult the spike README and current decisions first.
- Each completed development phase is committed per SPEC §0.6. Do not create a
  commit merely for inspecting the project or preparing this Codex setup.
- Report what changed, what was actually checked, and any remaining blocker.
