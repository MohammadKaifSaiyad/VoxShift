# Codex project knowledge and setup

This handoff was updated on 2026-11-27 from the checked-out repository. It is a
navigation aid; `SPEC.md` remains authoritative. Refresh the dated status below
when new work changes it.

## Entry points

| File | Purpose |
| --- | --- |
| `AGENTS.md` at the repository root | Persistent instructions Codex reads for this project |
| `.codex/config.toml` | Project-local Codex settings |
| `CLAUDE.md` | Existing Claude Code instructions |
| `docs/SPEC.md` | Product requirements, architecture, tests, and Phases 0–12 |
| `docs/DECISIONS.md` | Numbered owner decisions and spec change history |
| `docs/OPEN_QUESTIONS.md` | Unresolved choices and blockers |
| `docs/audits/2026-11-01-tts.md` | TTS candidate pins, declared licenses, loader findings and unresolved runtime gates; accompanying JSON is not a production lock |
| `docs/audits/2026-11-02-runtime-terms.md`, `docs/proposals/2026-11-02-runtime-license-policy.md` | Exact runtime-wheel notice review and owner-approved D-94 amendment; policy eligibility only, full audit pending |
| `docs/audits/2026-11-06-tts-environment.md` | Completed private environment collection and local verification; Q-51 records additional bundled-runtime and provenance gaps |
| `docs/audits/2026-11-07-q51-static-comparison.md`, `docs/proposals/2026-11-07-eager-tts-trial.md` | Passed static Torch/OpenMP comparison and D-95-approved exact four-component/eager-Nano trial profile |
| `docs/spikes.md` | Measured results, with the latest Mac rerun dated 2026-10-08 |
| `docs/feasibility.md` | Earlier desk research; reverify upstream claims before adoption |
| `docs/footage.md`, `docs/platform_terms.md` | Footage provenance, consent, and platform-use decisions |
| `docs/superpowers/plans/2026-10-07-phase-0-completion.md` | Existing Phase 0 task plan; some status text predates the latest results |
| `scripts/spikes/*/README.md` | Experiment-specific commands and prerequisites; check later decisions before running |

Paths in this document are relative to the repository root. Files under
`docs/archive/` are historical, never operative instructions.

## Product and planned architecture

VoxShift is a local-first video dubber, with Turkish → English as the acceptance
pair. It preserves video timing and background audio, keeps one consistent voice
per actor, pauses for human cast review, and produces dubbed/original audio tracks,
subtitles, and a validation report. Typical inputs are 60–90 minutes, with a
120-minute default limit. The default pipeline must require no paid API or SaaS
and permit commercial use.

The spec plans a FastAPI API, a separate worker/CLI in `core/dubber/`, SQLite WAL,
and a React/Vite/TypeScript frontend. Providers have isolated Python 3.11
environments and communicate through request/result files and NDJSON events.
Only one model process runs at a time. API and worker have no ML imports. D-93
places ML and session-local Ollama in bounded private Kaggle batches for personal
use; the Mac owns SQLite, review and verified imported artifacts. Compose covers
the local API/frontend. No local model files or execution are required.

Provider candidates include faster-whisper on CUDA, pyannote, Demucs, TranslateGemma through
Ollama, Qwen3 for rewrites, Chatterbox, and a WeSpeaker ONNX QC embedder. Treat these
as spec candidates subject to Phase 0 verification and the license gate. The spec
and model lock, once created, govern exact identities and revisions.

## Current continuation, 2026-11-27

Claude Code resumed the Q-50 environment preparation that Codex left on
November 27. Codex's uncommitted November 16–27 work is committed as found
(`c4ab86b`). The main agent then wrote the two missing pieces and reviewed the
rest:

- `docs/audits/2026-11-27-qwen-vendor-provenance.json`, the companion the
  vendor report already linked to, built from the evidence files. All 18
  retained vendor licences, the 3 Apple bundle notices and the 204
  no-leading-header source reads re-verified. The eight empty members are
  marked "matched" in the evidence file; treat them as unread empty members.
- The future-only draft profile and proposal
  `docs/proposals/2026-11-27-qwen-environment-only-trial.*`. The candidate
  identity is unchanged from November 21; 63-distribution bound baseline;
  21 supplementary notices. All approval flags are false and the contract blocks
  it. With only those flags set it passes, and the packaged bundle's own
  bound-input check accepts it.

All 474 stdlib spike tests pass. No network, download, install, candidate import
or remote submission. The owner approved it the same day as **D-99**: one environment-only T4 session
re-using D-95's four GCC components and Triton omission, with the two provenance
questions (MRA/YOSO kernel origin; credited Hub snippets) left open for
production review and not blocking this private probe. SPEC §4.4 is amended.
That one run was submitted and **failed after 150 s** on the runner's
installed-tree scan, which rejected numpy 1.26.4's wheel-shipped, RECORD-verified
`.pyc`. The install (3.03 GB, all hashes) and installed audit (63 distributions)
passed first; nothing was imported. Fixed locally test-first; the child now
exports fixed error codes; 478 tests pass. D-100's rerun (same day) passed
every environment check (install, audit, 22,534-file tree scan, dependencies)
and failed after 13.2 s in the import probe: the guard raised a non-ImportError
on Transformers' optional `kernels` import. Fixed test-first; failed probes now
return their fixed code; 480 tests pass. D-101's run passed every
environment check again; the import probe (now returning its own report) stopped
on `compiler_execution_attempt`, one denied guarded call after Transformers'
`kernels` check, entry unidentified. The guard now names denied calls (entry,
program, caller modules); 482 tests pass. D-102's diagnostic run named the
denied call: `subprocess.Popen('lscpu')` from NumPy 1.26.4's `numpy.testing` SVE
check (read-only; NumPy catches `OSError`). D-103 approved answering that exact
call as absent (never executed; other denials recorded without aborting) and one
run, which **passed** on November 27 (about 18 min queued, 150 s runner, 0.04 GPU-h):
install, installed audit, dependencies, imports of the Qwen 12Hz APIs and real
Perth class under all guards, FP16 CUDA checks; zero denied calls; no model.
Verified locally by re-running the submitted validators. See
`docs/audits/2026-11-27-d103-qwen-environment-passed.md`. Next for Qwen: a
consented reference and a separately scoped model/inference run. See
`docs/audits/2026-11-27-d101-qwen-environment-run3.md`. See `docs/audits/2026-11-27-d100-qwen-environment-run2.md`. See
`docs/audits/2026-11-27-d99-qwen-environment-run1.md`. Qwen synthesis still needs an eligible consented reference.

## Continuation, 2026-11-24

The [Q-50 CPU collection](audits/2026-11-24-qwen-static-wheels.md) passed once as
private `voxshift-qwen-wheel-audit` version 1 on November 23. The owner's
continuation authorized that prepared operation; its authorization is consumed.
Retrieval finished November 24. All three archive identities, 2,506 members and
2,263 returned JSON/text files (3,002,550 bytes) verified, including 2,258 notice
files and both cleanup receipts. Collector elapsed: 2.406 seconds. No candidate
package install/import, model or voice input. All 437 stdlib spike tests pass.

The immutable pre-submission profile has only its static execution flag true;
run status is in `scripts/spikes/kaggle_qwen_probe/out/`. Do not reuse it to
resubmit. Retrieval exposed API path/pagination/throttling issues and expired
links; an approval-service usage limit interrupted work overnight. Calendar
submission-to-retrieval was 19h10m17.902s, not compute time or Q-19 acceptance.
Source/privacy/current version matched before and after transfer. The API's
inconsistent `lastRunTime` is not used for timing.

Main notice review found Apache/MIT/BSD declarations plus three MobileViT-family
references to Apple's original terms. Twenty-five supplementary public source
texts matched wheel member hashes. Exact original/vendor notice mapping remains
open; see `scripts/spikes/kaggle_qwen_probe/out/run1-notice-review.json` and the report. Next finish that mapping
and the concrete environment coordinator/installed-audit path before requesting
the Qwen-specific four-GCC/Triton decision. The 62-wheel environment annex and
`probe.py` remain disabled; do not treat collected evidence as blanket clearance.
No policy/SPEC change or Qwen model execution occurred. Cloning still requires
its own scope and eligible consent.

## Q-50 source follow-up, 2026-11-20

Q-50 source preparation is reviewed and model-free checks pass. The Qwen overlay
now emits a standalone pinned-catalog helper and requires complete snapshot
validation before model/processor/core/embedded-tokenizer loads. Public overrides
that replace config or weights are rejected; the internal Transformers config
handoff is preserved. The real-Perth wrapper requests unrounded detection and
rejects malformed, non-finite or silent floating-point mono audio. Modified
upstream files retain their notices and carry modification headers. Raw upstream
generation/decode remains callable and unwatermarked; only the wrapper is the
intended experiment-output entry point. See the boundary and limitations in
`scripts/spikes/tts_qualification/README.md`.

All **375 stdlib spike tests** pass, including 38 Qwen tests. Main-agent review
covered the generated source diff, synthetic snapshot/loader checks, real-Perth
test doubles, dry generation and preserved V3/pinned-source/result identities.
There was no real Qwen/Perth execution, dependency install or model download.
The [runtime preparation](audits/2026-11-20-qwen-runtime-preparation.md) records
a 62-package metadata projection with three changed/added packages and explicit
Perth dependencies; it is not a resolved lock or an installed audit.

Next prepare the complete source/metadata-pinned Qwen artifact-audit/probe scope
and its bounded approval proposal. Any trial-specific GCC/Triton exception needs
a fresh owner decision. After approval, full byte/native/installed/probe checks
must pass before a model download or inference. No Qwen run is authorized yet.
Cloning additionally needs an eligible consented reference. Q-50, watermark
acceptance, formal voice quality and Phase 0 remain open; SPEC is unchanged.

## Completed D-98 continuation, 2026-11-19

Claude Code completed D-96/D-97 and recorded the owner's positive informal
listening review. D-98 approved the eighty-line built-in-voice V3 timing run;
Codex resumed its unfinished runner/tests. Main-agent review corrected the
generation wall-time deadline, explicit unrounded Perth reporting, silent PCM16
checks and the output allowance for the final launcher receipt. All 364 local
stdlib spike tests pass. No runtime/model/fixture/profile pin changed.

The single D-98 run passed November 18 and was verified November 19: all
80 built-in-voice English lines, 183.6 s audio in 197.676 s generation (RTF
1.0767), stable 3.139 GiB peak CUDA allocation, 80 finite raw Perth readings
(0.984459–1.0), zero guard attempts and successful scratch cleanup. The runner
took 548.717 s; queue/launch wait was 48m24s–48m55s. Next-day retrieval adds a
separate handoff gap, so calendar submission-to-retrieval was 14h32m17s. This is
not Q-19 acceptance. All returned hashes/notices and seven sample WAVs were
verified. See `docs/audits/2026-11-19-d98-v3-longform.md` and
`scripts/spikes/kaggle_v3_longform/out/run1-verification.json`.

D-98 is consumed; do not repeat it. Next work is formal/consented voice quality,
Qwen's separate runtime/offline/watermark qualification (Q-50), remaining model
comparisons and whole-pipeline timing (Q-19). No production model is selected;
eligible golden inputs, locks/license reports and Phase 0 exit remain open.
The seven new samples await listening; the owner's positive D-97 review applies
to that earlier six-clip set. No application/provider scaffold exists yet.

## Earlier observations, through 2026-11-16

- Phase 0 is unfinished. The checkout contains documentation and the S1,
  S3/S3b/S3c/S3d Kaggle experiments plus the S4a Mac experiment. No app is runnable
  from this checkout.
- The planned `apps/`, `core/`, `providers/`, application tests, root `pyproject.toml`, and
  `package.json` are absent. `models.lock.json`, `MODEL_LICENSES.md`, `NOTICE`,
  `THIRD_PARTY_LICENSES.md`, `config/defaults.yaml`, and `golden/manifest.json` are
  also absent. Do not describe the spec's proposed tree as an implemented layout.
- No repository-local `.claude/` settings/hooks, `.mcp.json`, or pre-existing
  Codex configuration was found. `CLAUDE.md` is the existing agent entry point;
  the Phase 0 plan also contains Claude Superpowers references.
- The reference-machine record is an M1 Pro with 16 GB RAM. Tool versions and
  free-space figures in the old plan and spike log are historical observations;
  check the live environment before executing experiments.
- The 2026-10-08 clean S4a rerun measured TTS RTF **5.45 CPU / 6.47 MPS**. Its
  assumptions project roughly **390 minutes of TTS alone** for a 90-minute film,
  exceeding the **270-minute whole-pipeline budget**. MPS memory also grew beyond
  physical RAM. These are experiment results and estimates, not release validation.
- D-93 closes Q-43: the owner adopted Mac review/coordination plus private Kaggle
  ML batches, with a one-T4 remote reference. Q-19 now asks whether that combined
  setup meets 270 minutes for a 90-minute video, including setup, model downloads,
  queues and transfers; exclude only human review in `PAUSED`. Full speed/quality
  remains unverified. Do not repeat the completed S4a rerun or adopt another TTS
  merely to evade the remaining performance requirement.
- D-89 initially directed investigation of faster TTS on the Mac. S4b's offline
  Nano/Turbo benchmark and 18 stdlib checks are prepared under
  `scripts/spikes/mac_s4b/` and `tests/spikes/`. No new model has been run or
  adopted. The initial free-space check was below the plan's 25 GiB download
  threshold, and the existing environment cannot load Nano. See `spikes.md` for
  the source/weight pins, prerequisites, and remaining gates.
- D-90 supersedes that immediate local experiment: the owner asked to skip local
  model execution and assess Kaggle for testing and the personal working project.
  The local Nano download/storage exception was not approved. Read
  `KAGGLE_WORKFLOW.md` for the now-adopted D-93 workflow and recorded platform
  limits. Production model choice and implementation remain unfinished.
- D-91's first private Kaggle smoke test passed: Nano on Tesla T4 produced
  7.08 s audio in 2.129 s after warm-up (RTF 0.3007), with 209.1 s whole-run
  elapsed, three watermark scores of 1.0, no inference network attempts, and a
  verified returned bundle. The runner is in `scripts/spikes/kaggle_smoke/`;
  run 1 results are under its `out/run1/voxshift-smoke/`. Thirty stdlib spike
  checks passed at that milestone. This is remote compute/transfer evidence;
  full dubbing remains unfinished, while D-93 now settles the execution/reference.
- D-92's saved-checkpoint experiment passed across two private Kaggle notebooks:
  six clips generated, then all six reused unchanged and six more generated.
  Total 34.16 s audio, 9.803 s timed generation; both scripts together took
  242.56 s excluding queues/transfers. All twelve raw watermark scores were 1.0,
  inference network attempts zero, and local bundle/WAV checks passed. Code is
  in `scripts/spikes/kaggle_batch/`; its `out/run1-start/` and `out/run1-resume/`
  contain audit/result evidence. Fifty-six stdlib spike checks pass. This is a
  controlled saved-session resume, not crash recovery or a voice-drift test.
  The owner adopted the Q-43 amendment under D-93; SPEC §6.7 now defines the
  production boundary, but the application/provider implementation awaits Phase 0.
- S4a's recorded weights and installed loader explicitly use multilingual V2,
  not V3. Treat its timing as a V2 baseline; package version 0.1.7 alone does not
  identify a Chatterbox model or a Nano-capable source tree.
- The 2026-11-01 TTS audit records six candidate identities and upstream artifact
  metadata without downloading weights or running models. Chatterbox cards
  declare MIT and Qwen Base cards Apache-2.0; runtime clearance is unfinished.
  The 2026-11-02 terms review records exact wheel notices, distinguishing delivered
  NVIDIA notices from web/metadata claims and GCC-exception-covered `libgfortran`
  from ordinary GPL. It did not download executable/library payloads or install
  packages. D-94 records the owner's 2026-11-03 approval of the narrow Q-49
  amendment, now applied to SPEC §4.4. Q-49 is closed. The November 6 private
  environment audit completed in 154.068 s: 94 original artifacts verified,
  96 installed distributions, 25,785 verified RECORD entries and 186 notice
  entries checked locally. All 14 D-94 artifacts and 17 earlier notice hashes
  match. Version 1's NVML lookup failure was fixed by preserving the host driver
  library path; 95 stdlib spike tests pass. No inference or standalone model
  downloads occurred. Results and limitations are in the November 6 report.
  The November 7 CPU-only static audit linked Torch's OpenMP library to the
  original CentOS runtime through matching build ID, executable sections and
  constants, while retaining the full-byte differences. D-95 records the owner's
  November 10 approval of the exact four-component/eager-Nano trial and the
  experimental Triton omission; SPEC §4.4 is amended. Do not ask for that scope
  approval again. Q-51’s bounded experimental qualification is now closed.
  The runner under `scripts/spikes/kaggle_eager_trial/` pins Python setup, all
  93 runtime artifacts and nine model files; the import/CUDA probe precedes model
  downloads. Version 1 completed on November 11; results were retrieved and
  verified on November 15. The audit verified 93 original artifacts, 95 installed
  distributions, 25,459 RECORD entries, 319 native files and 186 delivered plus
  six supplemental notice entries. Nano without Triton produced 7.08 s audio in
  2.4141 s (RTF 0.34098), with three baseline Perth results, zero hidden network/
  compiler attempts and successful scratch cleanup receipts. Remote elapsed was
  258.537 s; queue/launch/transfers were not fully timed, and the retrieval gap
  is not compute time. See `docs/audits/2026-11-15-d95-eager-trial.md`.
  This consumes the one approved D-95 trial; do not silently resubmit or apply
  its exception to broader tests. Next work is V3/Qwen offline/dependency
  qualification and preparing the next concrete test scope, while Q-18/Q-19,
  eligible footage/consent, selected-model locks and Phase 0 exit remain open.
  All 151 local stdlib tests pass. Run 1 used the reviewed 150-test snapshot;
  a subsequent extraction-resource callback has one additional regression and
  is explicitly not part of that remote snapshot. Receipts preserve both hashes.
  This does not select a production model, approve redistribution or finish
  Phase 0. See `docs/proposals/2026-11-07-eager-tts-trial.md` and the trial PLAN.
  Q-50 tracks Qwen's watermark, excluded dependencies, offline loading and T4
  qualification. V3 also needs a tested local-only tokenizer path. On
  November 15 both model-free source overlays were prepared and main-agent
  reviewed under `scripts/spikes/tts_qualification/` (`v3_overlay.py`,
  `qwen_overlay.py`, pinned upstream sources and `PLAN.md`); the Qwen overlay
  also emits a fail-closed real-Perth wrapper, tested against doubles only.
  All 192 local stdlib spike tests pass. Nothing was installed, downloaded, run or submitted,
  and both receipts record `qualified_runtime: false`. Qwen's Perth wrapper is
  unverified at runtime and its dependency set is unaudited; the remaining gates
  are listed in Q-18 and Q-50. D-96 records the owner's November 15 approval of
  one V3-only built-in-voice trial (`docs/proposals/2026-11-15-v3-offline-trial.*`,
  SPEC §4.4 amended; Q-52 closed). Its runner is prepared and main-agent reviewed under
  `scripts/spikes/kaggle_v3_trial/` (adapted from the D-95 runner; Turkish
  fixture hash pinned in the profile; 267 local stdlib spike tests pass; a
  packaging dry run outside the repo succeeded). Run 1 was submitted November 15 and FAILED after 174 s
  with `overlay_audit_unexpected_difference`, before any ML import or model
  download: the runner's audit comparison rejected a path recorded by twelve
  NVIDIA wheels. It queued about 102 minutes. The comparison is fixed locally
  with a regression test (268 tests pass) but not rerun. D-97 (November 16) approved exactly one rerun with the
  same scope; it PASSED in 286 s and was locally verified: V3 loaded offline
  through the overlay without Triton, six built-in-voice en/tr clips, RTF 1.03,
  peak 3.14 GiB, all six Perth scores 1.0, zero guard hits. The owner listened to
  the six clips on November 16 and judged them good (informal); watermark
  acceptance, cloning and long-form timing stay open. D-98 (November 16) approves one
  long-form V3 timing run (`docs/proposals/2026-11-16-v3-longform-timing.*`,
  SPEC §4.4 amended, Q-53 closed): eighty self-authored English lines, built-in
  voice, same runtime and limits. Its runner is in preparation under
  `scripts/spikes/kaggle_v3_longform/`; one run only, after review and preflight. Both approved runs are consumed. See
  `docs/audits/2026-11-16-d97-v3-trial-rerun.md`. See
  `docs/audits/2026-11-15-d96-v3-trial.md`. Model
  benchmarks follow the environment audit and remaining inference/input gates;
  the candidate JSON does not itself authorize a model launch.
- Other open questions cover the audio-event tagger and singing (Q-17/Q-24),
  exact Chatterbox model versions (Q-18), consent and bank voices for golden
  clips (Q-45), cleanup of earlier material (Q-46), and voice-contributor law
  (Q-47), and remote-eligible golden inputs (Q-48). Read the question text before
  affected work. Architecture adoption did not authorize old film uploads.

## Lessons to preserve

- Demucs is the only separator candidate in the current spec. The mixing fallback
  is `speech_mask_ducked_original`, not TIGER or Bandit (D-75).
- TranslateGemma translates; the instruct model shortens. Use the model's native
  prompt adapter rather than assuming every model accepts chat-style instructions
  or keyed JSON (D-71). Timing on the short-film spikes still misses acceptance
  criteria; those experiments are not a completed pipeline.
- `cfg_weight=0.5` is the chosen default; `0` lengthened clips in the experiments.
  Keep voice settings per actor. See SPEC §5 and D-63.
- Turkish blacklist matching must handle `İ→i` and `I→ı` before case conversion;
  plain Python `.lower()` failed to match the phantom line in S3d.
- TTS can trigger an undeclared Chinese segmentation download through
  `spacy_pkuseg` even for tr/en. Preserve offline enforcement and the dependency
  exclusions in D-77/D-88.
- S4a's clean rerun uses the built-in voice. The older `all`/`ref` experiment path
  and historical film-cloning commands need review against D-84 and Q-46.
- Some dialogue-bearing review files are already tracked. D-78 calls for cleanup;
  this setup does not perform that cleanup, delete media, or rewrite git history.
- Reconcile remote run identity before resubmitting; a missing live heartbeat is
  not proof a notebook stopped. Keep editable state in the local DB, reject stale
  imports after edits, preserve voice state, and expose remote cleanup separately
  from local purge. A saved-output pause does not prove recovery of unsaved work.

## Verification by task

For documentation and agent setup, review references, validate configuration
syntax, and run `git diff --check`. No application tests exist yet. S4b has
model-free checks runnable with
`python3 -S -m unittest discover -s tests/spikes -p 'test_mac_s4b.py' -v`.

For edits to the existing Python spikes, use a syntax check without importing
their modules or launching their entry points. For example, from the root:

```bash
python3 -c 'import ast; from pathlib import Path; p = Path("scripts/spikes/mac_s4/run_s4a.py"); ast.parse(p.read_text(), filename=str(p)); print("Syntax OK")'
bash -n scripts/spikes/kaggle_s3d/push.sh scripts/spikes/kaggle_s3d/fetch.sh
```

These checks do not validate model behavior. Read the relevant README, decisions,
and consent requirements before a real experiment; use a new output directory
and preserve the previous evidence. Follow the existing plan's Mac
install/download approval requirement with any authorization already given in
the current session.

After the application scaffold and tooling exist, SPEC §16 requires:

```bash
uv run pytest -m "not models and not long"
```

Also run the lint/type commands actually configured by that scaffold. Real-model
and long-media checks are separate. Do not invent npm, lint, or type-check commands
before their manifests and configuration exist.

## Codex configuration

The repository's `.codex/config.toml` enables `web_search = "live"` to support
current model-card, revision, and license research. Verify licensing with primary
upstream sources when locking a model or introducing a dependency.

Model selection, reasoning effort, approvals, sandbox permissions, credentials,
and MCP connections inherit the user's or managed environment's settings. No
Claude permission allowlist, hook, or Superpowers plugin is assumed to have a
Codex equivalent installed here.

Codex reads `AGENTS.md` when building project instructions. Project-local config
loads for trusted projects, subject to higher-priority managed requirements and
runtime overrides. Start a new Codex chat/session in this repository after setup
so both files are discovered; an already-running chat may retain its startup
configuration. Keep secrets and machine-specific paths out of this shared config.

Format and discovery behavior were checked against the official
[AGENTS.md guide](https://learn.chatgpt.com/docs/agent-configuration/agents-md),
[configuration basics](https://learn.chatgpt.com/docs/config-file/config-basic),
and [configuration reference](https://learn.chatgpt.com/docs/config-file/config-reference).
