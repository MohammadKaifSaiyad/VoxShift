# Q-50: Qwen runtime preparation — 2026-11-20

**Status: source and metadata preparation only.** This is a candidate dependency
map, not a resolved lock, installed-environment audit, license clearance or run
approval. No model, wheel or other runtime binary was downloaded; no target
package was imported, installed or executed. No remote submission occurred.

## Evidence and scope

- Qwen source: `QwenLM/Qwen3-TTS` at
  `022e286b98fbec7e1e916cb940cdf532cd9f488e`, package version 0.1.1; the checked-in
  source manifest and 12Hz-only overlay are under
  `scripts/spikes/tts_qualification/`.
- Models remain the two pinned **12Hz Base** candidates: 0.6B at
  `5d83992436eae1d760afd27aff78a71d676296fc` and 1.7B at
  `fd4b254389122332181a7c3db7f27e918eec64e3`. Neither is selected for production.
  Each snapshot's embedded speech tokenizer is covered by `model-files.json`;
  no additional standalone tokenizer download is proposed.
- Baseline: the exact 93 runtime artifacts in the D-95 proposal and the D-98
  installed-environment receipt, which describe the completed Chatterbox
  experiment, not an installed Qwen environment. The latter's SHA-256 is
  `f13c14b483570ee86e22a6ea34f3dc98dc02b07bb04adb9aa46cb76c41559f6d`.
- Public PyPI version JSON and text-only wheel `METADATA` sidecars were read on
  November 20. The [companion JSON](2026-11-20-qwen-runtime-preparation.json)
  records their exact URLs, response hashes, wheel identities, requirements,
  candidate package list and local evidence hashes. Wheel hashes are published
  identifiers; their bytes were **not** downloaded or independently rehashed.

## Concrete candidate differences

Upstream's `pyproject.toml` pins Transformers and Accelerate, while most other
dependencies are unbounded. Keep a separate Qwen environment; changing the
audited Chatterbox environment in place is not proposed.

| Package | D-95/D-98 version | Candidate | Reason |
| --- | --- | --- | --- |
| transformers | 5.2.0 | **4.57.3** | Exact upstream Qwen requirement |
| accelerate | Absent | **1.12.0** | Exact upstream Qwen requirement |
| huggingface-hub | 1.33.0 | **0.36.0** | Proposed compatible pin; Transformers requires `>=0.34.0,<1.0` |
| tokenizers | 0.22.2 | 0.22.2 | Within Transformers' `>=0.22.0,<=0.23.0` constraint |
| torch / torchaudio | 2.6.0 / 2.6.0 | 2.6.0 / 2.6.0 | Reuse candidate only; Accelerate requires Torch `>=2.0.0`, torchaudio pins 2.6.0 |
| safetensors | 0.5.3 | 0.5.3 | Satisfies both packages' `>=0.4.3` constraint |

These constraints are observed in the exact-version metadata for
[Transformers](https://pypi.org/pypi/transformers/4.57.3/json),
[Accelerate](https://pypi.org/pypi/accelerate/1.12.0/json), and
[Hugging Face Hub](https://pypi.org/pypi/huggingface-hub/0.36.0/json).
All three candidate wheels are pure Python and advertise Python 3.11 support
through their `Requires-Python` bounds. Their Apache license declarations remain
metadata observations; complete wheel contents/notices still require review.

Explicit inference/Perth roots are `transformers==4.57.3`,
`accelerate==1.12.0`, `torch==2.6.0`, `torchaudio==2.6.0`,
`librosa==0.11.0`, `soundfile==0.14.0`, `einops==0.8.2`,
`resemble-perth==1.0.1`, `numpy==1.26.4`, `scipy==1.17.1`,
`pyyaml==6.0.3`, and `setuptools==80.10.2`. Transitive pins are in the JSON.
Setuptools is a runtime requirement here because Perth imports `pkg_resources`.

Traversing the examined requirements with Linux x86_64 / CPython 3.11.16 markers
and no extras produces **62 candidate distributions**: 59 identical baseline
wheel identities, two replacements and one addition. Thirty-two baseline
packages fall outside this projection. No declared version conflicts were found
among the 62. This calculation used existing pip-vendored `packaging` to inspect
metadata; it did not run a resolver or import the candidate packages.
Linux kernel release/version are unknown and stored as empty target placeholders,
not copied from this Mac. No examined active or inactive requirement marker uses
either field. This does not establish the future host's glibc or driver versions.

**One declared requirement remains missing: `torch==2.6.0` requires
`triton==3.2.0` on this target.** The count deliberately reports that gap; it is
not a complete install plan. An eager-only experiment would need a fresh,
explicitly approved omission, retaining the upstream metadata and recording the
conflict. Installing Triton instead would introduce an unreviewed payload, not
resolve the project-policy question automatically.

The 62 count excludes the source overlay and bootstrap interpreter/pip artifacts.
Dynamic imports, interpreter compatibility, optional-backend detection and wheel
contents have not been validated in a Qwen environment. In particular, passing
declared version bounds does not demonstrate that Qwen works with Torch 2.6.0.

## What may be excluded, and what must remain

The reviewed scope is 12Hz Base synthesis plus real Perth. The source overlay
excludes the Gradio demo/CLI, 25Hz implementation, SoX and `onnxruntime` paths;
do not install the original upstream package with unrestricted dependencies.
This does not authorize SoX or a runtime-license exception. The planned QC
embedder's ONNX Runtime remains a separate, unqualified pipeline requirement.

The metadata projection also drops Chatterbox-specific `s3tokenizer`,
`diffusers`, `conformer`, `pyloudnorm`, `omegaconf`, ANTLR, ONNX and their
now-unneeded development/CLI dependencies. The exact 32 names are in the JSON.
This is a graph projection, not evidence that every removed package is safe to
omit from every possible Qwen/Transformers API.

Keep `hf-xet==1.8.0`: Hub 0.36.0 declares it on x86_64 even when the experiment
will be offline. Keep librosa's declared numerical dependencies, including
Numba/llvmlite, SciPy, scikit-learn and soxr. A disabled download feature is not
permission to delete package requirements. The existing `pykakasi`, `gradio`
and `spacy-pkuseg` exclusions remain mandatory.

### Perth's undeclared runtime requirements

The existing local cache's 19 Python source files and distribution METADATA
match the D-98 audit hashes. Only source/text was read. Distribution version
1.0.1 has **no `Requires-Dist` entries**; `perth.__version__` misleadingly says
1.0.0. Use distribution metadata and hashes for identity.

The actual `PerthImplicitWatermarker` import/load path requires:

| Requirement | Observed source use |
| --- | --- |
| torch | Model, encoder/decoder, tensors and checkpoint loading |
| torchaudio | `Spectrogram`, `InverseSpectrogram`, `TimeStretch` in the audio processor |
| numpy / librosa | Arrays and resampling in the real watermarker |
| scipy | `scipy.signal.butter` and `filtfilt` imported by its utility module |
| PyYAML | Checkpoint configuration through `yaml.FullLoader` |
| setuptools / pkg_resources | Locate the packaged `pretrained` directory |

Removing Qwen's 25Hz path therefore **does not remove torchaudio** from a
watermarked environment. Perth's unrelated CLI/general utility paths also
reference matplotlib, pyrubberband and pydub; they are not reached by the
inspected real-watermarker import graph and are not proposed roots. Do not use
those APIs to justify pulling in a prohibited Rubber Band dependency.

The wheel already contains a 32 kHz implicit watermark model. D-98 verified
these packaged identities; this investigation did not read or copy the weights:

| Packaged file | Bytes | SHA-256 |
| --- | ---: | --- |
| `implicit/hparams.yaml` | 257 | `c66e8f8ce5b09d100e719843a064d37a97c5aec13510824343bf4e096b3184db` |
| `implicit/id.txt` | 22 | `f4129d0cce1fcd76a01c778dd46aeecc84130e38d83c98402abf2e1b9c49770d` |
| `implicit/perth_net_250000.pth.tar` | 37,429,684 | `a15bce457ebc53ce5e6c9c3f11df78cf7ee2bf9cdab0a798902135b4c4027670` |

Preserve the MIT notice and separately account for these model bytes in a future
artifact/preflight audit; no separate unpinned Perth checkpoint download is
needed. Default loading selects the latest matching checkpoint in its directory,
so the approved directory must contain only the reviewed files. Never substitute
`DummyWatermarker` or accept Perth's `None` fallback after an import failure.
The detector defaults to rounding; a raw value requires `round=False`. Real
sample-rate conversion, output length/finite values and detection behavior still
need a model run. No acceptance threshold or post-mix robustness is established.

## Gates before a future T4 experiment

1. **Make the environment proposal concrete.** Fix the overlay/manifest hashes,
   target interpreter, bootstrap and candidate artifact set using the available
   source/metadata identities. Reconcile the 62-package projection, declared
   omissions and any newly discovered imports. Name the required byte, native,
   notice and installed-environment checks as acceptance gates, including the
   thirteen NVIDIA wheels, NumPy runtime libraries and the four SciPy/
   scikit-learn/Torch GCC components. These remote checks need not have run to
   prepare their bounded approval request. Previous evidence can support
   comparison; D-94 eligibility and the consumed D-95–D-98 trials do not approve
   this Qwen workload or its Triton omission. Retain notices, no driver changes,
   and no binary redistribution.
2. **Obtain approval for a bounded run.** The proposal must name the models and
   trial count, one visible T4, download/time/output caps, private notebook,
   source changes, any repeated license/dependency exceptions, input rights and
   cleanup. It may authorize an artifact-audit/environment/probe stage with
   model download and inference conditional on those gates passing; it must not
   describe the proposed environment as already audited. D-95–D-98 are consumed;
   no Qwen-specific run allowance is recorded. No remote build, probe or
   inference is authorized by this report.
3. **Pass the model-free remote probe first.** After approval and an artifact/
   installed-environment audit, check Linux x86_64, CPython 3.11, T4 identity and
   CUDA capability; import the exact overlay, Transformers/Accelerate,
   tokenizer/processor classes and real Perth dependencies. Exercise CUDA FP16
   operations before downloading Qwen weights. Record omissions unchanged in
   dependency metadata. Deny network and external compiler/Triton execution;
   no `torch.compile`, hub kernels, FlashAttention2 or hidden downloads.
   Newly found components, unapproved terms or unexpected dependency failures
   stop the affected work before Qwen model download/inference and require
   review; they are not silently accepted by the conditional approval.
4. **Then test pinned local loads and real watermarking.** T4 preparation calls
   for FP16 with explicitly selected SDPA/eager attention, as recorded in the
   [TTS audit](2026-11-01-tts.md); BF16/FlashAttention2 examples are not a proven
   T4 recipe. Prove complete `AutoProcessor`/`AutoFeatureExtractor` assets under
   network denial, use the preflight-bound loader and watermarked experiment
   wrapper, and run models sequentially in isolated provider processes. Record
   actual settings, peak memory, raw/marked duration, sample rate, timing and
   unrounded Perth values. Test the 32 kHz watermark conversion against Qwen's
   actual output; malformed/non-finite outputs fail closed. Do not call raw
   generation/decode APIs an accepted experiment path.
5. **Supply a consented reference before cloning.** No eligible reference has
   been identified in this task. Base cloning needs one; `x_vector_only_mode`
   removes the reference transcript requirement, not consent. D-84/D-86 require
   project-specific written cloning and Kaggle-processing consent kept outside
   git. Do not upload the old film fixtures or replace Base with CustomVoice/
   VoiceDesign to bypass this gate. Q-45/Q-47/Q-48 remain open, as does Turkish
   reference-to-English quality and the full bake-off.

The next useful work is a reviewable environment/rights/probe proposal based on
this candidate map. Q-50 and Phase 0 remain open; there is no Qwen performance,
quality, watermark, end-to-end budget or production-selection result yet.

### Remaining preparation and later acceptance checks

Before requesting approval, supply interpreter/bootstrap identities, a final
generated overlay identity, a reconciled candidate artifact manifest, selected
model/reference identities and aggregate download sizes, time/output limits,
trial count, fixture, notebook/result paths and cleanup behavior. Name the
trial-limited GCC components and Triton omission for a fresh owner decision.
Cloning scope also needs an eligible written reference consent. The proposal
must specify fail-closed audit/probe checks and which later steps depend on them.

After that explicitly scoped approval, independently hash the three complete
changed/added wheels against the published pins, inspect their contents/notices,
review retained native components in Qwen scope, and perform the dependency/
installed-environment and model-free import/CUDA checks. Current full-wheel
hashes come from PyPI JSON; only the JSON and METADATA response bytes were
rehashed. The 62-package projection cannot establish import/ABI compatibility,
and its missing Triton remains unauthorized. These checks gate Qwen model
download/inference; they are not circular prerequisites to requesting permission
to perform the checks themselves. Real model/watermark qualification then follows
only within its approved scope.
