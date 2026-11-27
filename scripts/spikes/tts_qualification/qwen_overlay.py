"""Phase 0 throwaway helper: Qwen3-TTS 12Hz source overlay and snapshot preflight.

Stdlib only. Imports no ML library, runs no model and touches no network.

``prepare_overlay`` builds a ``qwen_tts`` package subset from the pinned upstream
source by anchored text replacements. ``preflight_snapshot`` checks a local model
snapshot against the pinned file catalog.

It emits standalone stdlib snapshot guards and ``qwen_tts/voxshift_watermark.py``,
the intended experiment entry point for watermarked voice-clone output. Raw
upstream generation APIs remain callable; they do not apply this watermark.

This is not a qualified runtime. The wrapper has never run against real Perth or
a real model, so the receipt still records ``watermark_integrated: false`` and
``watermark_runtime_verified: false``. No watermark is faked anywhere.
"""
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE / 'upstream' / 'qwen'
SOURCE_ROOT = UPSTREAM / 'source'
SOURCES_MANIFEST = UPSTREAM / 'sources.json'
MODEL_FILES_MANIFEST = UPSTREAM / 'model-files.json'

SOURCE_REPOSITORY = 'QwenLM/Qwen3-TTS'
SOURCE_REVISION = '022e286b98fbec7e1e916cb940cdf532cd9f488e'

# Pinned here as well as in sources.json, so a re-hashed manifest cannot pass.
SOURCE_SHA256 = {
    'LICENSE': 'a44a6081c73ad75f0255bb2bb5cab74ef1829565a895a24e53a4f11290ab7655',
    'pyproject.toml': '3e82fcb21b9d48bba789a7c0a2c2dcb88ad60c4d297d60ae4575ee3eb4e4d5aa',
    'qwen_tts/__init__.py': 'ea52de59d070fde366467a6902d0edcfc1b0575b8c570a0c71020c41d6a593ed',
    'qwen_tts/core/__init__.py': '1b380d9de843b6d585d938c339d066136567ca7125412674234204af4386679e',
    'qwen_tts/core/models/__init__.py': '917d38d8fd7ed84de73703fd2394d535ca416e15694d1e50324e4a06d4022c82',
    'qwen_tts/core/models/configuration_qwen3_tts.py': 'f52867f14fde06a416dd14864d503ce6d13d0a08d5f5da30191e1c80c13f5d18',
    'qwen_tts/core/models/modeling_qwen3_tts.py': '25c42656bcf810f06ef6bc1839bd7083f3c8cfedac3a147c4060b4262b1c96a0',
    'qwen_tts/core/models/processing_qwen3_tts.py': '61472203188e46eda68d740c25f0f228ece24a61ecf942e57d6e49e78b4d6bcd',
    'qwen_tts/core/tokenizer_12hz/configuration_qwen3_tts_tokenizer_v2.py': '9e30c24394b00cb0366d7da3482b7436468acc1cd3da1a6fe614a1d34653a5e3',
    'qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py': '844e8dd8c0182ef9c6463c874631c22ef3c5a4fd1899dd657016164cc5379628',
    'qwen_tts/inference/qwen3_tts_model.py': 'e1da450732857c1f5fe3e36ebab85db2f6dc6a48caaff6973f463384e30275e4',
    'qwen_tts/inference/qwen3_tts_tokenizer.py': 'ac2d855022a1bd21d33ab7b267ec952eef71f81d3f8d969a306139ff1a929515',
}
MODEL_FILES_SHA256 = '8d8f70570992df960a664019a768c6fdbbb17722e30ced23aa503627835ea0f1'

# Verified as input but not emitted: it declares gradio/sox/onnxruntime and the
# removed CLI entry point, none of which belong to this subset.
EXCLUDED_FROM_OUTPUT = ('pyproject.toml',)
RECEIPT_NAME = 'OVERLAY_RECEIPT.json'
CHUNK = 1024 * 1024

_URL_DISABLED = 'URL audio references are disabled'

_URL_OLD = (
    '        if self._is_url(x):\n'
    '            with urllib.request.urlopen(x) as resp:\n'
    '                audio_bytes = resp.read()\n'
    '            with io.BytesIO(audio_bytes) as f:\n'
    '                audio, sr = sf.read(f, dtype="float32", always_2d=False)\n'
    '        elif self._is_probably_base64(x):\n'
)
_URL_NEW = (
    '        if self._is_url(x):\n'
    '            raise ValueError("' + _URL_DISABLED + '")\n'
    '        elif self._is_probably_base64(x):\n'
)
_IMPORT_OLD = 'import io\nimport urllib.request\n'
_IMPORT_NEW = (
    'import io\n'
    'from qwen_tts.voxshift_snapshot import (\n'
    '    preflight_snapshot, preflight_tokenizer, validate_load_options,\n'
    ')\n'
)

# Each edit is (start, end, replacement). ``end`` None: ``start`` is the whole
# anchor. Otherwise the span from ``start`` up to (not including) ``end`` is
# replaced. Every anchor must occur exactly once in the pinned file.
EDITS = {
    'qwen_tts/core/__init__.py': [
        (
            'from .tokenizer_25hz.configuration_qwen3_tts_tokenizer_v1 import Qwen3TTSTokenizerV1Config\n'
            'from .tokenizer_25hz.modeling_qwen3_tts_tokenizer_v1 import Qwen3TTSTokenizerV1Model\n',
            None,
            '',
        ),
    ],
    'qwen_tts/core/models/modeling_qwen3_tts.py': [
        (
            'import huggingface_hub\nimport torch\nfrom huggingface_hub import snapshot_download\n',
            None,
            'import torch\n'
            'from qwen_tts.voxshift_snapshot import preflight_snapshot, validate_load_options\n',
        ),
        ('from transformers.utils.hub import cached_file\n', None, ''),
        ('def download_weights_from_hf_specific(\n', 'class Res2NetBlock(torch.nn.Module):\n', ''),
        (
            '        # Hotfix to enable passing the correct attn implementation which is stored in the config but not in kwargs\n',
            None,
            '        # Internal AutoModel handoff only; public callers use Qwen3TTSModel.\n'
            '        if config is not None and type(config) is not Qwen3TTSConfig:\n'
            '            raise ValueError("core config must be the resolved Qwen3TTSConfig object")\n'
            '        # Hotfix to enable passing the correct attn implementation which is stored in the config but not in kwargs\n',
        ),
        (
            '        model = super().from_pretrained(\n',
            None,
            '        validate_load_options(kwargs, core=True)\n'
            '        if model_args or force_download or ignore_mismatched_sizes or use_safetensors is False or not weights_only:\n'
            '            raise ValueError("unsupported core loader options")\n'
            '        pretrained_model_name_or_path = preflight_snapshot(pretrained_model_name_or_path, revision)\n'
            '        local_files_only = True\n'
            '        model = super().from_pretrained(\n',
        ),
        (
            '        if not local_files_only and not os.path.isdir(pretrained_model_name_or_path):\n',
            '        with open(generate_config_path, "r", encoding="utf-8") as f:\n',
            '        # Transformers supplies these internal values to the core loader only.\n'
            '        for _internal in ("_from_auto", "_commit_hash", "adapter_kwargs", "trust_remote_code"):\n'
            '            kwargs.pop(_internal, None)\n'
            '        speech_tokenizer_dir = os.path.join(pretrained_model_name_or_path, "speech_tokenizer")\n'
            '        if not os.path.isfile(os.path.join(speech_tokenizer_dir, "config.json")):\n'
            '            raise ValueError(f"""{speech_tokenizer_dir}/config.json not exists""")\n'
            '        speech_tokenizer = Qwen3TTSTokenizer.from_pretrained(\n'
            '            speech_tokenizer_dir,\n'
            '            *model_args,\n'
            '            revision=revision,\n'
            '            local_files_only=True,\n'
            '            **kwargs,\n'
            '        )\n'
            '        model.load_speech_tokenizer(speech_tokenizer)\n'
            '\n'
            '        generate_config_path = os.path.join(pretrained_model_name_or_path, "generation_config.json")\n',
        ),
    ],
    'qwen_tts/inference/qwen3_tts_model.py': [
        (_IMPORT_OLD, None, _IMPORT_NEW),
        (
            '        model = AutoModel.from_pretrained(pretrained_model_name_or_path, **kwargs)\n',
            None,
            '        validate_load_options(kwargs)\n'
            '        revision = kwargs.get("revision", None)\n'
            '        pretrained_model_name_or_path = preflight_snapshot(pretrained_model_name_or_path, revision)\n'
            '        kwargs["local_files_only"] = True\n'
            '        model = AutoModel.from_pretrained(pretrained_model_name_or_path, **kwargs)\n',
        ),
        (
            '        processor = AutoProcessor.from_pretrained(pretrained_model_name_or_path, fix_mistral_regex=True,)\n',
            None,
            '        preflight_snapshot(pretrained_model_name_or_path, revision)\n'
            '        processor = AutoProcessor.from_pretrained(\n'
            '            pretrained_model_name_or_path, fix_mistral_regex=True, revision=revision, local_files_only=True,\n'
            '        )\n',
        ),
        (_URL_OLD, None, _URL_NEW),
    ],
    'qwen_tts/inference/qwen3_tts_tokenizer.py': [
        (_IMPORT_OLD, None, _IMPORT_NEW),
        ('    Qwen3TTSTokenizerV1Config,\n    Qwen3TTSTokenizerV1Model,\n', None, ''),
        (
            '        AutoConfig.register("qwen3_tts_tokenizer_25hz", Qwen3TTSTokenizerV1Config)\n'
            '        AutoModel.register(Qwen3TTSTokenizerV1Config, Qwen3TTSTokenizerV1Model)\n'
            '\n',
            None,
            '',
        ),
        (
            '        inst.feature_extractor = AutoFeatureExtractor.from_pretrained(pretrained_model_name_or_path)\n',
            None,
            '        validate_load_options(kwargs)\n'
            '        pretrained_model_name_or_path = preflight_tokenizer(\n'
            '            pretrained_model_name_or_path, kwargs.get("revision", None),\n'
            '        )\n'
            '        kwargs["local_files_only"] = True\n'
            '        inst.feature_extractor = AutoFeatureExtractor.from_pretrained(\n'
            '            pretrained_model_name_or_path, revision=kwargs.get("revision", None), local_files_only=True,\n'
            '        )\n',
        ),
        (
            '        inst.model = AutoModel.from_pretrained(pretrained_model_name_or_path, **kwargs)\n',
            None,
            '        preflight_tokenizer(pretrained_model_name_or_path, kwargs.get("revision", None))\n'
            '        inst.model = AutoModel.from_pretrained(pretrained_model_name_or_path, **kwargs)\n',
        ),
        (_URL_OLD, None, _URL_NEW),
    ],
}

# Text that must not survive in any generated Python file.
FORBIDDEN_OUTPUT = (
    'urlopen(', 'urllib.request', 'cached_file', 'snapshot_download', 'huggingface_hub',
    'download_weights_from_hf_specific', '.tokenizer_25hz', 'Qwen3TTSTokenizerV1Config',
    'Qwen3TTSTokenizerV1Model', 'gradio', 'onnxruntime', 'import sox',
    'DummyWatermarker',
)

# VoxShift-authored file added to the overlay (not derived from upstream source).
WATERMARK_FILE = 'qwen_tts/voxshift_watermark.py'
WATERMARK_SOURCE = r'''# VoxShift addition. This file is not upstream Qwen3-TTS code.
# It is generated by scripts/spikes/tts_qualification/qwen_overlay.py (Phase 0).
# Status: unqualified. It has not run against real Perth or a real model; treat
# it as unverified until a real audited run records otherwise.

"""Fail-closed Perth watermarking for ``Qwen3TTSModel.generate_voice_clone``.

Only the real ``perth.PerthImplicitWatermarker`` is accepted. This module defines
no watermarker of its own and never substitutes one: if real Perth is missing or
misbehaves, an exception is raised and no audio is returned.

No third-party import happens at module level; ``perth`` is imported inside
functions. Audio is checked through array attributes only (``ndim``, ``size``,
``dtype.kind``, ``min()``, ``max()``), so numpy is not imported here. Class identity
checks are not an environment audit; the Perth installation must be verified
separately before this module is used.
"""
import math

_PERTH_CLASS = 'PerthImplicitWatermarker'
_PERTH_MODULE = 'perth.perth_net.perth_net_implicit.perth_watermarker'


class WatermarkError(RuntimeError):
    """Watermarked audio could not be produced and checked; nothing is returned."""


def _real_class():
    """Resolve the real Perth class or raise WatermarkError."""
    try:
        import perth
    except Exception as exc:
        raise WatermarkError('real_perth_required: import failed (%s)' % type(exc).__name__) from exc
    real = getattr(perth, _PERTH_CLASS, None)
    if not isinstance(real, type):
        raise WatermarkError('real_perth_required: perth.%s is not a class' % _PERTH_CLASS)
    module = getattr(real, '__module__', None)
    if module != _PERTH_MODULE or real.__name__ != _PERTH_CLASS:
        raise WatermarkError('real_perth_required: unexpected class definition')
    return real


def load_real_watermarker():
    """Import ``perth`` and return a new real ``PerthImplicitWatermarker``, or raise."""
    real = _real_class()
    try:
        watermarker = real()
    except Exception as exc:
        raise WatermarkError('real_perth_required: construction failed (%s)' % type(exc).__name__) from exc
    if type(watermarker) is not real:
        raise WatermarkError('real_perth_required: constructor returned another type')
    return watermarker


def _is_mono(audio):
    """True for a non-empty 1-D array (numpy reports ``ndim`` and ``size`` as int)."""
    ndim = getattr(audio, 'ndim', None)
    size = getattr(audio, 'size', None)
    return type(ndim) is int and ndim == 1 and type(size) is int and size > 0


def _valid_audio(audio):
    """Nonempty mono, finite and nonsilent; this is not a perceptual quality test."""
    if not _is_mono(audio) or getattr(getattr(audio, 'dtype', None), 'kind', None) != 'f':
        return False
    low, high = float(audio.min()), float(audio.max())
    return math.isfinite(low) and math.isfinite(high) and low <= high and (low != 0 or high != 0)


def _watermark_result(watermarker, result):
    """Return (None, (marked, fs, scores)) or (failure text, None).

    Failures come back as fixed text, discarding exceptions from watermarking.
    Caller frames, model and kwargs may still hold private inputs; never log
    their locals or upstream generation exception text/tracebacks.
    """
    if type(result) is not tuple or len(result) != 2:
        return 'generation_result_invalid', None
    wavs, fs = result
    if type(wavs) is not list or not wavs:
        return 'generation_result_empty', None
    if type(fs) is not int or fs <= 0:
        return 'sample_rate_invalid', None
    marked_list, scores = [], []
    for index, wav in enumerate(wavs):
        step = 'input_audio_invalid'
        try:
            if not _valid_audio(wav):
                return 'item %d: %s' % (index, step), None
            step = 'watermark_apply_failed'
            marked = watermarker.apply_watermark(wav, sample_rate=fs)
            step = 'watermarked_audio_invalid'
            if not _valid_audio(marked):
                return 'item %d: %s' % (index, step), None
            step = 'watermark_detect_failed'
            raw = watermarker.get_watermark(marked, sample_rate=fs, round=False)
            step = 'watermark_score_invalid'
            if raw is None or isinstance(raw, (bool, str, bytes, bytearray)):
                return 'item %d: %s' % (index, step), None
            score = float(raw)
            if not math.isfinite(score):
                return 'item %d: %s' % (index, step), None
        except Exception as exc:
            return 'item %d: %s (%s)' % (index, step, type(exc).__name__), None
        marked_list.append(marked)
        scores.append(score)
    return None, (marked_list, fs, scores)


def generate_voice_clone_watermarked(model, watermarker, **kwargs):
    """Run ``model.generate_voice_clone(**kwargs)`` and watermark every returned item.

    ``watermarker`` must be exactly a real ``perth.PerthImplicitWatermarker``
    instance (subclasses and look-alikes are rejected) and is checked before
    anything is generated. Returns ``(marked_wavs, fs, scores)``: one watermarked
    1-D array and one detection score per generated item.

    Scores are the raw finite values Perth's detector reports for the marked
    audio. No pass/fail threshold is applied here; none has been decided.
    Marked audio is not required to have the input's length.

    Fails closed: any problem raises (``WatermarkError`` for watermark and
    result-shape problems; generation errors propagate unchanged) and nothing is
    returned. Watermark errors contain fixed text without the output array.
    Upstream generation exceptions are unchanged; callers must not log private
    inputs, exception text or traceback locals. This wrapper does not disable
    raw upstream generation methods, which remain unwatermarked.
    """
    real = _real_class()
    if type(watermarker) is not real:
        raise WatermarkError('real_perth_required: watermarker is not the real Perth class')
    # The unwatermarked result is deliberately never bound to a name in this frame.
    failure, value = _watermark_result(watermarker, model.generate_voice_clone(**kwargs))
    if failure is not None:
        raise WatermarkError(failure)
    return value
'''
SNAPSHOT_FILE = 'qwen_tts/voxshift_snapshot.py'
ADDED_FILES = {WATERMARK_FILE: lambda: WATERMARK_SOURCE, SNAPSHOT_FILE: lambda: _snapshot_source()}


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _load_model_files():
    data = MODEL_FILES_MANIFEST.read_bytes()
    if _sha256_bytes(data) != MODEL_FILES_SHA256:
        raise ValueError('pinned model file catalog changed: %s' % MODEL_FILES_MANIFEST)
    return json.loads(data.decode('utf-8'))


MODEL_FILES = _load_model_files()
REVISIONS = tuple(MODEL_FILES)


def _walk_regular_files(root):
    """Return ({relative posix path: absolute path}, {relative dirs}); reject links and specials."""
    root = str(root)
    if os.path.islink(root) or not os.path.isdir(root):
        raise ValueError('not a real directory: %s' % root)
    files, dirs = {}, set()
    for base, dirnames, filenames in os.walk(root, followlinks=False):
        for name in dirnames:
            full = os.path.join(base, name)
            if os.path.islink(full):
                raise ValueError('symlink not allowed: %s' % full)
            dirs.add(os.path.relpath(full, root).replace(os.sep, '/'))
        for name in filenames:
            full = os.path.join(base, name)
            if not stat.S_ISREG(os.lstat(full).st_mode):
                raise ValueError('symlink or special file not allowed: %s' % full)
            files[os.path.relpath(full, root).replace(os.sep, '/')] = full
    return files, dirs


def _parent_dirs(paths):
    out = set()
    for rel in paths:
        parts = rel.split('/')[:-1]
        for i in range(1, len(parts) + 1):
            out.add('/'.join(parts[:i]))
    return out


def _check_file_set(files, dirs, expected, what):
    missing = sorted(set(expected) - set(files))
    extra = sorted(set(files) - set(expected)) + sorted(dirs - _parent_dirs(expected))
    if missing or extra:
        raise ValueError('%s file set mismatch: missing=%s extra=%s' % (what, missing, extra))


def _verified_sources():
    """Read and verify the pinned source; return {relative path: bytes}."""
    manifest = json.loads(SOURCES_MANIFEST.read_text(encoding='utf-8'))
    if manifest.get('repository') != SOURCE_REPOSITORY or manifest.get('revision') != SOURCE_REVISION:
        raise ValueError('sources.json does not describe the pinned source revision')
    listed = manifest.get('files', {})
    if {k: v.get('sha256') for k, v in listed.items()} != SOURCE_SHA256:
        raise ValueError('sources.json hashes differ from the hashes pinned in the helper')
    files, dirs = _walk_regular_files(SOURCE_ROOT)
    _check_file_set(files, dirs, SOURCE_SHA256, 'source')
    out = {}
    for rel in sorted(SOURCE_SHA256):
        data = Path(files[rel]).read_bytes()
        if len(data) != listed[rel]['bytes'] or _sha256_bytes(data) != SOURCE_SHA256[rel]:
            raise ValueError('pinned source file changed: %s' % rel)
        out[rel] = data
    return out


def _once(text, anchor, rel):
    count = text.count(anchor)
    if count != 1:
        raise ValueError('anchor matched %d times in %s: %r' % (count, rel, anchor[:60]))
    return text.index(anchor)


def _apply_edits(rel, text):
    for start, end, replacement in EDITS[rel]:
        begin = _once(text, start, rel)
        if end is None:
            stop = begin + len(start)
        else:
            stop = _once(text, end, rel)
            if stop <= begin:
                raise ValueError('anchor order wrong in %s' % rel)
        text = text[:begin] + replacement + text[stop:]
    return '# Modified by VoxShift, 2026-11-20: offline pinned 12Hz qualification overlay.\n' + text


def _generate():
    """Return {relative output path: bytes} without writing anything."""
    sources = _verified_sources()
    if set(EDITS) - set(sources):
        raise ValueError('edit targets missing from pinned source')
    added = {rel: source().encode('utf-8') for rel, source in ADDED_FILES.items()}
    if set(added) & set(sources):
        raise ValueError('added file collides with pinned source')
    outputs = {}
    for rel, data in list(sources.items()) + sorted(added.items()):
        if rel in EXCLUDED_FROM_OUTPUT:
            continue
        if rel in EDITS:
            text = _apply_edits(rel, data.decode('utf-8'))
            data = text.encode('utf-8')
        if rel.endswith('.py'):
            text = data.decode('utf-8')
            ast.parse(text, filename=rel)
            found = [x for x in FORBIDDEN_OUTPUT if x in text]
            if found:
                raise ValueError('forbidden text left in %s: %s' % (rel, found))
        outputs[rel] = data
    receipt = {
        'source_repository': SOURCE_REPOSITORY,
        'source_revision': SOURCE_REVISION,
        'source_sha256': dict(sorted(SOURCE_SHA256.items())),
        'excluded_source_files': list(EXCLUDED_FROM_OUTPUT),
        'modified_files': sorted(EDITS),
        'added_files': sorted(added),
        'files': {rel: _sha256_bytes(outputs[rel]) for rel in sorted(outputs)},
        'qualified_runtime': False,
        # The wrapper file is present but nothing has run against real Perth.
        'watermark_integrated': False,
        'watermark_wrapper_included': True,
        'watermark_runtime_verified': False,
    }
    outputs[RECEIPT_NAME] = (json.dumps(receipt, indent=2, sort_keys=True) + '\n').encode('utf-8')
    return outputs


def prepare_overlay(out):
    """Write the verified 12Hz overlay subset to a new directory ``out``."""
    out = Path(out)
    if os.path.lexists(str(out)):
        raise FileExistsError(str(out))
    outputs = _generate()
    tmp = Path(tempfile.mkdtemp(prefix='.%s.' % out.name, dir=str(out.parent)))
    try:
        for rel, data in outputs.items():
            target = tmp / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        if os.path.lexists(str(out)):
            raise FileExistsError(str(out))
        os.rename(str(tmp), str(out))
    except BaseException:
        shutil.rmtree(str(tmp), ignore_errors=True)
        raise
    return str(out)


def _hash_file(path, size, lfs_sha256):
    """sha256 for LFS members, otherwise git blob sha1; streamed in chunks."""
    if lfs_sha256 is not None:
        digest = hashlib.sha256()
    else:
        digest = hashlib.sha1()
        digest.update(b'blob %d\0' % size)
    seen = 0
    with open(path, 'rb') as handle:
        while True:
            chunk = handle.read(CHUNK)
            if not chunk:
                break
            seen += len(chunk)
            digest.update(chunk)
    if seen != size:
        raise ValueError('size changed while hashing: %s' % path)
    return digest.hexdigest()


def preflight_snapshot(path, revision):
    """Verify a complete local model snapshot against the pinned catalog."""
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError('snapshot path must be a local path')
    text = os.fspath(path)
    if not isinstance(text, str) or '://' in text or not os.path.isabs(text):
        raise ValueError('snapshot must be an absolute local directory, not a repo id or URL')
    if '..' in text.split(os.sep) or os.path.realpath(text) != os.path.abspath(text):
        raise ValueError('snapshot path must not contain symlinks or parent traversal')
    if not isinstance(revision, str) or revision not in REVISIONS or revision not in MODEL_FILES:
        raise ValueError('revision is not in the pinned catalog')
    expected = {}
    for item in MODEL_FILES[revision]['files']:
        rel = item['path']
        parts = rel.split('/')
        if rel in expected or rel.startswith('/') or any(p in ('', '.', '..') for p in parts):
            raise ValueError('bad catalog path: %r' % rel)
        expected[rel] = item
    if not expected:
        raise ValueError('empty catalog for revision')
    files, dirs = _walk_regular_files(text)
    _check_file_set(files, dirs, expected, 'snapshot')
    for rel in sorted(expected):
        item = expected[rel]
        size = os.lstat(files[rel]).st_size
        if size != item['bytes']:
            raise ValueError('snapshot size mismatch: %s' % rel)
        lfs = item.get('upstream_lfs_sha256')
        want = lfs if lfs is not None else item['git_blob_sha1']
        if _hash_file(files[rel], size, lfs) != want:
            raise ValueError('snapshot hash mismatch: %s' % rel)
    return os.path.abspath(text)


def preflight_tokenizer(path, revision):
    """Only the embedded 12Hz tokenizer in a complete pinned model is supported."""
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError('tokenizer path must be a local path')
    text = os.fspath(path)
    if not isinstance(text, str) or os.path.basename(text) != 'speech_tokenizer':
        raise ValueError('tokenizer must be the pinned snapshot speech_tokenizer directory')
    root = preflight_snapshot(os.path.dirname(text), revision)
    return os.path.join(root, 'speech_tokenizer')


def validate_load_options(options, core=False):
    """Restrict the experimental loader interface; no replacement files/configs."""
    allowed = {'revision', 'local_files_only', 'dtype', 'torch_dtype', 'device_map',
               'attn_implementation', 'low_cpu_mem_usage'}
    if core:
        # AutoModel legitimately resolves the verified config before calling the
        # core class. Its config object is a separate named argument there.
        allowed |= {'_from_auto', '_commit_hash', 'adapter_kwargs', 'trust_remote_code'}
        if options.get('adapter_kwargs') or options.get('trust_remote_code'):
            raise ValueError('adapters and remote code are unsupported')
    unknown = sorted(set(options) - allowed)
    if unknown:
        raise ValueError('unsupported loader options: %s' % unknown)


def _snapshot_source():
    """Emit the shared stdlib checks and freshly verified catalog, with no repo dependency."""
    catalog = _load_model_files()  # Never use a caller-replaced MODEL_FILES global.
    header = (
        '# VoxShift addition. This file is not upstream Qwen3-TTS code.\n'
        '# Generated stdlib snapshot guards; no runtime qualification is claimed.\n'
        '# Snapshot files must remain unchanged between verification and loading.\n'
        'import hashlib\nimport json\nimport os\nimport stat\n\n'
        'CHUNK = %r\nMODEL_FILES = json.loads(%r)\nREVISIONS = tuple(MODEL_FILES)\n\n'
        % (CHUNK, json.dumps(catalog, sort_keys=True))
    )
    functions = (_walk_regular_files, _parent_dirs, _check_file_set, _hash_file,
                 preflight_snapshot, preflight_tokenizer, validate_load_options)
    return header + '\n\n'.join(inspect.getsource(fn) for fn in functions)
