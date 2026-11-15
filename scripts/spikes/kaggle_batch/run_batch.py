#!/usr/bin/env python3
"""Bounded, synthetic Phase 0 TTS checkpoint experiment; ML runs only in Kaggle."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
import traceback

import smoke
import batch_protocol as protocol

TEXTS = (
    'The morning train will arrive at the next platform.',
    'Please put the blue folder beside the window.',
    'We can finish the drawing after lunch.',
    'A small wooden bridge crosses the stream behind the garden.',
    'The library opens early on Tuesday and closes before dinner.',
    'Keep the spare key in the little box near the front door.',
    'Our team will review the measurements again tomorrow morning.',
    'She placed three yellow flowers in a glass beside the lamp.',
    'Take the quiet path around the lake and turn left at the gate.',
    'The new shelves should be ready before the books arrive.',
    'We heard gentle rain on the roof while we prepared breakfast.',
    'Please check that every window is closed before leaving the room.',
)


class BatchRunError(Exception):
    """Fixed, non-content-bearing experiment failure."""


def synthetic_job():
    job_id, speaker_id = 'synthetic-resume-v1', 'builtin-speaker'
    seed = int(hashlib.sha256((job_id + ':' + speaker_id).encode()).hexdigest()[:8], 16) % (2 ** 31)
    return {
        'schema_version': 1, 'kind': 'voxshift-kaggle-batch', 'job_id': job_id,
        'stage': 'GENERATING_TTS', 'source_sha256': protocol.canonical_hash(list(TEXTS)),
        'model': {'source_revision': smoke.SOURCE_REVISION, 'model_id': smoke.MODEL_ID,
                  'revision': smoke.MODEL_REVISION},
        'voice': {'voice_id': 'nano-builtin-v1', 'speaker_id': speaker_id,
                  'conditioning_sha256': smoke.KNOWN_HASHES['conds.pt']},
        'config': {'generation_defaults': 'pinned-source-defaults'},
        'overrides_sha256': protocol.canonical_hash([]),
        'items': [{'id': f'line_{i:03}', 'text': text, 'seed': seed}
                  for i, text in enumerate(TEXTS)],
    }


def validate_options(stop_after, resume_bundle, expected_bundle_sha256):
    if type(stop_after) is not int or not 1 <= stop_after <= len(TEXTS):
        raise BatchRunError('The new-item budget must be between one and twelve')
    if (resume_bundle is None) != (expected_bundle_sha256 is None):
        raise BatchRunError('Resume requires a bundle and its trusted SHA256')
    if expected_bundle_sha256 is not None and not re.fullmatch(r'[0-9a-f]{64}', expected_bundle_sha256):
        raise BatchRunError('The trusted bundle hash is invalid')


def checked_resume(job, bundle, expected_sha256, destination):
    if not Path(bundle).is_file() or smoke.digest_file(bundle) != expected_sha256:
        raise BatchRunError('The resume bundle does not match the trusted SHA256')
    return protocol.import_checkpoint(job, bundle, destination)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def failure_record(error):
    return {'status': 'failed', 'error_type': type(error).__name__,
            'frames': [{'file': Path(frame.filename).name, 'line': frame.lineno,
                        'function': frame.name} for frame in traceback.extract_tb(error.__traceback__)]}


def benchmark(scratch, output, stop_after, resume_bundle=None, expected_bundle_sha256=None):
    smoke.require_kaggle()
    validate_options(stop_after, resume_bundle, expected_bundle_sha256)
    job = synthetic_job()
    protocol.validate_job(job)
    audio_dir = output / 'audio'
    if resume_bundle is None:
        audio_dir.mkdir(exist_ok=False)
        checkpoint = protocol.empty_checkpoint(job)
    else:
        checkpoint = checked_resume(job, resume_bundle, expected_bundle_sha256, audio_dir)
    reused = sorted(checkpoint['results'])
    result = {'schema_version': 1, 'status': 'running', 'job_hash': protocol.job_hash(job),
              'model': job['model'], 'voice': job['voice'], 'config': job['config'],
              'reused_ids': reused, 'generated_ids': [], 'new_item_limit': stop_after,
              'conditioning_reloaded': False}
    bundle = output / 'checkpoint.zip'
    protocol.export_checkpoint(job, checkpoint, audio_dir, bundle)
    write_json(output / 'worker.json', result)
    started = time.monotonic()
    try:
        with smoke.offline_guard() as network:
            result['network'] = network
            for name in smoke.BLOCKED:
                sys.modules[name] = None
            import torch
            import soundfile as sf
            import psutil
            import chatterbox.tts_turbo as module
            if not torch.cuda.is_available():
                raise BatchRunError('CUDA is unavailable in the isolated environment')
            if smoke.digest_file(scratch / 'model/conds.pt') != job['voice']['conditioning_sha256']:
                raise BatchRunError('Built-in conditioning does not match the job')
            distribution = importlib.metadata.distribution('chatterbox-tts')
            direct = json.loads(distribution.read_text('direct_url.json') or '{}')
            if direct.get('vcs_info', {}).get('commit_id') != smoke.SOURCE_REVISION:
                raise BatchRunError('The installed source does not match its pin')
            source_root = Path(module.__file__).parent
            result['source_files'] = {p.relative_to(source_root).as_posix(): smoke.digest_file(p)
                                      for p in sorted(source_root.rglob('*.py'))}
            result['versions'] = {name: importlib.metadata.version(name) for name in
                                  ('chatterbox-tts', 'torch', 'torchaudio', 'transformers', 's3tokenizer', 'resemble-perth')}
            result['hardware'] = {'gpu': torch.cuda.get_device_name(0),
                                  'ram_bytes': psutil.virtual_memory().total,
                                  'free_scratch_bytes': shutil.disk_usage(scratch).free}
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            load_start = time.perf_counter()
            # A new model reloads the exact same pinned built-in conditioning in each worker.
            model = module.ChatterboxTurboTTS.from_local(scratch / 'model', device='cuda', nano=True)
            torch.cuda.synchronize()
            result['load_s'] = time.perf_counter() - load_start
            if model.conds is None or model.model_label != 'Nano' or model.sr != 24000:
                raise BatchRunError('Expected Nano conditioning or sample rate is unavailable')
            result['conditioning_reloaded'] = True
            torch.manual_seed(job['items'][0]['seed'])
            torch.cuda.synchronize()
            warmup_start = time.perf_counter()
            with torch.inference_mode():
                warmup = model.generate(smoke.WARMUP)
            torch.cuda.synchronize()
            result['warmup_excluded'] = {'generation_s': time.perf_counter() - warmup_start,
                                          'audio_s': warmup.shape[-1] / model.sr}
            del warmup
            for item in job['items']:
                if item['id'] in checkpoint['results']:
                    continue
                if len(result['generated_ids']) >= stop_after:
                    break
                torch.manual_seed(item['seed'])
                torch.cuda.synchronize()
                line_start = time.perf_counter()
                with torch.inference_mode():
                    wav = model.generate(item['text'])
                torch.cuda.synchronize()
                seconds = time.perf_counter() - line_start
                if not torch.isfinite(wav).all().item():
                    raise BatchRunError('Generated audio is not finite')
                audio = wav.detach().float().cpu().numpy().reshape(-1)
                if not len(audio) or float(abs(audio).max()) <= 0:
                    raise BatchRunError('Generated audio is empty or silent')
                score = float(model.watermarker.get_watermark(audio, sample_rate=model.sr))
                if not math.isfinite(score):
                    raise BatchRunError('The watermark measurement is not finite')
                filename = item['id'] + '.' + protocol.item_hash(job, item) + '.wav'
                destination = audio_dir / filename
                if destination.exists():
                    raise BatchRunError('A completed audio artifact would be overwritten')
                temporary = audio_dir / (filename + '.tmp')
                sf.write(temporary, audio, model.sr, subtype='PCM_16', format='WAV')
                os.replace(temporary, destination)
                protocol.add_result(job, checkpoint, audio_dir, item,
                                    {'generation_s': seconds, 'watermark_score': score})
                protocol.export_checkpoint(job, checkpoint, audio_dir, bundle)
                result['generated_ids'].append(item['id'])
                result['completed_count'] = len(checkpoint['results'])
                write_json(output / 'worker.json', result)
            if network['blocked_calls']:
                raise BatchRunError('An inference network attempt invalidated the run')
            new_rows = [checkpoint['results'][name] for name in result['generated_ids']]
            result.update(status='completed' if len(checkpoint['results']) == len(job['items']) else 'paused',
                          completed_count=len(checkpoint['results']),
                          new_generation_s=sum(row['generation_s'] for row in new_rows),
                          new_audio_s=sum(row['audio_s'] for row in new_rows),
                          total_audio_s=sum(row['audio_s'] for row in checkpoint['results'].values()),
                          cuda_peak_bytes=torch.cuda.max_memory_allocated(),
                          blocked_optional_modules={name: sys.modules.get(name) is None for name in smoke.BLOCKED})
            if new_rows:
                result['new_rtf'] = smoke.rtf(result['new_generation_s'], result['new_audio_s'])
    except Exception as error:
        result.update(failure_record(error))
    result['elapsed_s'] = time.monotonic() - started
    result['checkpoint_sha256'] = smoke.digest_file(bundle)
    result['checkpoint_bytes'] = bundle.stat().st_size
    write_json(output / 'worker.json', result)
    if result['status'] not in ('paused', 'completed'):
        raise BatchRunError('The isolated batch worker failed')


def launch(output, stop_after=6, resume_bundle=None, expected_bundle_sha256=None):
    smoke.require_kaggle()
    validate_options(stop_after, resume_bundle, expected_bundle_sha256)
    job = synthetic_job()
    protocol.validate_job(job)
    # Do not spend a GPU setup on an incompatible, corrupt, or untrusted resume.
    if resume_bundle is not None:
        with tempfile.TemporaryDirectory(prefix='voxshift-resume-preflight-') as temporary:
            checked_resume(job, resume_bundle, expected_bundle_sha256, Path(temporary) / 'audio')
    inventory = smoke.gpu_inventory()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    scratch = Path(tempfile.mkdtemp(prefix='voxshift-batch-', dir='/tmp'))
    started = time.monotonic()
    deadline = started + smoke.TIMEOUT_SECONDS
    result = {'schema_version': 1, 'spike': 'kaggle-batch-resume', 'status': 'running',
              'stage': 'preflight', 'gpus': inventory, 'selected_gpu': 0,
              'job_hash': protocol.job_hash(job), 'model': job['model'], 'voice': job['voice'],
              'timeout_seconds': smoke.TIMEOUT_SECONDS, 'new_item_limit': stop_after,
              'resume_bundle_sha256': expected_bundle_sha256,
              'initial_free_scratch_bytes': shutil.disk_usage(scratch).free}
    env = dict(os.environ)
    for name in tuple(env):
        if any(part in name.upper() for part in ('TOKEN', 'SECRET', 'PASSWORD', 'API_KEY')):
            env.pop(name, None)
    env.update(HF_HOME=str(scratch / 'hf'), TORCH_HOME=str(scratch / 'torch'),
               UV_CACHE_DIR=str(scratch / 'uv-cache'), UV_PYTHON_INSTALL_DIR=str(scratch / 'python'),
               CUDA_VISIBLE_DEVICES='0', PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false',
               HF_HUB_DISABLE_TELEMETRY='1', HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    def stage(name, command):
        result['stage'] = name
        write_json(output / 'results.json', result)
        smoke.run_command(command, env, deadline)
    try:
        if shutil.disk_usage(scratch).free < 12 * 1024 ** 3:
            raise BatchRunError('At least 12 GiB free scratch is required')
        uv = shutil.which('uv')
        if uv is None:
            stage('bootstrap_uv', [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                                   '--target', str(scratch / 'bootstrap'), 'uv==0.12.10'])
            uv = str(scratch / 'bootstrap/bin/uv')
        stage('create_environment', [uv, 'venv', '--python', '3.11', str(scratch / 'venv')])
        python = str(scratch / 'venv/bin/python')
        stage('install_explicit_dependencies', [uv, 'pip', 'install', '--python', python, *smoke.DEPENDENCIES])
        stage('install_pinned_source', [uv, 'pip', 'install', '--python', python, '--no-deps',
                                      'git+https://github.com/resemble-ai/chatterbox.git@' + smoke.SOURCE_REVISION])
        script = str(Path(__file__).resolve())
        stage('fetch_pinned_model', [python, script, '--phase', 'download', '--scratch', str(scratch), '--output', str(output)])
        result['setup_s'] = time.monotonic() - started
        command = [python, script, '--phase', 'bench', '--scratch', str(scratch), '--output', str(output),
                   '--stop-after', str(stop_after)]
        if resume_bundle is not None:
            command.extend(['--resume-bundle', str(Path(resume_bundle).resolve()),
                            '--expected-bundle-sha256', expected_bundle_sha256])
        stage('offline_inference', command)
        worker = json.loads((output / 'worker.json').read_text())
        if worker['status'] not in ('paused', 'completed'):
            raise BatchRunError('The worker did not reach a usable checkpoint')
        result.update(status=worker['status'], worker=worker,
                      model_manifest=json.loads((output / 'model-manifest.json').read_text()))
    except Exception as error:
        result.update(failure_record(error))
        if (output / 'worker.json').is_file():
            result['worker'] = json.loads((output / 'worker.json').read_text())
    result['elapsed_s'] = time.monotonic() - started
    if (output / 'checkpoint.zip').is_file():
        result['checkpoint_sha256'] = smoke.digest_file(output / 'checkpoint.zip')
        result['checkpoint_bytes'] = (output / 'checkpoint.zip').stat().st_size
    write_json(output / 'results.json', result)
    (output / 'summary.md').write_text('# VoxShift Kaggle batch checkpoint experiment\n\n'
        + 'Status: ' + result['status'] + '\n\n'
        + 'AI-generated speech; one pinned built-in voice and self-authored English.\n'
        + 'Controlled pause/session resume only; this does not validate voice drift or crash recovery.\n')
    print(json.dumps({'status': result['status'], 'stage': result['stage'], 'elapsed_s': round(result['elapsed_s'], 1)}))
    return 0 if result['status'] in ('paused', 'completed') else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('launch', 'download', 'bench'), default='launch')
    parser.add_argument('--output', type=Path, default=Path('/kaggle/working/voxshift-batch'))
    parser.add_argument('--scratch', type=Path)
    parser.add_argument('--stop-after', type=int, default=6)
    parser.add_argument('--resume-bundle', type=Path)
    parser.add_argument('--expected-bundle-sha256')
    args = parser.parse_args(argv)
    try:
        smoke.require_kaggle()
        validate_options(args.stop_after, args.resume_bundle, args.expected_bundle_sha256)
        if args.phase == 'launch':
            return launch(args.output, args.stop_after, args.resume_bundle, args.expected_bundle_sha256)
        if args.scratch is None or not args.scratch.is_dir():
            raise BatchRunError('Worker scratch directory is unavailable')
        if args.phase == 'download':
            smoke.fetch_model(args.scratch, args.output)
        else:
            benchmark(args.scratch, args.output, args.stop_after, args.resume_bundle, args.expected_bundle_sha256)
        return 0
    except Exception as error:
        print(json.dumps({'status': 'failed', 'error_type': type(error).__name__}))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
