"""Phase 0 ZIP-data inspection of the three new Qwen candidate wheels.

No installation, extraction of package code, imports of candidate packages, or
network access. The coordinator must supply its pinned preparation rows; this
module has no CLI accepting replacement manifests. Passing checks supplies
evidence for main-agent review, never license or runtime clearance.
"""
import base64
import configparser
import csv
from email import policy
from email.parser import BytesParser
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import struct
import tempfile
import zipfile


IDENTITIES = {'transformers': '4.57.3', 'accelerate': '1.12.0', 'huggingface-hub': '0.36.0'}
DEFAULT_LIMITS = {
    'max_wheel_bytes': 16 * 1024 * 1024,
    'max_member_bytes': 8 * 1024 * 1024,
    'max_total_bytes': 128 * 1024 * 1024,
    'max_members': 20000,
    'max_ratio': 200,
    'max_text_bytes': 256 * 1024,
    'max_header_bytes': 16 * 1024,
    'max_output_bytes': 16 * 1024 * 1024,
}
NATIVE_MAGIC = (b'\x7fELF', b'MZ', b'\xfe\xed\xfa\xce', b'\xce\xfa\xed\xfe',
                b'\xfe\xed\xfa\xcf', b'\xcf\xfa\xed\xfe', b'\xca\xfe\xba\xbe',
                b'\xbe\xba\xfe\xca', b'\xca\xfe\xba\xbf', b'\xbf\xba\xfe\xca')
FORBIDDEN_SUFFIXES = ('.so', '.pyd', '.dll', '.dylib', '.exe', '.pyc', '.pyo',
                      '.pth', '.sh', '.bat', '.cmd', '.ps1')
NOTICE_NAME = re.compile(r'^(license|licence|notice|copying|copyright)(?:[._ -].*)?$', re.I)
NOTICE_MARKER = re.compile(r'copyright|licen[sc]e|SPDX|permission|redistribut|warrant', re.I)


class InspectionError(ValueError):
    """The artifact cannot safely supply the proposed inspection evidence."""


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _limits(overrides):
    result = dict(DEFAULT_LIMITS)
    for key, value in (overrides or {}).items():
        if key not in result or type(value) is not int or not 0 < value <= result[key]:
            raise InspectionError('limits may only narrow the fixed inspection caps')
        result[key] = value
    return result


def _path(name):
    if not isinstance(name, str) or not name or not name.isascii():
        raise InspectionError('archive member path is not bounded ASCII')
    if len(name) > 512 or any(ord(c) < 32 or ord(c) == 127 for c in name) or '\\' in name or ':' in name or '//' in name:
        raise InspectionError('unsafe archive member path')
    parts = name.rstrip('/').split('/')
    reserved = {'con', 'prn', 'aux', 'nul'} | {prefix + str(i) for prefix in ('com', 'lpt') for i in range(1, 10)}
    if any(p in ('', '.', '..') or p[-1:] in (' ', '.') or p.split('.')[0].lower() in reserved for p in parts):
        raise InspectionError('unsafe archive member component')
    return parts


def _text(data, cap):
    if len(data) > cap:
        raise InspectionError('text evidence exceeds bound')
    try:
        text = data.decode('utf-8')
    except UnicodeError as exc:
        raise InspectionError('non-UTF8 text evidence') from exc
    if any((ord(c) < 32 and c not in '\n\r\t') or ord(c) == 127 for c in text):
        raise InspectionError('binary/control bytes in text evidence')
    return text


def _message(data, cap):
    _text(data, cap)
    message = BytesParser(policy=policy.default).parsebytes(data)
    if message.defects:
        raise InspectionError('malformed wheel metadata')
    return message


def _single(message, key, required=False):
    values = message.get_all(key, [])
    if len(values) > 1 or (required and len(values) != 1):
        raise InspectionError('missing or duplicated identity metadata')
    return str(values[0]) if values else None


def _central_directory_guard(data, limits):
    # Bound entry count before ZipFile allocates its entry objects; ZIP64 and
    # split/self-extracting archives are outside these three small wheel files.
    offset = data.rfind(b'PK\x05\x06', max(0, len(data) - 65557))
    if offset < 0 or len(data) < offset + 22 or not data.startswith(b'PK\x03\x04'):
        raise InspectionError('unsupported ZIP envelope')
    _, disk, central_disk, disk_count, count, size, start, comment = struct.unpack_from('<4s4H2LH', data, offset)
    if disk or central_disk or disk_count != count or count == 65535 or count > limits['max_members']:
        raise InspectionError('unsupported ZIP entry count or split archive')
    if offset + 22 + comment != len(data) or start + size != offset:
        raise InspectionError('unsupported ZIP directory layout')
    return count


def _members(archive, dist, limits, count):
    entries = archive.infolist()
    if len(entries) != count:
        raise InspectionError('ZIP entry count mismatch')
    seen, canonical, files, total = set(), {}, set(), 0
    for info in entries:
        name = info.filename
        if name != info.orig_filename or name in seen:
            raise InspectionError('duplicate or truncated ZIP member path')
        seen.add(name)
        parts = _path(name)
        for index, part in enumerate(parts):
            prefix = '/'.join(parts[:index + 1])
            key = prefix.lower()
            if key in canonical and canonical[key] != prefix:
                raise InspectionError('case-colliding archive paths')
            canonical[key] = prefix
            if part.lower().endswith('.dist-info') and (index != 0 or part != dist):
                raise InspectionError('cross-distribution metadata')
            if part.lower().endswith(('.egg-info', '.egg')):
                raise InspectionError('legacy distribution metadata is unsupported')
            if part.lower().endswith('.data'):
                raise InspectionError('wheel installation data/scripts are unsupported')
        mode = info.external_attr >> 16
        filetype = stat.S_IFMT(mode)
        allowed_type = stat.S_IFDIR if info.is_dir() else stat.S_IFREG
        if filetype not in (0, allowed_type) or mode & 0o7000 or (info.external_attr & 0x10 and not info.is_dir()):
            raise InspectionError('symlink or special ZIP member')
        if info.flag_bits & ~0x080E or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise InspectionError('encrypted or unsupported ZIP member')
        if info.is_dir() and info.file_size:
            raise InspectionError('directory member has payload')
        if info.file_size > limits['max_member_bytes'] or info.file_size > limits['max_ratio'] * max(1, info.compress_size):
            raise InspectionError('member expansion bound exceeded')
        total += info.file_size
        if total > limits['max_total_bytes']:
            raise InspectionError('archive expansion bound exceeded')
        if not info.is_dir():
            files.add(name)
            lower = name.lower()
            if lower.endswith(FORBIDDEN_SUFFIXES) or parts[-1].lower() in ('sitecustomize.py', 'usercustomize.py'):
                raise InspectionError('native extension, script or startup hook is unsupported')
    for name in seen:
        parts = name.rstrip('/').split('/')
        if any('/'.join(parts[:i]) in files for i in range(1, len(parts))) or (name.endswith('/') and name[:-1] in files):
            raise InspectionError('file/directory archive collision')
    return entries, total


def _record(data, members, record_name, cap):
    rows, seen = csv.reader(io.StringIO(_text(data, cap), newline=''), strict=True), set()
    for row in rows:
        if len(row) != 3 or row[0] in seen or row[0] not in members:
            raise InspectionError('RECORD has missing, duplicated or unknown member')
        name, encoded, size = row
        seen.add(name)
        if name == record_name:
            if encoded or size:
                raise InspectionError('RECORD self entry must have empty hash and size')
            continue
        item = members[name]
        wanted = 'sha256=' + base64.urlsafe_b64encode(bytes.fromhex(item['sha256'])).decode().rstrip('=')
        if encoded != wanted or size != str(item['bytes']):
            raise InspectionError('RECORD digest or size mismatch')
    if seen != set(members):
        raise InspectionError('RECORD omits archive members')


def _source_header(data, cap):
    # Comments before the first statement only. Never export executable source,
    # arbitrary docstrings, package descriptions, or data/resource contents.
    lines, size = [], 0
    for line in io.BytesIO(data):
        if line.strip() and not line.lstrip().startswith(b'#'):
            break
        size += len(line)
        if size > cap:
            raise InspectionError('source header exceeds bound')
        lines.append(line)
    header = b''.join(lines)
    return header if NOTICE_MARKER.search(_text(header, cap)) else None


def _notice_path(path):
    parts = path.lower().split('/')
    return not path.endswith('.py') and (NOTICE_NAME.fullmatch(parts[-1]) or
                                          any(part in ('licenses', 'licences', 'notices') for part in parts[:-1]))


def inspect_wheel(path, expected, notice_output_dir, *, limits=None):
    """Inspect verified ZIP bytes; atomically export notice evidence to a NEW directory.

    ``expected`` is a trusted coordinator row from the pinned preparation JSON,
    containing name/version, wheel filename/bytes/sha256 and METADATA bytes/hash.
    Limits can only be reduced (e.g. the coordinator's remaining global budget).
    No candidate code is imported. Console entry-point declarations are reported,
    not run; startup hooks and installation scripts fail inspection.
    """
    bounds = _limits(limits)
    path, output = Path(path), Path(notice_output_dir)
    if os.path.lexists(output):
        raise InspectionError('notice output already exists')
    name, version = expected.get('name'), expected.get('version')
    if name not in IDENTITIES or version != IDENTITIES[name]:
        raise InspectionError('distribution is outside the three-wheel inspection scope')
    stem = name.replace('-', '_') + '-' + version
    dist, wheel = stem + '.dist-info', expected.get('wheel', {})
    filename = stem + '-py3-none-any.whl'
    if path.name != filename or wheel.get('filename') != filename:
        raise InspectionError('wheel filename identity mismatch')
    if type(wheel.get('bytes')) is not int or not 0 < wheel['bytes'] <= bounds['max_wheel_bytes']:
        raise InspectionError('wheel size outside bound')
    if not isinstance(wheel.get('sha256'), str) or not re.fullmatch('[0-9a-f]{64}', wheel['sha256']):
        raise InspectionError('missing pinned wheel hash')
    if not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_size != wheel['bytes']:
        raise InspectionError('wheel must be a regular file with the pinned size')
    with path.open('rb') as handle:
        data = handle.read(bounds['max_wheel_bytes'] + 1)
    if len(data) != wheel['bytes'] or _sha(data) != wheel['sha256']:
        raise InspectionError('wheel bytes differ from the pinned artifact')
    count = _central_directory_guard(data, bounds)
    members, payloads, evidence, source_missing = {}, {}, [], []
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries, expanded = _members(archive, dist, bounds, count)
            for info in entries:
                if info.is_dir():
                    members[info.filename] = {'path': info.filename, 'kind': 'directory', 'bytes': 0,
                                              'compressed_bytes': info.compress_size, 'sha256': _sha(b'')}
                    continue
                with archive.open(info) as handle:
                    payload = handle.read(bounds['max_member_bytes'] + 1)
                if len(payload) != info.file_size or len(payload) > bounds['max_member_bytes']:
                    raise InspectionError('member expanded size mismatch')
                if payload.startswith(NATIVE_MAGIC):
                    raise InspectionError('native executable magic in wheel payload')
                members[info.filename] = {'path': info.filename, 'kind': 'file', 'bytes': len(payload),
                                          'compressed_bytes': info.compress_size, 'sha256': _sha(payload)}
                # Retain only small metadata or prospective evidence, not source trees.
                if info.filename.startswith(dist + '/') or _notice_path(info.filename):
                    payloads[info.filename] = payload
                if info.filename.endswith('.py'):
                    header = _source_header(payload, bounds['max_header_bytes'])
                    if header:
                        evidence.append(('source_header', info.filename, header))
                    else:
                        source_missing.append(info.filename)
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError) as exc:
        raise InspectionError('invalid or unsupported ZIP data') from exc
    metadata_name, wheel_name, record_name = [dist + '/' + n for n in ('METADATA', 'WHEEL', 'RECORD')]
    if not all(n in payloads for n in (metadata_name, wheel_name, record_name)):
        raise InspectionError('required wheel metadata missing')
    pin = expected.get('metadata', {})
    if len(payloads[metadata_name]) != pin.get('bytes') or _sha(payloads[metadata_name]) != pin.get('sha256'):
        raise InspectionError('METADATA differs from pinned public sidecar')
    metadata = _message(payloads[metadata_name], bounds['max_text_bytes'])
    if re.sub(r'[-_.]+', '-', _single(metadata, 'Name', True)).lower() != name or _single(metadata, 'Version', True) != version:
        raise InspectionError('METADATA distribution identity mismatch')
    wheel_meta = _message(payloads[wheel_name], bounds['max_text_bytes'])
    tags = [str(x) for x in wheel_meta.get_all('Tag', [])]
    if _single(wheel_meta, 'Wheel-Version', True) != '1.0' or _single(wheel_meta, 'Root-Is-Purelib', True) != 'true' or tags != ['py3-none-any']:
        raise InspectionError('unsupported WHEEL identity, purity or tag')
    try:
        _record(payloads[record_name], {p: item for p, item in members.items() if item['kind'] == 'file'},
                record_name, bounds['max_member_bytes'])
    except csv.Error as exc:
        raise InspectionError('malformed RECORD') from exc
    declared = [str(x) for x in metadata.get_all('License-File', [])]
    notice_paths = {p for p in payloads if _notice_path(p)}
    for relative in declared:
        _path(relative)
        choices = {dist + '/' + relative, dist + '/licenses/' + relative} & set(payloads)
        if len(choices) != 1 or next(iter(choices)).endswith('.py'):
            raise InspectionError('declared license file missing, ambiguous or executable source')
        notice_paths |= choices
    for member in sorted(notice_paths):
        _text(payloads[member], bounds['max_text_bytes'])
        evidence.append(('license_or_notice', member, payloads[member]))
    entry_points = {}
    if dist + '/entry_points.txt' in payloads:
        parser = configparser.ConfigParser(interpolation=None, strict=True)
        parser.optionxform = str
        try:
            parser.read_string(_text(payloads[dist + '/entry_points.txt'], bounds['max_text_bytes']))
            entry_points = {section: dict(parser.items(section)) for section in parser.sections()}
        except configparser.Error as exc:
            raise InspectionError('invalid entry point declarations') from exc
    report = {
        'schema_version': 1, 'status': 'requires_main_review', 'license_cleared': False,
        'candidate_code_executed': False, 'distribution': name, 'version': version,
        'wheel': {'filename': filename, 'bytes': len(data), 'sha256': _sha(data)},
        'metadata': {'name': name, 'version': version, 'bytes': len(payloads[metadata_name]),
                     'sha256': _sha(payloads[metadata_name]),
                     'requires_python': _single(metadata, 'Requires-Python'),
                     'requires_dist': [str(x) for x in metadata.get_all('Requires-Dist', [])],
                     'license': _single(metadata, 'License'),
                     'license_expression': _single(metadata, 'License-Expression'),
                     'license_files': declared,
                     'license_classifiers': [str(x) for x in metadata.get_all('Classifier', []) if str(x).startswith('License ::')]},
        'wheel_metadata': {'wheel_version': '1.0', 'root_is_purelib': True, 'tags': tags,
                           'generator': _single(wheel_meta, 'Generator')},
        'entry_points': entry_points, 'record_validation': 'verified',
        'members': [members[p] for p in sorted(members)], 'member_count': len(entries),
        'expanded_bytes': expanded, 'evidence': [], 'evidence_bytes': 0,
        'sources_without_header_notice': sorted(source_missing), 'limits': bounds,
        'limitations': ['RECORD and classifiers are not license clearance.',
                        'Only leading comment notices are exported; embedded or later notices need main review.',
                        'No dependency resolution, native environment audit or candidate execution was performed.'],
    }
    exports = {}
    for kind, member, content in evidence:
        rel = kind + '/' + _sha(member.encode()) + '.txt'
        exports[rel] = content
        report['evidence'].append({'kind': kind, 'member': member, 'output_path': rel,
                                   'bytes': len(content), 'sha256': _sha(content)})
        report['evidence_bytes'] += len(content)
    if report['evidence_bytes'] + len(json.dumps(report, indent=2, sort_keys=True).encode()) > bounds['max_output_bytes']:
        raise InspectionError('inspection evidence/report exceeds output bound')
    with tempfile.TemporaryDirectory(prefix='.wheel-notices-', dir=output.parent) as scratch:
        stage = Path(scratch) / 'result'
        stage.mkdir()
        for rel, content in exports.items():
            destination = stage / rel
            destination.parent.mkdir(exist_ok=True)
            destination.write_bytes(content)
        if os.path.lexists(output):
            raise InspectionError('notice output appeared during inspection')
        os.rename(stage, output)
    return report
