"""Synthetic wheels only: inspect ZIP data without importing candidate packages."""
import base64
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import stat
import struct
import tempfile
import unittest
import warnings
import zipfile

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / 'scripts/spikes/kaggle_qwen_probe/inspect_wheels.py'
DIST = 'transformers-4.57.3.dist-info'
FILENAME = 'transformers-4.57.3-py3-none-any.whl'


def digest(data):
    return hashlib.sha256(data).hexdigest()


class WheelInspectionTests(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location('wheel_inspection_under_test', MODULE)
        self.inspector = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.inspector)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.out = self.root / 'notices'

    def fixture(self, changes=None, records=None, compression=zipfile.ZIP_DEFLATED, extra_entries=()):
        files = {
            'transformers/__init__.py': b'# Copyright Example authors\n# Licensed under Apache-2.0.\n\nraise RuntimeError("MUST NOT EXECUTE")\n',
            'transformers/no_header.py': b'raise RuntimeError("DO NOT EXPORT SOURCE")\n',
            DIST + '/METADATA': b'Metadata-Version: 2.4\nName: transformers\nVersion: 4.57.3\nRequires-Python: >=3.9\nRequires-Dist: example>=1; python_version >= "3.9"\nLicense: Apache 2.0\nLicense-Expression: Apache-2.0\nLicense-File: LICENSE\nClassifier: License :: OSI Approved :: Apache Software License\n\nPackage description, not notice evidence.\n',
            DIST + '/WHEEL': b'Wheel-Version: 1.0\nGenerator: synthetic-test\nRoot-Is-Purelib: true\nTag: py3-none-any\n',
            DIST + '/licenses/LICENSE': b'Synthetic test license text.\n',
            DIST + '/entry_points.txt': b'[console_scripts]\ntransformers = transformers.commands:main\n',
        }
        files.update(changes or {})
        files = {k: v for k, v in files.items() if v is not None}
        rows = [[name, 'sha256=' + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('='), str(len(data))]
                for name, data in files.items()]
        for info, data in extra_entries:
            name = info.filename if isinstance(info, zipfile.ZipInfo) else info
            if not name.endswith('/') and name not in files:
                encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip('=')
                rows.append([name, 'sha256=' + encoded, str(len(data))])
        rows.append([DIST + '/RECORD', '', ''])
        if records:
            rows = records(rows)
        text = io.StringIO(newline='')
        csv.writer(text, lineterminator='\n').writerows(rows)
        files[DIST + '/RECORD'] = text.getvalue().encode()
        path = self.root / FILENAME
        with warnings.catch_warnings(), zipfile.ZipFile(path, 'w', compression=compression) as archive:
            warnings.simplefilter('ignore', UserWarning)
            for name, data in files.items():
                archive.writestr(name, data)
            for info, data in extra_entries:
                archive.writestr(info, data)
        expected = {'name': 'transformers', 'version': '4.57.3',
                    'wheel': {'filename': FILENAME, 'bytes': path.stat().st_size, 'sha256': digest(path.read_bytes())},
                    'metadata': {'bytes': len(files[DIST + '/METADATA']), 'sha256': digest(files[DIST + '/METADATA'])}}
        return path, expected, files

    def reject(self, path, expected, **kwargs):
        with self.assertRaises(self.inspector.InspectionError):
            self.inspector.inspect_wheel(path, expected, self.out, **kwargs)
        self.assertFalse(self.out.exists())

    def test_valid_wheel_exports_only_notice_evidence_and_hashes_every_member(self):
        path, expected, files = self.fixture()
        report = self.inspector.inspect_wheel(path, expected, self.out)
        self.assertEqual(report['status'], 'requires_main_review')
        self.assertFalse(report['license_cleared'])
        self.assertFalse(report['candidate_code_executed'])
        self.assertEqual(report['record_validation'], 'verified')
        self.assertEqual({r['path']: (r['bytes'], r['sha256']) for r in report['members']},
                         {name: (len(data), digest(data)) for name, data in files.items()})
        self.assertEqual(report['metadata']['requires_dist'], ['example>=1; python_version >= "3.9"'])
        self.assertEqual(report['metadata']['license_expression'], 'Apache-2.0')
        self.assertEqual(report['wheel_metadata']['tags'], ['py3-none-any'])
        self.assertEqual(report['entry_points']['console_scripts']['transformers'], 'transformers.commands:main')
        evidence = b'\n'.join(p.read_bytes() for p in self.out.rglob('*') if p.is_file())
        self.assertIn(b'Copyright Example authors', evidence)
        self.assertIn(b'Synthetic test license', evidence)
        self.assertNotIn(b'RuntimeError', evidence)
        self.assertNotIn(b'Package description', evidence)
        for item in report['evidence']:
            data = (self.out / item['output_path']).read_bytes()
            self.assertEqual((len(data), digest(data)), (item['bytes'], item['sha256']))
        self.assertIn('transformers/no_header.py', report['sources_without_header_notice'])
        json.dumps(report)

    def test_wrong_outer_identity_and_metadata_pin_fail(self):
        for field, value in [('bytes', 1), ('sha256', '0' * 64), ('filename', 'wrong.whl')]:
            path, expected, _ = self.fixture()
            expected['wheel'][field] = value
            with self.subTest(field=field):
                self.reject(path, expected)
        path, expected, _ = self.fixture()
        expected['metadata']['sha256'] = '0' * 64
        self.reject(path, expected)

    def test_unknown_distribution_or_version_fail(self):
        for key, value in [('name', 'unreviewed'), ('version', '9.0')]:
            path, expected, _ = self.fixture()
            expected[key] = value
            with self.subTest(key=key):
                self.reject(path, expected)

    def test_input_symlink_and_existing_output_fail(self):
        path, expected, _ = self.fixture()
        (self.root / 'links').mkdir()
        link = self.root / 'links' / FILENAME
        link.symlink_to(path)
        self.reject(link, expected)
        self.out.mkdir()
        marker = self.out / 'preserve'
        marker.write_text('existing')
        with self.assertRaises(self.inspector.InspectionError):
            self.inspector.inspect_wheel(path, expected, self.out)
        self.assertEqual(marker.read_text(), 'existing')

    def test_unsafe_paths_and_cross_distribution_metadata_fail(self):
        names = ['../outside', '/absolute', 'C:/drive', 'a\\b', 'a//b', './alias',
                 'a/../b', 'trail. ', 'name\nline', 'CON', 'other-1.dist-info/METADATA',
                 'nested/' + DIST + '/METADATA', 'transformers.data/scripts/tool',
                 'transformers/runtime.pth', 'transformers/sitecustomize.py', 'usercustomize.py']
        for name in names:
            path, expected, _ = self.fixture({name: b'payload'})
            with self.subTest(name=name):
                self.reject(path, expected)

    def test_duplicate_case_and_file_directory_collisions_fail(self):
        for changes, extras in [({}, [('transformers/__init__.py', b'duplicate')]),
                                 ({'TRANSFORMERS/__init__.py': b'case collision'}, ()),
                                 ({'transformers': b'parent file'}, ()),
                                 ({'a/b': b'one', 'A/c': b'parent case collision'}, ())]:
            path, expected, _ = self.fixture(changes, extra_entries=extras)
            self.reject(path, expected)

    def test_empty_directory_members_are_recorded_but_not_required_in_record(self):
        path, expected, _ = self.fixture(extra_entries=[('transformers/resources/', b'')])
        report = self.inspector.inspect_wheel(path, expected, self.out)
        directory = next(item for item in report['members'] if item['path'] == 'transformers/resources/')
        self.assertEqual((directory['kind'], directory['bytes'], directory['sha256']),
                         ('directory', 0, digest(b'')))

    def test_directory_aliases_and_legacy_distribution_metadata_fail(self):
        for name in ('transformers//', 'other.egg-info/PKG-INFO'):
            path, expected, _ = self.fixture(extra_entries=[(name, b'')])
            with self.subTest(name=name):
                self.reject(path, expected)

    def test_all_license_directory_text_is_exported(self):
        member = DIST + '/licenses/third_party/Apache-2.0.txt'
        path, expected, _ = self.fixture({member: b'Another license evidence text.'})
        report = self.inspector.inspect_wheel(path, expected, self.out)
        self.assertIn(member, {entry['member'] for entry in report['evidence']})

    def test_unknown_or_broader_limits_fail(self):
        for limits in ({'unbounded': 1}, {'max_members': 20001}, {'max_ratio': 0}, {'max_output_bytes': True}):
            path, expected, _ = self.fixture()
            with self.subTest(limits=limits):
                self.reject(path, expected, limits=limits)

    def test_special_and_symlink_zip_members_fail(self):
        for mode in (stat.S_IFLNK | 0o777, stat.S_IFIFO | 0o600, stat.S_IFCHR | 0o600):
            info = zipfile.ZipInfo('special')
            info.create_system = 3
            info.external_attr = mode << 16
            path, expected, _ = self.fixture(extra_entries=[(info, b'payload')])
            with self.subTest(mode=mode):
                self.reject(path, expected)

    def test_native_payload_magic_and_extensions_fail(self):
        for payload in (b'\x7fELF', b'MZbinary', b'\xcf\xfa\xed\xfe', b'\xfe\xed\xfa\xce', b'\xca\xfe\xba\xbe'):
            path, expected, _ = self.fixture({'transformers/data.txt': payload})
            self.reject(path, expected)
        for extension in ('.so', '.pyd', '.dll', '.dylib', '.exe', '.pyc', '.sh'):
            path, expected, _ = self.fixture({'transformers/extension' + extension: b'not native magic'})
            self.reject(path, expected)

    def test_record_omissions_duplicates_wrong_hash_size_and_blank_digest_fail(self):
        changes = [lambda rows: rows[1:], lambda rows: rows + [rows[0]],
                   lambda rows: [rows[0][:1] + ['sha256=' + 'A' * 43, rows[0][2]]] + rows[1:],
                   lambda rows: [rows[0][:2] + ['999']] + rows[1:],
                   lambda rows: [[rows[0][0], '', '']] + rows[1:],
                   lambda rows: rows + [['unknown', '', '']],
                   lambda rows: rows[:-1] + [[DIST + '/RECORD', 'sha256=' + 'A' * 43, '0']]]
        for transform in changes:
            path, expected, _ = self.fixture(records=transform)
            self.reject(path, expected)

    def test_metadata_name_version_and_duplicate_identity_fail(self):
        for data in (b'Name: other\nVersion: 4.57.3\n\n', b'Name: transformers\nVersion: 9.0\n\n',
                     b'Name: transformers\nName: transformers\nVersion: 4.57.3\n\n'):
            path, expected, _ = self.fixture({DIST + '/METADATA': data})
            self.reject(path, expected)

    def test_nonpure_unexpected_tag_and_wheel_format_fail(self):
        for body in (b'Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: py3-none-any\n',
                     b'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: cp311-linux_x86_64\n',
                     b'Wheel-Version: 9.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n'):
            path, expected, _ = self.fixture({DIST + '/WHEEL': body})
            self.reject(path, expected)

    def test_limits_fail_without_partial_output(self):
        limits = [{'max_wheel_bytes': 1}, {'max_member_bytes': 10}, {'max_total_bytes': 20},
                  {'max_members': 2}, {'max_output_bytes': 10}, {'max_text_bytes': 10},
                  {'max_header_bytes': 10}, {'max_ratio': 1}]
        for limit in limits:
            path, expected, _ = self.fixture({'transformers/repetitive.txt': b'x' * 1000})
            with self.subTest(limit=limit):
                self.reject(path, expected, limits=limit)

    def test_unsupported_compression_and_encryption_fail(self):
        path, expected, _ = self.fixture(compression=zipfile.ZIP_BZIP2)
        self.reject(path, expected)
        path, expected, _ = self.fixture()
        data = bytearray(path.read_bytes())
        for signature, offset in ((b'PK\x03\x04', 6), (b'PK\x01\x02', 8)):
            start = data.index(signature) + offset
            flags = struct.unpack_from('<H', data, start)[0]
            struct.pack_into('<H', data, start, flags | 1)
        path.write_bytes(data)
        expected['wheel']['sha256'] = digest(data)
        self.reject(path, expected)

    def test_binary_or_oversized_license_text_fails(self):
        path, expected, _ = self.fixture({DIST + '/licenses/LICENSE': b'notice\x00binary'})
        self.reject(path, expected)


if __name__ == '__main__':
    unittest.main()
