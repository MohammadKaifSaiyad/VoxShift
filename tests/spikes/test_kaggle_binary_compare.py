"""Synthetic archive and ELF fixtures; no executable code is loaded or run."""
import bz2
import gzip
import importlib.util
import lzma
from pathlib import Path
import struct
import unittest

MODULE = Path(__file__).resolve().parents[2] / 'scripts/spikes/kaggle_binary_audit/compare_elf.py'


def cpio_entry(name, data=b'', mode=0o100644, crc=False, checksum=None):
    name = name.encode() + b'\0'
    fields = [1, mode, 0, 0, 1, 0, len(data), 0, 0, 0, 0, len(name),
              (sum(data) & 0xffffffff) if crc else 0]
    if checksum is not None: fields[-1] = checksum
    raw = (b'070702' if crc else b'070701') + ''.join(f'{n:08x}' for n in fields).encode() + name
    raw += b'\0' * (-len(raw) % 4)
    raw += data
    return raw + b'\0' * (-len(data) % 4)


def rpm(cpio, compressor='xz'):
    lead = b'\xed\xab\xee\xdb' + bytes([3, 0]) + b'\0' * 90
    def header(entries, data):
        return b'\x8e\xad\xe8\x01' + b'\0'*4 + struct.pack('>II', len(entries), len(data)) + b''.join(struct.pack('>IIII', *x) for x in entries) + data
    sig = header([], b'abc')
    sig += b'\0' * (-(96 + len(sig)) % 8)
    payload_header = header([(1124, 6, 0, 1), (1125, 6, 5, 1)], b'cpio\0' + compressor.encode() + b'\0')
    payload = {'xz': lzma.compress, 'gzip': gzip.compress, 'bzip2': bz2.compress}[compressor](cpio)
    return lead + sig + payload_header + payload


def archive(*entries):
    return b''.join(entries) + cpio_entry('TRAILER!!!', mode=0) + b'\0'*20


def elf(text=b'\x90\x90\xc3', rodata=b'constants', build_id=b'build-identity', dynamic=b'old-rpath'):
    names = b'\0.shstrtab\0.note.gnu.build-id\0.text\0.rodata\0.dynamic\0'
    note = struct.pack('<III', 4, len(build_id), 3) + b'GNU\0' + build_id
    note += b'\0' * (-len(note) % 4)
    specs = [('.shstrtab', 3, 0, names), ('.note.gnu.build-id', 7, 2, note),
             ('.text', 1, 6, text), ('.rodata', 1, 2, rodata), ('.dynamic', 6, 3, dynamic)]
    raw = bytearray(b'\0'*64); headers = [bytes(64)]
    for name, typ, flags, data in specs:
        offset = len(raw); raw.extend(data)
        headers.append(struct.pack('<IIQQQQIIQQ', names.index(name.encode()+b'\0'), typ,
                                   flags, 0, offset, len(data), 0, 0, 1, 0))
    raw.extend(b'\0' * (-len(raw) % 8)); shoff = len(raw)
    raw.extend(b''.join(headers))
    ident = b'\x7fELF\x02\x01\x01' + b'\0'*9
    raw[:64] = struct.pack('<16sHHIQQQIHHHHHH', ident, 3, 62, 1, 0, 0, shoff, 0, 64, 0, 0, 64, len(headers), 1)
    return bytes(raw)


class BinaryCompareTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('binary_compare', MODULE)
        cls.m = importlib.util.module_from_spec(spec); spec.loader.exec_module(cls.m)

    def test_rpm_supported_compression_and_signature_alignment(self):
        for compressor in ('xz', 'gzip', 'bzip2'):
            with self.subTest(compressor=compressor):
                raw = rpm(archive(cpio_entry('./usr/lib64/libgomp.so.1', b'libgomp.so.1.0.0', 0o120777),
                                  cpio_entry('./usr/lib64/libgomp.so.1.0.0', b'synthetic-elf')), compressor)
                self.assertEqual(self.m.rpm_member(raw), b'synthetic-elf')

    def test_crc_archive_is_verified(self):
        good = cpio_entry('usr/lib64/libgomp.so.1.0.0', b'abc', crc=True)
        self.assertEqual(self.m.rpm_member(rpm(archive(good))), b'abc')
        bad = cpio_entry('usr/lib64/libgomp.so.1.0.0', b'abc', crc=True, checksum=0)
        with self.assertRaises(self.m.AuditError): self.m.rpm_member(rpm(archive(bad)))

    def test_cpio_numeric_fields_require_hex_digits(self):
        bad = bytearray(cpio_entry('usr/lib64/libgomp.so.1.0.0', b'abc'))
        bad[6:14] = b'      +1'
        with self.assertRaises(self.m.AuditError):
            self.m.rpm_member(rpm(archive(bytes(bad))))

    def test_traversal_duplicate_and_target_symlink_are_rejected(self):
        target = cpio_entry('usr/lib64/libgomp.so.1.0.0', b'abc')
        cases = [archive(cpio_entry('../outside', b'private'), target),
                 archive(target, target),
                 archive(cpio_entry('usr/lib64/libgomp.so.1.0.0', b'other', 0o120777)),
                 archive(cpio_entry('/usr/lib64/libgomp.so.1.0.0', b'abc'))]
        for c in cases:
            with self.subTest(case=len(c)), self.assertRaises(self.m.AuditError): self.m.rpm_member(rpm(c))

    def test_truncated_headers_payload_and_missing_trailer_rejected(self):
        raw = rpm(archive(cpio_entry('usr/lib64/libgomp.so.1.0.0', b'abc')))
        for broken in (raw[:90], raw[:130], raw[:-4], b'wrong'+raw[5:], rpm(cpio_entry('usr/lib64/libgomp.so.1.0.0', b'abc'))):
            with self.assertRaises(self.m.AuditError): self.m.rpm_member(broken)

    def test_expansion_and_target_size_are_bounded(self):
        for size in (self.m.MAX_LIBRARY_BYTES+1, self.m.MAX_PAYLOAD_BYTES+1):
            raw = rpm(archive(cpio_entry('usr/lib64/libgomp.so.1.0.0', b'0'*size)))
            with self.assertRaises(self.m.AuditError): self.m.rpm_member(raw)

    def test_metadata_changes_do_not_claim_complete_binary_identity(self):
        result = self.m.compare_elf(elf(), elf(dynamic=b'new-rpath-longer'))
        self.assertTrue(result['match'])
        self.assertFalse(result['full_binary_identical'])
        self.assertTrue(result['build_id_match'])
        self.assertTrue(result['executable_sections_match'])
        self.assertTrue(result['rodata_match'])
        self.assertIn('.dynamic', [x['name'] for x in result['section_differences']])

    def test_code_constants_or_build_id_changes_fail_comparison(self):
        for other in (elf(text=b'changed'), elf(rodata=b'changed'), elf(build_id=b'changed')):
            result = self.m.compare_elf(elf(), other)
            self.assertFalse(result['match'])

    def test_missing_build_id_cannot_match(self):
        self.assertFalse(self.m.compare_elf(elf(build_id=b''), elf(build_id=b''))['match'])

    def test_nobits_cannot_supply_executable_or_rodata_hashes(self):
        for index in (3, 4):
            raw = bytearray(elf())
            shoff = struct.unpack_from('<Q', raw, 40)[0]
            struct.pack_into('<I', raw, shoff + index*64 + 4, 8)
            self.assertFalse(self.m.compare_elf(bytes(raw), bytes(raw))['match'])

    def test_every_executable_section_is_compared(self):
        raw = bytearray(elf())
        changed = bytearray(elf(dynamic=b'new-rpath'))
        for data in (raw, changed):
            shoff = struct.unpack_from('<Q', data, 40)[0]
            struct.pack_into('<Q', data, shoff + 5*64 + 8, 7)
        self.assertFalse(self.m.compare_elf(bytes(raw), bytes(changed))['executable_sections_match'])

    def test_invalid_elf_class_architecture_bounds_and_names_rejected(self):
        cases = [elf()[:63]]
        bad = bytearray(elf()); bad[4]=1; cases.append(bytes(bad))
        bad = bytearray(elf()); struct.pack_into('<H',bad,18,183); cases.append(bytes(bad))
        bad = bytearray(elf()); struct.pack_into('<Q',bad,40,2**50); cases.append(bytes(bad))
        bad = bytearray(elf()); shoff=struct.unpack_from('<Q',bad,40)[0]
        struct.pack_into('<I',bad,shoff+3*64,0xffffffff);cases.append(bytes(bad))
        for broken in cases:
            with self.assertRaises(self.m.AuditError): self.m.compare_elf(elf(), broken)


if __name__ == '__main__': unittest.main()
