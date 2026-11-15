"""Bounded static RPM/ELF inspection. Audited bytes are never loaded or executed."""
from __future__ import annotations

import bz2
import hashlib
import lzma
import struct
import zlib

MAX_LIBRARY_BYTES = 2 * 1024**2
MAX_PAYLOAD_BYTES = 16 * 1024**2
MAX_RPM_BYTES = 8 * 1024**2


class AuditError(Exception):
    """Fixed error code only; never include untrusted archive text."""


def _slice(raw, offset, size):
    if offset < 0 or size < 0 or offset > len(raw) or size > len(raw)-offset:
        raise AuditError('bounds_invalid')
    return raw[offset:offset+size]


def _rpm_header(raw, offset):
    head = _slice(raw, offset, 16)
    if head[:8] != b'\x8e\xad\xe8\x01\0\0\0\0':
        raise AuditError('rpm_header_invalid')
    count, size = struct.unpack('>II', head[8:])
    if count > 4096 or size > 1024**2:
        raise AuditError('rpm_header_budget')
    entries = _slice(raw, offset+16, count*16)
    data = _slice(raw, offset+16+count*16, size)
    tags = {}
    for i in range(count):
        tag, typ, start, number = struct.unpack_from('>IIII', entries, i*16)
        if start > size:
            raise AuditError('rpm_header_offset_invalid')
        if tag in (1124, 1125):
            if tag in tags or typ != 6 or number != 1:
                raise AuditError('rpm_payload_tag_invalid')
            end = data.find(b'\0', start)
            if end < 0 or end-start > 32:
                raise AuditError('rpm_payload_tag_invalid')
            tags[tag] = data[start:end]
    return offset+16+count*16+size, tags


def _decompress(raw, compressor):
    try:
        if compressor == b'gzip':
            obj = zlib.decompressobj(16+zlib.MAX_WBITS)
        elif compressor == b'xz':
            obj = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=64*1024**2)
        elif compressor == b'bzip2':
            obj = bz2.BZ2Decompressor()
        else:
            raise AuditError('rpm_compressor_unsupported')
        decoded = obj.decompress(raw, MAX_PAYLOAD_BYTES+1)
        if len(decoded) > MAX_PAYLOAD_BYTES:
            raise AuditError('payload_expansion_budget')
        if not obj.eof or obj.unused_data:
            raise AuditError('payload_stream_invalid')
        return decoded
    except (OSError, EOFError, lzma.LZMAError, zlib.error, ValueError):
        raise AuditError('payload_decompression_failed') from None


def _path(raw):
    try:
        name = raw.decode('utf-8')
    except UnicodeError:
        raise AuditError('cpio_name_invalid') from None
    if name.startswith('./'):
        name = name[2:]
    if (not name or name.startswith('/') or '\\' in name
            or any(ord(c) < 32 for c in name) or '..' in name.split('/')):
        raise AuditError('cpio_name_invalid')
    if name != '.' and any(p in ('', '.') for p in name.split('/')):
        raise AuditError('cpio_name_invalid')
    return name


def _cpio_member(raw, wanted):
    offset, count, found = 0, 0, None
    seen = set()
    while True:
        count += 1
        if count > 10000:
            raise AuditError('cpio_entry_budget')
        header = _slice(raw, offset, 110)
        magic = header[:6]
        if magic not in (b'070701', b'070702'):
            raise AuditError('cpio_format_unsupported')
        if any(c not in b'0123456789abcdefABCDEF' for c in header[6:]):
            raise AuditError('cpio_header_invalid')
        fields = [int(header[6+i*8:14+i*8], 16) for i in range(13)]
        mode, size, name_size, checksum = fields[1], fields[6], fields[11], fields[12]
        if not 1 <= name_size <= 4096 or size > MAX_PAYLOAD_BYTES:
            raise AuditError('cpio_entry_budget')
        name = _slice(raw, offset+110, name_size)
        if name[-1:] != b'\0' or b'\0' in name[:-1]:
            raise AuditError('cpio_name_invalid')
        offset = (offset+110+name_size+3) & ~3
        data = _slice(raw, offset, size)
        offset = (offset+size+3) & ~3
        if offset > len(raw):
            raise AuditError('cpio_padding_invalid')
        if ((magic == b'070702' and (sum(data) & 0xffffffff) != checksum)
                or (magic == b'070701' and checksum != 0)):
            raise AuditError('cpio_checksum_mismatch')
        if name == b'TRAILER!!!\0':
            if size or any(raw[offset:]):
                raise AuditError('cpio_trailer_invalid')
            if found is None:
                raise AuditError('rpm_member_missing')
            return found
        normalized = _path(name[:-1])
        if normalized in seen:
            raise AuditError('cpio_duplicate_path')
        seen.add(normalized)
        if normalized == wanted:
            if mode & 0o170000 != 0o100000 or not 0 < size <= MAX_LIBRARY_BYTES:
                raise AuditError('rpm_member_invalid')
            found = data


def rpm_member(raw, member='usr/lib64/libgomp.so.1.0.0'):
    """Return one regular CPIO member from a bounded, in-memory RPM archive."""
    if not isinstance(raw, bytes) or len(raw) > MAX_RPM_BYTES:
        raise AuditError('rpm_input_invalid')
    lead = _slice(raw, 0, 96)
    if lead[:4] != b'\xed\xab\xee\xdb' or lead[4] != 3:
        raise AuditError('rpm_lead_invalid')
    wanted = _path(member.encode())
    end, _ = _rpm_header(raw, 96)
    end = (end+7) & ~7
    payload, tags = _rpm_header(raw, end)
    if tags.get(1124) != b'cpio' or 1125 not in tags:
        raise AuditError('rpm_payload_format_invalid')
    decoded = _decompress(raw[payload:], tags[1125])
    return _cpio_member(decoded, wanted)


def _notes(data):
    ids, offset = [], 0
    while offset < len(data):
        if len(data)-offset < 12:
            if any(data[offset:]):
                raise AuditError('elf_note_padding_invalid')
            break
        namesz, descsz, typ = struct.unpack_from('<III', data, offset)
        offset += 12
        name = _slice(data, offset, namesz)
        offset = (offset+namesz+3) & ~3
        desc = _slice(data, offset, descsz)
        offset = (offset+descsz+3) & ~3
        if offset > len(data):
            raise AuditError('elf_note_bounds_invalid')
        if name == b'GNU\0' and typ == 3:
            if descsz > 128:
                raise AuditError('elf_build_id_invalid')
            ids.append(desc.hex())
    return ids


def inspect_elf(raw):
    """Inspect an ELF64 little-endian x86_64 shared object without loading it."""
    if not isinstance(raw, bytes) or len(raw) > MAX_LIBRARY_BYTES:
        raise AuditError('elf_input_invalid')
    h = struct.unpack('<16sHHIQQQIHHHHHH', _slice(raw, 0, 64))
    ident, typ, machine, version = h[:4]
    if ident[:7] != b'\x7fELF\x02\x01\x01' or typ != 3 or machine != 62 or version != 1 or h[8] != 64:
        raise AuditError('elf_identity_unsupported')
    phoff, shoff, phentsize, phnum, shentsize, shnum, strindex = h[5], h[6], h[9], h[10], h[11], h[12], h[13]
    if phnum:
        if phentsize != 56 or phnum > 4096 or phoff < 64:
            raise AuditError('elf_program_header_invalid')
        _slice(raw, phoff, phnum*phentsize)
    if shentsize != 64 or not 1 < shnum <= 2048 or not 0 < strindex < shnum or shoff < 64:
        raise AuditError('elf_section_header_invalid')
    headers = _slice(raw, shoff, shnum*64)
    sections = [struct.unpack_from('<IIQQQQIIQQ', headers, i*64) for i in range(shnum)]
    string_header = sections[strindex]
    if string_header[1] != 3 or string_header[5] > 128*1024:
        raise AuditError('elf_string_table_invalid')
    names = _slice(raw, string_header[4], string_header[5])
    inventory, seen, build_ids = [], set(), []
    for i, s in enumerate(sections):
        name_start, stype, flags, address, offset, size, link, info, align, entsize = s
        if name_start >= len(names):
            raise AuditError('elf_section_name_invalid')
        end = names.find(b'\0', name_start)
        if end < 0 or end-name_start > 256:
            raise AuditError('elf_section_name_invalid')
        try:
            name = names[name_start:end].decode('ascii')
        except UnicodeError:
            raise AuditError('elf_section_name_invalid') from None
        if any(ord(c)<32 or ord(c)>126 for c in name) or (i and (not name or name in seen)):
            raise AuditError('elf_section_name_invalid')
        seen.add(name)
        if size > MAX_PAYLOAD_BYTES or (align and align & (align-1)):
            raise AuditError('elf_section_size_invalid')
        data = b'' if stype == 8 else _slice(raw, offset, size)
        row = {'name':name,'type':stype,'flags':flags,'address':address,'offset':offset,'size':size,
               'alignment':align,'entry_size':entsize,'link':link,'info':info,
               'sha256':None if stype == 8 else hashlib.sha256(data).hexdigest()}
        inventory.append(row)
        if stype == 7:
            build_ids.extend(_notes(data))
    if len(build_ids) > 1:
        raise AuditError('elf_multiple_build_ids')
    return {'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),
            'identity':{'class':64,'endianness':'little','type':typ,'machine':machine,'version':version,
                        'osabi':ident[7],'abi_version':ident[8]},
            'build_id':build_ids[0] if build_ids else None,'sections':inventory}


def _content(section):
    return {k:section[k] for k in ('type','flags','size','sha256')}


def compare_elf(original, vendored):
    """Compare identity, build ID, executable sections and read-only constants.

    A matching result does not certify a reproducible build or identical bytes
    outside those sections. Every section difference remains in the report.
    """
    a, b = inspect_elf(original), inspect_elf(vendored)
    left, right = ({s['name']:s for s in x['sections']} for x in (a,b))
    exec_a = {n:_content(s) for n,s in left.items() if s['flags'] & 4}
    exec_b = {n:_content(s) for n,s in right.items() if s['flags'] & 4}
    executable = (bool(exec_a) and any(s['size'] for s in exec_a.values())
                  and all(s['sha256'] for s in exec_a.values()) and exec_a == exec_b)
    rodata = ('.rodata' in left and '.rodata' in right and left['.rodata']['size'] > 0
              and left['.rodata']['sha256'] is not None
              and _content(left['.rodata']) == _content(right['.rodata']))
    build = bool(a['build_id']) and a['build_id'] == b['build_id']
    identity = a['identity'] == b['identity']
    differences = []
    for name in sorted(set(left)|set(right)):
        first, second = left.get(name), right.get(name)
        if first != second:
            differences.append({'name':name,'original':first,'vendored':second,
                                'content_equal':bool(first and second and _content(first)==_content(second))})
    return {'schema_version':1,'kind':'static-elf-content-comparison','match':bool(identity and build and executable and rodata),
            'identity_match':identity,'build_id_match':build,'executable_sections_match':executable,
            'rodata_match':rodata,'full_binary_identical':original==vendored,
            'original':a,'vendored':b,'section_differences':differences,
            'limitations':['This is static data inspection, not binary execution, signature verification or a reproduced build.',
                           'Match covers identity/build ID/executable sections/.rodata; other section differences remain explicit.']}
