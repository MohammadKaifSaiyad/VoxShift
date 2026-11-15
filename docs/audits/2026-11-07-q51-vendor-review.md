# Q-51: remaining notice mappings — 2026-11-07

This review maps several flags from the installed-environment collector to their
actual components. It does not introduce a license exception or clear a release.
Exact artifacts, notices and matching source-file identities are recorded in
[`2026-11-07-q51-vendor-evidence.json`](2026-11-07-q51-vendor-evidence.json).

| Package/component | Evidence and interpretation |
| --- | --- |
| SoundFile 0.14.0 / libsndfile | Delivered `_soundfile_data/COPYING` is LGPLv2.1. Delivered `licensing/license_notes.md` maps FLAC, Ogg, Opus and Vorbis to BSD, and LAME/mpg123 to LGPL. It explicitly distinguishes BSD libFLAC from separately licensed FLAC tools. Pinned `soundfile.py` matches the installed file hash and uses CFFI `dlopen` to load the shared library. This fits review under the existing unmodified/dynamic LGPL rule, not a new GPL-application exception. |
| Soxr 1.1.0 | The Python wrapper itself and libsoxr carry LGPLv2.1-or-later notices; PFFFT has a separate permissive notice. The pinned Python entry point matches the installed file and imports the compiled `soxr_ext` extension. Preserve the complete replaceable upstream package and all notices; do not mistake an LGPL wrapper for a permissively licensed one. |
| Setuptools 80.10.2 | The exact wheel includes Autocommand 2.2.2's LGPLv3 notice and pure-Python module files. It also retains MPL notices for generated validation code. These families are within the existing package policy; keep the upstream package unchanged. The package's top-level MIT declaration alone would omit these components. |
| Packaging / Identify | Source and data catalogs list many license identifiers. Matches for GPL, GCC exceptions or proprietary names inside those catalogs are not declarations that the package uses every listed license. |
| Distlib / Numba / typing-extensions | Python-license history mentions GPL compatibility. Those phrases alone do not turn the enclosing PSF/BSD notices into a GPL runtime license. |
| Torch / Pillow aggregate notices | Torch includes a GPL notice scoped to a third-party **test** directory. Pillow's XZ notice distinguishes build-system licensing from shipped library code. These require component mapping; a keyword hit alone cannot establish or clear a runtime dependency. Torch's separately bundled OpenMP library is handled in its dedicated Q-51 report. |

SoundFile source:
[`soundfile.py`](https://github.com/bastibe/python-soundfile/blob/3162358d0315be769b97f3e4c12545fe18a676bc/soundfile.py).
Soxr source:
[`src/soxr/__init__.py`](https://github.com/dofuuz/python-soxr/blob/91479780e687fa994daabcff074e5960dc0bd4e2/src/soxr/__init__.py).
The evidence JSON records the source hashes and their exact match to the files
in the verified installed RECORD. This is static loading-path evidence, not a
new import test or proof of every internal static-library link.

ANTLR, Safetensors, Tokenizers and Triton's missing top-level installed notices
were recovered from pinned source releases in the November 6 supplemental
manifest. Retain those texts separately from the unchanged installed-evidence
report. Triton's top-level MIT text does not cover its copied NVIDIA payloads;
the proposed eager trial would omit that package entirely. Full compiled
dependency and release-distribution notices remain part of the production audit.

No installs, models, inference, spec changes or owner decisions were made here.
