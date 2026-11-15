# Q-51: private static OpenMP comparison — 2026-11-07

**Result: the section comparison passed.** Torch's bundled OpenMP library and
the CentOS original have the same ELF identity, GNU build ID, all four executable
sections and `.rodata`. Their full file hashes differ. This supplies direct
content evidence for the source/metadata chain in the
[Torch report](2026-11-07-q51-torch.md); it is not a runtime scope approval.

## Scope and execution

Private notebook
[`voxshift-binary-audit`](https://www.kaggle.com/code/mohammadkaifsaiyad/voxshift-binary-audit),
version 1, used Kaggle CPU with GPU/TPU disabled and no attached inputs. The
uploaded source hash, privacy, accelerator flags and empty source lists were
verified independently by pulling the remote source/metadata. Standard-library
code read two archives as data; no package installation, inspected-binary
execution, library loading, model download or inference occurred. The Mac
received JSON and a status log only.

| Measurement | Result |
| --- | --- |
| Complete Torch wheel | 766,715,424 bytes; published SHA256 verified |
| Complete CentOS libgomp RPM | 162,384 bytes; repository SHA256 verified |
| Total explicit download | 766,877,808 bytes, below the 1 GiB cap |
| Remote audit time | 9.679 seconds; excludes queue, launch and result transfer |
| Returned files | Two JSON reports and one log, 33,169 bytes total |
| Normal-exit archive/source scratch cleanup | Both reported successful |
| Local verification | Source/module identities, pinned hashes, comparison fields, section inventories and returned-file hashes passed |

The remote audit used the host's standard Python without installing an
interpreter. It was static inspection, not a Python 3.11 provider or CPU/GPU
performance test. The log contains unrelated platform notebook-conversion
warnings after the audit completed; they did not change the comparison result.

## Byte identities and differences

| File | Bytes | SHA256 |
| --- | ---: | --- |
| RPM archive | 162,384 | `ff6bf383a58e6a53b3ad221d5a41bb71ce18345c17b38ff05775b11df298b76c` |
| Torch wheel | 766,715,424 | `7979834102cd5b7a43cc64e87f2f3b14bd0e1458f06e9f88ffa386d07c7446e1` |
| RPM `usr/lib64/libgomp.so.1.0.0` | 154,840 | `a34b323345bf3adaaf328c7b59be88cd8b197718c318847ed4be7e7b473747d0` |
| Wheel `torch/lib/libgomp-a34b3233.so.1` | 169,113 | `aa9c09dd9d3b8f42b355048284f2894f1b4023f676843a69084276e754914206` |

The RPM member's complete digest matches the previously inspected RPM header.
Both libraries are ELF64 little-endian x86_64 shared objects. GNU build ID:
`5f4fb88af97be3ecacc71363136bb015b2a07119`. All 29 section names agree.
The `.init`, `.plt`, `.text`, `.fini` and `.rodata` content hashes, sizes, types
and flags match. Only `.dynsym`, `.dynstr` and `.dynamic` have different content
hashes. Seven further sections have changed location/metadata while their
content hashes match; every difference is preserved in the JSON report.

These differences are consistent with PyTorch's documented library-name/RPATH
repair. This is an inference from the recipe and observed sections; the audit
did not replay the repair or reconstruct the entire wheel library byte-for-byte.
It also did not check the RPM's GPG signature, independently reproduce the
upstream build or certify every compiled dependency. The retained GCC source
notices remain source notices, not notices supplied inside the Torch wheel.

## Evidence and checks

- [Submission receipt](../../scripts/spikes/kaggle_binary_audit/out/run1-submission.json)
  pins source `5b61bd459305092006896001757f318925035725fcac035ec238a64fb4764401`
  and both reviewed modules.
- [Remote comparison](../../scripts/spikes/kaggle_binary_audit/out/run1/voxshift-binary-audit/comparison.json)
  records archive/member hashes, every ELF section and limits.
- [Launcher receipt](../../scripts/spikes/kaggle_binary_audit/out/run1/voxshift-binary-audit/launcher.json)
  records successful exit and source scratch cleanup.
- [Local verification](../../scripts/spikes/kaggle_binary_audit/out/run1-verification.json)
  records all returned-file hashes and recomputes the comparison from the section
  inventories. Binary bytes were not independently downloaded to the Mac.
- The complete stdlib spike suite passed **112 tests**, including 12 synthetic
  RPM/CPIO/ELF parser tests and five runner checks. No application/model test ran.

The next step is the concrete, unapproved
[eager TTS trial proposal](../proposals/2026-11-07-eager-tts-trial.md). It names
the extra GCC components and the proposed omission of Triton separately.
Q-51 and the pause on new inference remain in effect pending the owner decision
and the proposed execution checks. No spec amendment or new decision was made.
