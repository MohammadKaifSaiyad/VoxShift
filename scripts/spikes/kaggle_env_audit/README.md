# Private Kaggle environment audit

Phase 0 throwaway evidence collection under D-94. This builds the existing sixteen
explicit runtime pins and exact Chatterbox source revision in private Kaggle
scratch. It downloads no standalone TTS weights and runs no inference or ML
imports. Package-bundled assets, wheels, environments and caches stay in scratch.

Version 2 completed on 2026-11-06 and its returned evidence passed local checks:
94 original artifacts, 96 distributions and all 14 D-94 artifacts verified.
See `docs/audits/2026-11-06-tts-environment.md` from the repository root and
`out/run2/audit.json`. Q-51 records new bundled-component and provenance gaps;
successful collection is not runtime clearance or permission for inference.

The launcher requires Linux x86_64, a Tesla T4 at GPU0, at least 12 GiB free scratch,
and a new direct child of `/kaggle/working` for outputs. Children see only GPU0.
All stages share a 1,120-second deadline within the 1,200-second session allowance;
explicit artifact downloads are capped at
6 GiB, individual artifacts at 2 GiB, returned JSON/text at 32 MiB. It drops secret
environment variables, confines caches to scratch and removes scratch on normal
success and failure. A platform hard kill can prevent cleanup; remote lifecycle
cleanup still needs separate tracking.

The child environment preserves the host's `LD_LIBRARY_PATH` so `nvidia-smi`
can find Kaggle's existing NVML driver library. It does not inherit `LD_PRELOAD`
or `PYTHONPATH`, install a driver, or export the host environment. The run report
records only whether the driver search path was preserved. Run 1 stopped at this
preflight with exit code 12 before any package download. Version 2 passed with
the host search path preserved.

The exact D-94 wheel names and publisher hashes are checked against the embedded
approved evidence before installation. All original artifacts are downloaded and
hashed independently. Changed/new NVIDIA packages and excluded TTS distributions
are refused. Installation uses local verified artifacts with no dependency fetch
or build isolation. Source archives and the built Chatterbox wheel receive hashes;
source revision identity is recorded, without claiming a publisher archive hash.

Pinned uv 0.12.10 and pip 26.3 are audit tools. uv/setuptools release metadata and
wheel hashes are captured remotely; uv executable and notices are extracted only
from its verified wheel. Managed Python's executable hash/version are recorded,
but its distribution and system-library provenance remain an explicit audit gap.
pip resolution and uv-managed Python network bytes are not counted by the explicit
download counter; these remain bounded by the shared deadline and free-space checks.
No raw installation logs, binaries, media or references leave scratch.

The collector reads installed metadata, RECORD hashes, native-file identities and
bounded license notices via Python `-S`. Completed collection means evidence was
gathered; license flags still need human review and this does not select a model,
clear production packages or complete Phase 0.

Remote entry point (do not run on the Mac):

```text
python -S run_audit.py --output /kaggle/working/voxshift-env-audit \
  --policy /tmp/embedded/d94-evidence.json --collector /tmp/embedded/collect_env.py
```

Use the packaging helper and main-agent submission review to upload a script with
these exact inputs. Keep metadata private with no attached sources or secrets.
Verify returned privacy/source identity and all output file sizes/hashes before
reviewing evidence. Do not attach old footage, consent material or TTS references.

Local model-free checks:

```text
python3 -S -m unittest discover -s tests/spikes -p 'test_kaggle_env_*.py' -v
```
