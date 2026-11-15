# Q-49: narrow runtime-license policy amendment

**Status: approved on 2026-11-03 as D-94; applied to SPEC §4.4.** The owner selected
“Approve the narrow exception (Recommended)” after reviewing this proposal.
The scope below is policy eligibility only; the full environment/artifact audit
remains required. Evidence and limitations are in
[the runtime terms review](../audits/2026-11-02-runtime-terms.md) and
[the exact artifact inventory](../audits/2026-11-02-runtime-license-evidence.json).

## Approved decision

Allow the reviewed NVIDIA runtime dependencies and GCC runtime components with
exception 3.1 for the owner's private Kaggle execution, subject to the conditions
below. This makes the runtime policy consistent with D-93's NVIDIA reference
while keeping ordinary GPL application packages excluded.

The initial NVIDIA scope is the **13 exact package/version/wheel entries** in
the evidence inventory, required by `torch==2.6.0` on Linux x86_64. The initial
GCC scope is the exception-covered `libgfortran` components in the recorded
NumPy 1.26.4 Linux CPython 3.11 wheel. This is policy eligibility for environment
building and testing, not full runtime clearance.

Conditions:

1. Use unmodified upstream artifacts, installed directly on the owner's private
   remote NVIDIA host, subject to each component's applicable delivered and
   separately governing terms. Retain notices and record exact artifacts and
   term hashes. For NCCL, retain its delivered BSD-style notice and comply with
   applicable archived binary-SLA conditions; do not silently resolve that
   discrepancy in favor of the less restrictive text.
2. Keep runtime binaries out of the repository, VoxShift releases/containers,
   saved notebook outputs and returned result bundles. This approval covers
   remote installation/execution; redistribution needs separate review. The
   host-managed GPU driver is recorded as an external prerequisite, with no
   authorization here to install, modify or redistribute drivers.
3. Permit only GCC runtime components bearing the copyright holder's exception
   notice, with their applicable conditions checked and recorded. The policy
   allowance is `GPL-3.0-or-later WITH GCC-exception-3.1`, not ordinary GPL.
   `libquadmath` stays under the existing LGPL rule. No source/build changes or
   binary redistribution are approved by this allowance.
4. Recheck changed versions, wheel identities and terms before use; a new
   component or materially different license/usage scope goes back to the owner.
   Do not treat the `nvidia-*` prefix or a classifier as a blanket allowlist.
5. Complete the resolved environment, bundled-license and offline audit before
   claiming a production provider is cleared. Preserve the commercial-safe
   model gate, exclusions of `pykakasi`, `gradio`, `spacy-pkuseg`, real watermark,
   consent requirements and Kaggle personal-use boundary.

## Exact SPEC §4.4 change applied under D-94

The existing package-policy bullet is retained, with the following inserted
immediately after it:

> Two narrow runtime exceptions apply to the private remote execution profile.
> The reviewed NVIDIA runtime dependencies of PyTorch and GCC runtime libraries
> carrying `GPL-3.0-or-later WITH GCC-exception-3.1` may be used unmodified under
> their applicable terms. The initial scope is the exact thirteen NVIDIA wheels
> and exception-covered NumPy 1.26.4 Linux `libgfortran` components recorded in
> `docs/audits/2026-11-02-runtime-license-evidence.json`; that evidence is not an
> environment lock or production clearance. Record verified full artifact hashes,
> component identities, license/exception notices and applicable conditions in
> the environment audit. Install directly from upstream on the owner's private
> NVIDIA execution host; retain notices and keep binaries out of VoxShift
> distributions, containers and result/saved-output bundles. The host-managed
> driver is an external prerequisite, not redistributed by VoxShift. Review
> changed artifacts/terms before use and escalate new components or materially
> different license/usage scope to the owner. Redistribution requires separate
> review. Ordinary GPL application dependencies remain prohibited in runtime;
> the existing LGPL rule and the TTS exclusions below remain in force.

D-94 was recorded **before** this text was applied. Q-49's policy question is
closed; AGENTS.md, CLAUDE.md and the Phase 0 handoff/plan follow the amended rule.
The runtime audit and Phase 0 remain unfinished. The next concrete task is the
[bounded remote environment/license report](../../scripts/spikes/kaggle_env_audit/PLAN.md),
followed by eligible model comparisons after the remaining gates pass. No local
model installation or execution is introduced.

## Why owner approval was required

Before D-94, SPEC §4.4 permitted only permissive/MPL/LGPL runtime packages and kept
GPL dev-only. The Phase 0 plan's owner-directed workflow explicitly lists
“licensing exceptions” among choices taken to the owner. D-93 adopted the
execution architecture but did not record these two exceptions. The owner's
explicit Q-49 answer supplies the approval recorded in D-94.
