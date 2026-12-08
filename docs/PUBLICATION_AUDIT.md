# PRIVATE — prepublication audit, 2026-12-08

Do not include this document in the public snapshot. Source audit scope: main at `f6e958e199991bc53b7f53251ed67de3a7d1772e`, 95 tracked regular files and 10 reachable commits. The private development repository must remain private.

## Findings and completed actions

| Area | Evidence / action | Status |
|---|---|---|
| Active tree | Retrieved all 95 file contents for inventory, format/structure inspection and common credential-pattern checks; focused manual review of code, evidence, documentation and CI. Not a comprehensive line-by-line security proof. | Reviewed |
| Reachable history | Enumerated all 10 commit trees, scanned 177 unique blobs (95 current and 82 additional historical versions) for common secret patterns. No matching credential signatures observed. Scope excludes unknown refs, unlisted tags, issue/PR contents, server caches and unrecognized secret formats. | History not cleared for publication |
| Confidential scope | Older commits retain Python controller, associative memory, geometric/hybrid memory and related research files that are no longer in the active tree. Merely switching visibility would expose that history. | Critical; use clean export |
| Real-data evidence | Recomputed 40 SHA-256 checks (16 result, 16 config, eight merged files) from supplied diagnostics ZIP. All matched. All 32 individual result/config Git blob IDs match remote. Historical notebook, two embedded Rust sources and three aggregate JSON identities also match. | Passed |
| Candidate source | Reconstructed exact archived adapter from historical Next source, audited renaming/header and appended contract tests; matched Git blob 4f4b039b3ac96c2bdfd72db6b7a0f33c7d2e69c7. | Passed |
| Candidate native tests | Supplied preflight archive CRC valid; 287 passed, one ignored, no failures, successful release build and 10 synthetic dataset smokes at pinned fork revision. Recorded binary hash matches current run provenance. | Supplied execution evidence |
| Fresh builds | Local Rust/Cargo absent; network DNS resolution for static.rust-lang.org failed. Existing GitHub Actions runs failed without usable job steps/logs; root cause unknown. | Open |
| Verification tooling | Strengthened candidate verifier to check SHA manifest, exact adapter blob, config protocol, labels and CSV fields. Executed byte-identical verifier on original result/config bytes, exact reconstructed adapter, and locally derived summary/provenance fixture. All 16 runs passed; modified JSON rejected. | Local fixture passed; remote CI pending |
| CI | Split evidence-only, exact current adapter native, historical adapter jobs. Include candidate verifier; retain standalone platform matrix; disable checkout credential persistence. CI success not claimed. | Configuration improved |
| Documentation | Corrected non-unit evaluation scope, near-pole caveat, current adapter vs historical vs standalone distinction, test evidence, licensing and release status. Seven relevant Markdown files checked for local link targets; none missing. | Updated |
| Licenses | Apache-2.0 and NOTICE match fork; MIT matches pinned upstream. Original source repository still declares all rights reserved. Rights and redistribution review cannot be inferred from copied license texts. | Explicit owner clearance required |
| Clean export | Manifest enumerates exactly 97 reviewed files by Git blob and size; no old history, private audit or unrelated documentation review. All regular files. Export script tested on synthetic two-commit repository: deterministic output, excluded deleted historical and untracked files, refused overwrite, rejected changed tracked file. Actual private checkout export not executed in this environment. | Prepared, not yet published |

No benchmark source or original result/config bytes were changed. The new documentation and evidence verifier do not establish standalone Rust compilation, full reproducibility or scientific superiority.

## Release procedure (private)

1. Confirm copyright authority, all contributors' consent where necessary, third-party and dataset redistribution terms, and author spelling. Do not remove attribution.
2. Run the evidence and native CI jobs on the reviewed commit. If standalone remains unverified, keep it explicitly experimental or omit it in a separately reviewed manifest.
3. Clone the private repository locally and run the offline export (Python 3.9+ and Git):

```sh
python3 scripts/export_public_preview.py --output ../Dyadelta-v0.1.0-rc.3-research-preview.zip
```

The script verifies the reviewed tracked blobs and writes a history-free archive; it does not push, create a release, make a repository public, or imply redistribution authorization. Review the resulting ZIP and rerun secret scanning on the export. Create a fresh repository from the extracted files with a new initial commit, not a branch/fork of this private repository. If the desired public slug is dyadelta, preserve the current private repository under a different name first (explicit owner action). Do not force-push or merely change visibility.

4. Publish as research preview, not production stable release. The two missing datasets, raw captures and unmatched candidate counts are disclosed. Independent replication and multi-seed comparisons are scientific follow-up, not completed claims.

The public fork already contains the selected adapter; this does not establish all copyright clearance or authorize disclosure of the private ancestry. Keep this audit, the export manifest and script private.
