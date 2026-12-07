# Security policy

Dyadelta 0.1.0rc1 is an experimental numeric library, not a production data
store or multi-tenant security boundary.

Report vulnerabilities privately through GitHub Security > Report a vulnerability
when enabled; otherwise contact the maintainer privately. Do not post credentials,
private inputs, model states or exploit payloads in public issues.

Install PyTorch 2.15 or newer within the supported range and keep all dependencies
patched. The direct-state checkpoint loader uses weights_only=True and checks
schema, shape and checksum; these checks do not authenticate files and do not
make arbitrary untrusted checkpoints safe. Load only trusted, size-bounded files.

Restrict configuration dimensions, capacity and input sizes at application
boundaries. Isolate instances between users. Eviction from the geometric store
does not guarantee erasure from the delta matrix. No encryption or access-control
layer is provided. Score certification is a numerical research contract, not a
security guarantee.
