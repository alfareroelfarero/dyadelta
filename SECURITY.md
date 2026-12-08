# Security

This is research software, not a hardened production decoder. The measured VQ-Bench adapters assume trusted model/code inputs and may panic on malformed input. The separate standalone crate implements input validation, but has not passed a native robustness/security audit. Use trusted data and resource limits.

Report vulnerabilities privately through GitHub private vulnerability reporting if enabled or contact the owner privately. Never post credentials or confidential dataset material in an issue. The standalone crate has no external dependencies; the integration uses the upstream locked dependency graph and still requires a license/advisory review.

Do not publish the private development history. A clean snapshot and explicit rights clearance are required before redistribution.
