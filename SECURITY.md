# Security Policy

We take the security of `context-clipper` seriously. As a zero-dependency, lightweight memory management library for LLM agents, our design prioritizes supply-chain security and execution safety.

## Supported Versions

Only the latest major release branch receives active security updates.

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |
| < 0.1.0 | :x:                |

## Reporting a Vulnerability

If you discover a potential security vulnerability in `context-clipper`, **please do not open a public GitHub issue**. 

Instead, please report it through one of the following channels:
1. **GitHub Private Vulnerability Reporting**: Go to the **Security** tab of our [GitHub Repository](https://github.com/lalPratheesh/context-clipper/security/advisories) and click **Report a vulnerability**.
2. **Direct Contact**: Contact the repository maintainer directly via GitHub profile email or message.

You should receive an acknowledgment within 48 hours. We will investigate the issue and coordinate a fix and advisory release promptly.

---

## Architecture & Security Highlights

`context-clipper` is built from the ground up with industrial security best practices:
- **🔒 Zero Supply-Chain Risk**: Built using 100% Python standard libraries (`heapq`, `dataclasses`, `functools`). No transitive dependencies or bloated frameworks.
- **🚫 No Network Access or Telemetry**: The library never makes network calls, collects telemetry, or transmits prompt data outside your local environment.
- **🛡️ Denial of Service (DoS) & Memory Protection**: Enforces strict token budgets and uses efficient $O(N \log K)$ heap sorting to prevent memory exhaustion or CPU lockup when handling massive message histories.
- **⚡ Safe Data Handling**: Does not use `eval()`, `exec()`, or unsafe serialization (like `pickle`). Safely parses strings and structured dictionaries matching standard OpenAI/Anthropic schemas.
