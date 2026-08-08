# Security Policy

## Supported versions

Security fixes are applied to the latest released minor version of PaperClaw.
Users should reproduce a report against the newest available release before
submitting it.

| Version | Supported |
| --- | --- |
| 0.2.x | Yes |
| Earlier versions | No |

## Reporting a vulnerability

Please do not disclose suspected vulnerabilities in a public issue. Use the
repository's **Security → Advisories → Report a vulnerability** flow to submit
a private report. If private vulnerability reporting is not enabled, contact a
maintainer privately and ask for a secure reporting channel without including
exploit details in the initial message.

Include the affected version, operating system, configuration, reproduction
steps, expected and observed behavior, and a minimal proof of concept. Remove
API keys, private corpora, query contents, and evaluation logs before attaching
diagnostics.

We aim to acknowledge a complete report within three business days and provide
an initial assessment within seven business days. Timelines for remediation and
disclosure depend on severity and release complexity. Please allow maintainers
reasonable time to prepare and distribute a fix before public disclosure.

## Secrets and local data

PaperClaw reads provider credentials from environment variables. Keep secrets
in a local `.env` file or a secret manager; never commit credentials to YAML,
source files, examples, logs, or issue reports. Revoke and rotate any credential
that may have been exposed.

Paper corpora, runtime sidecars, caches, and evaluation logs may contain private
or licensed material. Review and redact these artifacts before sharing them.
Run local embedding, reranking, and vector-database services on trusted
interfaces, and do not expose them to untrusted networks without authentication
and transport security.
