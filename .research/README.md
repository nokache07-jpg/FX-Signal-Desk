# K FX Signals Research Registry

This directory contains the research system's local memory and the public K-SMC
baseline reference. Dynamic source metadata, extracted concepts, experiment
reports, generated strategy candidates and imported source text are local-only
by default and are excluded from Git. The baseline candidate file remains
version-controlled as a reference.

## Collections

- sources/ — source metadata, attribution and processing permissions.
- content/ — imported text, stored by SHA-256 content hash.
- concepts/ — extracted ideas linked to source evidence.
- candidates/ — versioned strategy hypotheses and structured rule specifications.
- experiments/ — immutable backtest, validation and paper/shadow reports.

## Import and privacy rules

- Imported text is stored under .research/content/; do not commit it.
- Source metadata and derived research records are ignored by Git by default.
- Do not import passwords, API tokens, private account data or other secrets.
- A local file is treated as user-provided material. Only import material you are entitled to use.
- A webpage with unknown or restricted permission is registered as metadata only; its content is not fetched.
- Public visibility is not the same as permission to reproduce or process material. The operator is responsible for confirming the applicable rights, licenses and terms.
- The web importer accepts only public HTTPS pages, HTML or plain text, with strict size/time limits and no redirects. It does not download video/audio or bypass logins/paywalls.
- PDF extraction requires optional pypdf and extracts embedded text only; it does not perform OCR.

The application creates collection directories when the first record is saved.
The content directory is created on first successful import.
