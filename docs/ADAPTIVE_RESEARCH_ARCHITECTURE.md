# K FX Signals — Adaptive Research Architecture

## Direction

K FX Signals is moving from a single fixed strategy decision path toward a research-driven system that can discover, formalize, test and compare multiple strategy hypotheses.

The current K-SMC scanner and its Telegram delivery path remain intact during the transition. K-SMC is retained as a baseline candidate, not treated as a permanent source of truth. New research code must not silently alter live signals.

## The system is split into two isolated planes

### 1. Research plane

1. **Source acquisition and registry** — imports user-provided transcripts and supported local documents, plus explicitly permitted public HTTPS HTML/text pages. It records stable IDs, attribution, hashes and processing permissions. It does not yet fetch video/audio transcripts from platforms.
2. **Knowledge extraction** — sends permitted, hash-verified source text to an explicitly configured OpenAI-compatible model endpoint; extracts concepts, claims, descriptive candidate rules, uncertainties and within-source contradictions. Exact evidence excerpts are checked against the source and stored with character/line offsets. Output remains unreviewed; no strategy or signal is created.
3. **Strategy specification** — translates ideas into versioned, structured hypotheses covering market context, setup, entry, risk, exits and invalidation. Natural-language notes are not treated as executable code.
4. **Strategy lab** — runs repeatable experiments using historical data and realistic spread, slippage and commission assumptions.
5. **Market feedback** — paper/shadow tests candidates and records outcomes, market context and execution assumptions.
6. **Research memory** — stores sources, concepts, candidate versions and experiment reports as traceable records.

### 2. Signal plane

The signal plane consumes only approved, versioned strategy implementations. A research model cannot edit the live scanner or activate its own candidate. Candidate selection by market regime comes later, after multiple candidates have passed independent validation.

## First engineering milestone: research foundation

The first implementation adds:
- typed validation for source, concept, candidate and experiment records;
- explicit processing-permission metadata for sources;
- an atomic, file-based registry that can be reviewed and version-controlled;
- immutable, version-keyed strategy candidates and experiments with referential integrity;
- a conservative experiment screen for sample size, expectancy, profit factor, drawdown, transaction costs, look-ahead checks and walk-forward checks;
- a CLI for registering sources/candidates/experiments and checking the registry.

The source-acquisition layer now imports user-supplied TXT/Markdown/CSV/JSON/SRT/VTT/HTML/DOCX and text-based PDF files (PDF extraction requires optional pypdf and performs no OCR). It can fetch public HTTPS HTML/plain-text pages only when the operator explicitly records an applicable processing permission. It rejects redirects, non-public destinations, non-text responses and oversized downloads. It does not log in, bypass paywalls, download video/audio, or obtain platform captions automatically. Imported text is stored in a Git-ignored local content store; dynamic source metadata and research records are also Git-ignored by default. This milestone still does not call a language model, compile strategy rules or change live signal decisions.

## Research integrity rules

- Publicly viewable does not automatically mean freely reusable. A source is not processable until its permission status is explicitly recorded as public domain, open-licensed, licensed, user-provided or permission-granted.
- Every extracted concept must point to one or more registered source IDs and, where applicable, evidence excerpts with locations.
- Strategy candidate versions are stored as distinct immutable records; experiments must identify the exact candidate version they tested.
- AI-generated claims, strategy ideas and market-derived observations remain hypotheses until tested.
- Training, validation and out-of-sample results must be separated chronologically. No result may be promoted from training performance alone.
- Backtests must account for transaction costs and conservative fills. Tests for look-ahead and data leakage are mandatory.
- A passing statistical screen only makes a candidate eligible for independent review. It does not prove future profitability or activate a live strategy.
- A candidate must have a versioned executable adapter and separate paper/shadow evidence before it can be considered for signal-plane use.
- Research outputs and live decisions must be auditable and rollback-capable.

## Current status

| Component | Status |
|---|---|
| Market data, historical backtesting and strategy modules | Existing foundation; coverage and realism still need auditing |
| K-SMC signal scanner and Telegram delivery | Existing live signal path; preserved during migration |
| Source registry and permission-aware metadata | Foundation added |
| Attributed concept registry | Foundation added |
| Structured strategy candidate registry | Foundation added; K-SMC baseline registered |
| Experiment records and screening gate | Foundation added |
| Local transcript/document import and permission-gated HTTPS text-page import | Implemented; platform video/audio transcript fetching is not implemented |
| AI concept extraction and within-source conflict analysis | Implemented as evidence-checked, unreviewed extraction; model endpoint must be configured |
| Strategy compiler / execution adapters | Not implemented |
| Automated experiment orchestration | Not implemented |
| Paper/shadow learning loop | Not implemented |
| Regime-aware validated strategy selection | Not implemented |

## Next milestones

1. **Source acquisition:** first adapters are implemented for local documents/transcripts and permission-gated HTTPS text pages. Platform-specific video/audio transcript adapters remain future work.
2. **Knowledge extraction:** connect an explicitly configured model/provider, request structured outputs, store evidence spans and flag conflicts for review.
3. **Strategy DSL and adapters:** define a safe, typed rule language and compile only supported features into executable candidate adapters.
4. **Experiment orchestration:** evaluate strategy versions on chronologically separated data, with cost models, walk-forward tests and immutable reports.
5. **Paper/shadow learning:** observe candidates on live market data without placing orders; compare expected and realized outcomes.
6. **Adaptive selection:** compare only validated candidates by symbol, timeframe and detected regime; retain a safe fallback and rollback mechanism.

## Commands

    python -m fxbot.research status
    python -m fxbot.research source add --type video --title "Example lesson" --locator "https://example.com/video" --permission unknown
    python -m fxbot.research source import-file --file lesson.vtt --type transcript
    python -m fxbot.research source import-url --url https://example.com/article --permission open_license\n    # Configure KFX_LLM_BASE_URL, KFX_LLM_MODEL and optionally KFX_LLM_API_KEY\n    python -m fxbot.research extract src_... 
    python -m fxbot.research candidate validate candidate.json
    python -m fxbot.research experiment gate experiment.json

The registry is stored under .research by default. Records are JSON files organized by collection. Extraction requires an operator-configured OpenAI-compatible endpoint; there is no bundled model or hidden paid API. A local Ollama-compatible endpoint can be used without an API key. Imported source text is sent to the configured endpoint, so only process material that the operator is authorized to submit to that provider. Extractions remain in needs_review status and their candidate rules are never executable. Each evidence quote must exactly match the imported source. A quote proves attribution only, not truth or profitability.
