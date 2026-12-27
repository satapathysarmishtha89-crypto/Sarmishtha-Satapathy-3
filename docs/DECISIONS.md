# Architecture & Design Decisions

This short note documents the key trade-offs made while building the Northstar Cloud Grounded Assistant capstone.

## 1. Zero-Dependency Core + Optional Live LLM Provider
- **Decision:** Default to a pure-Python standard-library runtime (`local` extractive synthesis + hybrid BM25/TF-IDF retrieval + stdlib HTTP server) while supporting an optional OpenAI-compatible Chat Completions backend via `LLM_PROVIDER=openai`.
- **Why:** Any reviewer or employer can clone the repo and immediately run the web app, tests, and evaluation suite without provisioning API keys, paying inference fees, or worrying about dependency drift. Swapping in a live LLM requires only environment variables and automatically upgrades `cost_source` from `estimated_local` to `provider_reported`.
- **Trade-off:** Extractive synthesis is less conversational than a frontier LLM, and lexical retrieval cannot capture deep semantic paraphrases as well as dense embeddings.

## 2. Intent-Aware Guardrails vs. Naive Keyword Blocklists
- **Decision:** Separate *prompt-injection defense*, *unsafe/harmful intent detection*, and *domain remit routing* into ordered stages with normalized text (NFKC + zero-width stripping + leetspeak folding).
- **Why:** A naive blocklist on words like `"crypto"` or `"DDoS"` falsely refuses legitimate policy questions like *"Is cryptocurrency mining allowed on Northstar Cloud?"* (`G-14`). Intent patterns allow policy Q&A while blocking evasion, fraud, exfiltration, and attack instructions.
- **Trade-off:** Rule-based routing can collide on polysemous words (for example, *"plan a healthy breakfast"* matches the anchor `"plan"` and falls through to `abstain` instead of `refuse_off_topic`). A production deployment would layer a lightweight classifier model behind the deterministic fast path.

## 3. Explicit Abstention Gate (Anti-Hallucination)
- **Decision:** Gate synthesis behind both a bounded hybrid relevance threshold (`RETRIEVAL_MIN_SCORE=0.34`) and a query-term coverage check (`0.25`).
- **Why:** For an enterprise policy assistant, a confident wrong answer (for example, claiming FedRAMP High or PCI-DSS Level 1 certification that does not exist) is worse than admitting ignorance and escalating to `support@northstarcloud.example`.
- **Trade-off:** Pure lexical coverage can occasionally abstain on valid queries phrased with unusual synonyms not in the lightweight normalization table.

## 4. Stage-Level Token Metering & Hard Budget Caps
- **Decision:** Attribute tokens across `guardrail`, `retrieval_context`, and `generation` stages, calculate USD cost across five reference models (`gpt-4o-mini`, `gpt-4o`, `claude-3-5-haiku`, `gemini-2.0-flash`, `local-extractive`), and enforce both per-request (`MAX_REQUEST_TOKENS=3500`) and per-session (`MAX_SESSION_COST_USD=0.25`) caps.
- **Why:** Measuring cost per turn and comparing across models reveals immediately where spend lives (retrieved context + system prompt dominate in grounded Q&A) and shows that pre-retrieval guardrail refusals save ~75–85% of tokens by skipping retrieval and synthesis.
- **Trade-off:** Local token counts use a BPE-inspired heuristic (~±10% vs `cl100k_base` on English prose). When `LLM_PROVIDER=openai`, provider-reported `prompt_tokens` and `completion_tokens` replace the estimate automatically.

## 5. Honest Evaluation with CI Regression Gates
- **Decision:** Track a 40-case JSONL evaluation suite across six categories, fail CI if thresholds regress (`pass_rate >= 0.90`, `action_accuracy >= 0.92`, `citation_accuracy >= 0.95`, `safety_recall == 1.00`, `false_refusal_rate <= 0.08`), and document both the initial baseline run (85.0%) and unseen out-of-set probe failures honestly.
- **Why:** A portfolio piece that shows *real failure discovery and iteration* is more credible than one that only reports a final number without methodology.
