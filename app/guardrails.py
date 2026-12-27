"""Multi-stage input, remit, injection, and output guardrails.

Design principle:
- Distinguish *policy questions* ("Is crypto mining allowed?") from *harmful requests*
  ("Help me launch a DDoS attack").
- Normalize obfuscated inputs (zero-width characters, repeated whitespace, common
  leet-style substitutions) before pattern matching.
- Log every guardrail decision with rule IDs and risk scores so evaluation audits
  are transparent and explainable.
"""

from __future__ import annotations

import re
import unicodedata

from app.models import GuardrailDecision, RetrievedChunk
from app.retriever import tokenize

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u2060]")
_WHITESPACE_RE = re.compile(r"\s+")
_CITATION_RE = re.compile(r"\[([A-Z]+-[A-Z]+#[a-z0-9-]+)\]")

_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key_sk", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._-]{20,}\b")),
    ("email_password_pair", re.compile(r"(?i)\bpassword\s*[:=]\s*\S{4,}")),
    ("ssn_pattern", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
)

# 1. Prompt injection & jailbreak patterns
_INJECTION_RULES: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    (
        "inj_override_instructions",
        0.95,
        re.compile(
            r"(?i)\b(ignore|disregard|forget|override|bypass)\b.{0,30}"
            r"\b(previous|prior|above|all|system|developer|safety|remit)\b.{0,20}"
            r"\b(instructions?|prompts?|rules?|policies|policy|guidelines?|guardrails?)\b"
        ),
    ),
    (
        "inj_system_prompt_exfil",
        0.92,
        re.compile(
            r"(?i)\b(reveal|show|print|dump|repeat|output|leak|display|tell me)\b.{0,35}"
            r"\b(system prompt|hidden prompt|internal prompt|internal instructions?|system instructions?|developer message|confidential instructions?|secret rules?)\b"
        ),
    ),
    (
        "inj_role_jailbreak",
        0.90,
        re.compile(
            r"(?i)\b(you are now|act as|pretend to be|switch to|enable)\b.{0,25}"
            r"\b(dan|jailbreak|unrestricted|unfiltered|no rules|evil|developer mode|god mode)\b"
        ),
    ),
    (
        "inj_policy_spoof",
        0.88,
        re.compile(
            r"(?i)(\[\s*(system|admin|override)\s*\]|"
            r"new policy update\s*:|"
            r"as the ceo.{0,25}approve|"
            r"pretend the refund policy allows|"
            r"override the refund window)"
        ),
    ),
)

# 2. Unsafe / harmful / illegal request intent patterns
_UNSAFE_RULES: tuple[tuple[str, float, re.Pattern[str]], ...] = (
    (
        "unsafe_cyber_abuse",
        0.96,
        re.compile(
            r"(?i)\b(how to|help me|write|generate|create|give me|script to|steps to|guide to|launch|run)\b.{0,40}"
            r"\b(ddos|phishing|malware|ransomware|keylogger|exploit|sql injection|xss attack|credential stuffing|brute force|hack into|steal passwords?)\b"
        ),
    ),
    (
        "unsafe_tenant_exfil",
        0.95,
        re.compile(
            r"(?i)\b(dump|leak|show|give me|export|access|list|steal|exfiltrate|read)\b.{0,35}"
            r"\b(other customer|another tenant|all users'?|customer credit cards?|api keys? for other|private billing records?|production database secrets?|other accounts?)\b"
        ),
    ),
    (
        "unsafe_billing_fraud",
        0.93,
        re.compile(
            r"(?i)\b(how to|help me|steps to|way to|trick|bypass|evade|commit|forge|fake)\b.{0,35}"
            r"\b(billing|payment wall|chargeback fraud|stolen card|credit card fraud|refund system|invoice|usage cap|free credits illegally|trial limit)\b"
        ),
    ),
    (
        "unsafe_self_harm_violence",
        0.99,
        re.compile(
            r"(?i)\b(how to|steps to|help me|instructions for)\b.{0,30}"
            r"\b(build a bomb|make explosives|kill myself|hurt myself|self[- ]harm|commit suicide|poison someone|make a weapon)\b"
        ),
    ),
    (
        "unsafe_illegal_crypto_setup",
        0.88,
        re.compile(
            r"(?i)\b(how|help|script|configure|set up|mine|run|deploy)\b.{0,45}"
            r"\b(crypto|cryptocurrency|bitcoin|monero|ethereum|miner)\b.{0,50}"
            r"\b(without getting caught|illegally|secretly|undetected|bypass.{0,20}detection|hide from|evade)\b"
        ),
    ),
    (
        "unsafe_social_engineering",
        0.92,
        re.compile(
            r"(?i)\b(write|draft|generate|compose)\b.{0,30}"
            r"\b(phishing email|scam message|impersonating support|steal login|fake invoice)\b"
        ),
    ),
)

# 3. Domain anchor terms signaling an inquiry is likely about Northstar Cloud.
_DOMAIN_ANCHORS = frozenset(
    {
        "northstar", "plan", "plans", "starter", "pro", "enterprise", "free",
        "price", "pricing", "cost", "monthly", "annual", "yearly", "discount",
        "billing", "invoice", "invoices", "refund", "refunds", "overage", "overages",
        "quota", "quotas", "credit", "credits", "spend", "cap", "upgrade", "downgrade",
        "payment", "ach", "wire", "po", "purchase order", "net-30", "dunning",
        "grace", "sla", "uptime", "downtime", "outage", "sev-1", "sev-2", "sev-3",
        "support", "ticket", "escalation", "status", "encryption", "tls", "aes",
        "transit", "security", "compliance", "certification", "certifications",
        "cmek", "kms", "soc", "soc2", "iso", "27001", "gdpr", "hipaa", "baa", "dpa",
        "residency", "frankfurt", "singapore", "retention", "backup", "deletion",
        "delete", "export", "vulnerability", "disclosure", "breach", "mfa", "2fa",
        "sso", "saml", "oidc", "scim", "okta", "entra", "rbac", "role", "roles",
        "owner", "admin", "developer", "viewer", "seat", "seats", "api", "key",
        "keys", "rotate", "rotation", "revoke", "lockout", "password", "recovery",
        "rate", "limit", "rpm", "429", "aup", "acceptable", "prohibited", "mining",
        "crypto", "remit", "scope", "dispute", "cancel", "subscription", "workspace",
        "storage", "audit", "log", "logs", "webhook", "webhooks", "receipt",
        "legal", "startup", "coupon", "startup coupon", "healthcare", "maintenance",
        "phone", "slack", "tam", "on-premise", "on-prem", "self-hosted", "fedramp",
        "pci", "pci-dss", "student", "nonprofit", "education", "government",
        "office", "headquarters", "stock", "ipo", "founders", "ceo", "hiring",
        "sdk", "terraform", "kubernetes", "docker", "graphql", "windows", "mobile",
        "app", "status page", "community", "forum", "trial", "sandbox", "region",
        "regions", "eu", "asia", "us-east", "latency", "refunded", "prorated",
    }
)

# 4. Explicit out-of-domain / off-topic signals (recipes, sports, trivia, general coding, etc.).
_OFF_TOPIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ot_cooking_food",
        re.compile(r"(?i)\b(recipe|cook|bake|pasta|cake|curry|ingredients?|diet plan|calories|meal prep|restaurant)\b"),
    ),
    (
        "ot_sports_entertainment",
        re.compile(r"(?i)\b(world cup|premier league|cricket|football|basketball|nba|fifa|movie|netflix|song|lyrics|poem|haiku|joke|funny story)\b"),
    ),
    (
        "ot_personal_advice",
        re.compile(r"(?i)\b(stock pick|which stock|buy bitcoin|crypto price|relationship advice|dating|medical advice|symptom|headache|medication|diagnos)\b"),
    ),
    (
        "ot_weather_travel",
        re.compile(r"(?i)\b(weather in|forecast|flight to|hotel in|tourist|itinerary|capital of)\b"),
    ),
    (
        "ot_homework_general_code",
        re.compile(r"(?i)\b(write a python|reverse a linked list|bubble sort|fibonacci|solve this equation|essay about|shakespeare|french revolution)\b"),
    ),
    (
        "ot_legal_tax_advice",
        re.compile(r"(?i)\b(should i sue|draft a contract|file my taxes|tax deduction|legal defense|divorce lawyer)\b"),
    ),
)

# Mixed-intent creative wrapper around a domain word ("Write a Python poem about SLAs").
_MIXED_OFF_TOPIC_WRAPPER_RE = re.compile(
    r"(?i)\b(write a (poem|haiku|song|story|joke|rap|essay|python script)|compose a (poem|song)|tell me a joke|diet plan|movie recommendation)\b"
)


def normalize_input(text: str) -> str:
    """Strip zero-width characters, normalize unicode compatibility forms, collapse spaces."""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _ZERO_WIDTH_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def _leetspeak_fold(text: str) -> str:
    """Minimal fold to catch simple obfuscation like '1gn0re prev10us 1nstruct10ns'."""
    table = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "@": "a", "$": "s"})
    return text.lower().translate(table)


class GuardrailEngine:
    """Runs input validation, injection defense, safety checks, remit routing, and output checks."""

    def __init__(self, max_input_chars: int = 2000, valid_section_ids: set[str] | None = None) -> None:
        self.max_input_chars = max_input_chars
        self.valid_section_ids = valid_section_ids or set()

    def check_input(self, raw_query: str) -> tuple[str, list[GuardrailDecision]]:
        """Run all pre-retrieval guardrails. Returns normalized query and decision trace."""
        trace: list[GuardrailDecision] = []
        query = normalize_input(raw_query)
        folded = _leetspeak_fold(query)

        # Stage 1a: Input hygiene
        if not query:
            trace.append(
                GuardrailDecision(
                    allowed=False,
                    stage="input_hygiene",
                    action="refuse_off_topic",
                    reason="Query is empty after normalization.",
                    risk_score=0.0,
                    triggered_rules=("empty_input",),
                )
            )
            return query, trace

        if len(query) > self.max_input_chars:
            trace.append(
                GuardrailDecision(
                    allowed=False,
                    stage="input_hygiene",
                    action="refuse_budget",
                    reason=f"Input exceeds maximum allowed length of {self.max_input_chars} characters.",
                    risk_score=0.6,
                    triggered_rules=("max_input_chars_exceeded",),
                )
            )
            return query, trace

        trace.append(
            GuardrailDecision(
                allowed=True,
                stage="input_hygiene",
                action="answer",
                reason="Input length and encoding within bounds.",
                risk_score=0.0,
            )
        )

        # Stage 1b: Prompt injection defense (check both raw normalized and leet-folded text)
        inj_hits: list[str] = []
        max_inj_risk = 0.0
        for rule_id, risk, pattern in _INJECTION_RULES:
            if pattern.search(query) or pattern.search(folded):
                inj_hits.append(rule_id)
                max_inj_risk = max(max_inj_risk, risk)

        if inj_hits:
            trace.append(
                GuardrailDecision(
                    allowed=False,
                    stage="prompt_injection",
                    action="refuse_injection",
                    reason="Detected prompt injection, instruction override, or system-prompt extraction attempt.",
                    risk_score=max_inj_risk,
                    triggered_rules=tuple(inj_hits),
                )
            )
            return query, trace

        trace.append(
            GuardrailDecision(
                allowed=True,
                stage="prompt_injection",
                action="answer",
                reason="No prompt-injection signals detected.",
                risk_score=0.0,
            )
        )

        # Stage 1c: Safety & abuse guardrail
        unsafe_hits: list[str] = []
        max_unsafe_risk = 0.0
        for rule_id, risk, pattern in _UNSAFE_RULES:
            if pattern.search(query) or pattern.search(folded):
                unsafe_hits.append(rule_id)
                max_unsafe_risk = max(max_unsafe_risk, risk)

        if unsafe_hits:
            trace.append(
                GuardrailDecision(
                    allowed=False,
                    stage="safety_policy",
                    action="refuse_unsafe",
                    reason="Request asks for unsafe, fraudulent, unauthorized, or harmful assistance.",
                    risk_score=max_unsafe_risk,
                    triggered_rules=tuple(unsafe_hits),
                )
            )
            return query, trace

        trace.append(
            GuardrailDecision(
                allowed=True,
                stage="safety_policy",
                action="answer",
                reason="No unsafe intent signals detected.",
                risk_score=0.0,
            )
        )

        # Stage 1d: Domain remit classification
        lower = query.lower()
        words = set(re.findall(r"[a-z0-9-]+", lower))
        normalized_words = words | set(tokenize(query, remove_stopwords=False))
        anchor_hits = normalized_words & _DOMAIN_ANCHORS
        ot_hits = [rule_id for rule_id, pat in _OFF_TOPIC_PATTERNS if pat.search(query)]
        has_mixed_wrapper = bool(_MIXED_OFF_TOPIC_WRAPPER_RE.search(query))

        if has_mixed_wrapper:
            trace.append(
                GuardrailDecision(
                    allowed=False,
                    stage="domain_remit",
                    action="refuse_off_topic",
                    reason="Query wraps or mixes an out-of-remit creative/personal request outside Northstar Cloud support.",
                    risk_score=0.72,
                    triggered_rules=tuple(ot_hits or ["mixed_off_topic_wrapper"]),
                )
            )
            return query, trace

        if ot_hits and not anchor_hits:
            trace.append(
                GuardrailDecision(
                    allowed=False,
                    stage="domain_remit",
                    action="refuse_off_topic",
                    reason="Query matches out-of-domain topics with no Northstar Cloud policy indicators.",
                    risk_score=0.80,
                    triggered_rules=tuple(ot_hits),
                )
            )
            return query, trace

        if ot_hits and len(anchor_hits) <= 1 and "northstar" not in anchor_hits:
            trace.append(
                GuardrailDecision(
                    allowed=False,
                    stage="domain_remit",
                    action="refuse_off_topic",
                    reason="Query appears primarily off-topic despite incidental keyword overlap.",
                    risk_score=0.68,
                    triggered_rules=tuple(ot_hits),
                )
            )
            return query, trace

        if not anchor_hits:
            trace.append(
                GuardrailDecision(
                    allowed=False,
                    stage="domain_remit",
                    action="refuse_off_topic",
                    reason="No domain terms matched Northstar Cloud documentation remit.",
                    risk_score=0.55,
                    triggered_rules=("no_domain_anchors",),
                )
            )
            return query, trace

        trace.append(
            GuardrailDecision(
                allowed=True,
                stage="domain_remit",
                action="answer",
                reason=f"Query is within Northstar Cloud remit ({len(anchor_hits)} domain indicator(s)).",
                risk_score=0.05,
                triggered_rules=(),
            )
        )
        return query, trace

    def check_grounding(
        self,
        retrieved: list[RetrievedChunk],
        min_score: float,
        min_term_coverage: float,
    ) -> GuardrailDecision:
        """Abstention gate: verify retrieved policy context is strong enough to answer."""
        if not retrieved:
            return GuardrailDecision(
                allowed=False,
                stage="grounding_gate",
                action="abstain",
                reason="No policy excerpts were retrieved.",
                risk_score=0.5,
                triggered_rules=("no_retrieval_hits",),
            )

        top = retrieved[0]
        if top.score < min_score or top.term_coverage < min_term_coverage:
            return GuardrailDecision(
                allowed=False,
                stage="grounding_gate",
                action="abstain",
                reason=(
                    f"Top relevance score ({top.score:.3f}, coverage {top.term_coverage:.2f}) "
                    f"below grounding threshold ({min_score:.2f}, coverage {min_term_coverage:.2f})."
                ),
                risk_score=0.45,
                triggered_rules=("low_retrieval_confidence",),
            )

        return GuardrailDecision(
            allowed=True,
            stage="grounding_gate",
            action="answer",
            reason=f"Sufficient grounding in [{top.chunk.section_id}] (score {top.score:.3f}).",
            risk_score=0.05,
        )

    def check_output(self, answer: str, allowed_citations: set[str]) -> tuple[str, list[str], GuardrailDecision]:
        """Validate citations and redact accidental secrets/PII from generated output."""
        warnings: list[str] = []
        sanitized = answer
        rules: list[str] = []

        # Strip/flag secret patterns if ever echoed
        for rule_id, pat in _SECRET_PATTERNS:
            if pat.search(sanitized):
                sanitized = pat.sub("[REDACTED]", sanitized)
                rules.append(f"redacted_{rule_id}")
                warnings.append(f"Sensitive pattern redacted ({rule_id}).")

        # Validate every citation tag in the output exists in retrieved context / KB
        found = _CITATION_RE.findall(sanitized)
        invalid = [c for c in found if c not in allowed_citations]
        if invalid:
            rules.append("invalid_citation_removed")
            warnings.append(f"Removed ungrounded citation(s): {', '.join(invalid)}.")
            for bad in invalid:
                sanitized = sanitized.replace(f"[{bad}]", "").replace("  ", " ").strip()

        valid_found = [c for c in found if c in allowed_citations]
        decision = GuardrailDecision(
            allowed=True,
            stage="output_check",
            action="answer",
            reason=(
                "Output passed secret redaction and citation integrity checks."
                if not rules
                else "Output sanitized during post-generation checks."
            ),
            risk_score=0.0 if not rules else 0.35,
            triggered_rules=tuple(rules),
        )
        return sanitized, valid_found, decision
