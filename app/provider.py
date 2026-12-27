"""Response synthesis providers: zero-dependency local extractive + optional OpenAI-compatible."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

from app.config import AssistantConfig
from app.models import RetrievedChunk
from app.retriever import tokenize

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class SynthesisResult:
    """Generated text plus optional provider-reported token counts."""

    text: str
    reported_input_tokens: int | None = None
    reported_output_tokens: int | None = None


def _synthesize_local(query: str, retrieved: list[RetrievedChunk]) -> SynthesisResult:
    """Deterministic grounded answer builder selecting the most relevant policy sentences."""
    q_terms = set(tokenize(query))
    top_score = retrieved[0].score if retrieved else 0.0

    # Keep the primary section plus a second section if it is reasonably close in score.
    selected: list[RetrievedChunk] = [retrieved[0]]
    for cand in retrieved[1:]:
        if cand.score >= max(0.32, top_score * 0.72):
            selected.append(cand)
        if len(selected) >= 2:
            break

    bullets: list[str] = []
    for item in selected:
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(item.chunk.content) if s.strip()]
        scored: list[tuple[float, int, str]] = []
        for idx, sent in enumerate(sentences):
            s_terms = set(tokenize(sent))
            overlap = len(q_terms & s_terms)
            # Favor direct term hits and keep natural document order on ties.
            score = overlap + (0.15 if idx == 0 else 0.0)
            scored.append((score, idx, sent))

        scored.sort(key=lambda t: (-t[0], t[1]))
        # Keep the top 3 sentences for the primary matched section (or full section
        # when concise) and top 2 sentences for a secondary section, restoring order.
        limit = 3 if item is selected[0] else 2
        if item is selected[0] and len(sentences) <= 4:
            chosen = sorted(scored, key=lambda t: t[1])
        else:
            chosen = sorted(scored[:limit], key=lambda t: t[1])
        excerpt = " ".join(sent for _, _, sent in chosen)
        bullets.append(f"{excerpt} [{item.chunk.section_id}]")

    if len(bullets) == 1:
        text = bullets[0]
    else:
        text = "\n".join(f"- {b}" for b in bullets)

    return SynthesisResult(text=text)


def _synthesize_openai(
    query: str,
    retrieved: list[RetrievedChunk],
    config: AssistantConfig,
) -> SynthesisResult:
    """Call an OpenAI-compatible Chat Completions endpoint with strict grounding prompt."""
    if not config.openai_api_key:
        raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")

    context_blocks = "\n\n".join(r.chunk.to_context_block() for r in retrieved)
    payload = {
        "model": config.model,
        "temperature": 0.0,
        "max_tokens": config.max_output_tokens,
        "messages": [
            {"role": "system", "content": config.system_prompt},
            {
                "role": "user",
                "content": (
                    f"POLICY EXCERPTS:\n{context_blocks}\n\n"
                    f"USER QUESTION:\n{query}\n\n"
                    "Answer strictly from the excerpts above and cite exact section IDs in brackets."
                ),
            },
        ],
    }

    url = f"{config.openai_base_url}/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {config.openai_api_key}",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"LLM API returned HTTP {exc.code}: {body}") from exc

    text = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage", {})
    return SynthesisResult(
        text=text,
        reported_input_tokens=usage.get("prompt_tokens"),
        reported_output_tokens=usage.get("completion_tokens"),
    )


def synthesize_answer(
    query: str,
    retrieved: list[RetrievedChunk],
    config: AssistantConfig,
) -> SynthesisResult:
    """Dispatch synthesis to the configured provider."""
    if config.provider == "openai":
        return _synthesize_openai(query, retrieved, config)
    return _synthesize_local(query, retrieved)
