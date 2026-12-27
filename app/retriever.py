"""Hybrid BM25 + TF-IDF cosine retriever with section-level citations."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

from app.models import KnowledgeChunk, RetrievedChunk

_WORD_RE = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")

_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "am", "do", "does", "did", "can", "could", "will", "would", "shall",
        "should", "may", "might", "must", "to", "of", "in", "on", "at", "by",
        "for", "with", "about", "from", "into", "through", "during", "before",
        "after", "above", "below", "between", "and", "or", "but", "if", "then",
        "so", "than", "too", "very", "just", "that", "this", "these", "those",
        "it", "its", "my", "our", "your", "their", "we", "you", "they", "i",
        "me", "us", "them", "what", "which", "who", "whom", "whose", "where",
        "when", "why", "how", "any", "some", "all", "no", "not", "only", "own",
        "have", "has", "had", "get", "got", "give", "use", "used", "using",
        "tell", "explain", "show", "list", "please", "northstar", "cloud",
        "question", "ask", "asking", "know", "need", "want",
    }
)

# Lightweight synonym normalization improves recall without external embedding models.
_SYNONYMS: dict[str, str] = {
    "refunds": "refund",
    "moneyback": "refund",
    "invoices": "invoice",
    "billed": "billing",
    "charges": "charge",
    "charged": "charge",
    "payments": "payment",
    "prices": "pricing",
    "price": "pricing",
    "costs": "cost",
    "plans": "plan",
    "tiers": "tier",
    "yearly": "annual",
    "annually": "annual",
    "discounts": "discount",
    "overages": "overage",
    "quotas": "quota",
    "limits": "limit",
    "upgrades": "upgrade",
    "downgrades": "downgrade",
    "outages": "outage",
    "downtimes": "downtime",
    "tickets": "ticket",
    "hours": "hour",
    "days": "day",
    "encrypted": "encryption",
    "encrypt": "encryption",
    "soc2": "soc",
    "2fa": "mfa",
    "roles": "role",
    "permissions": "permission",
    "seats": "seat",
    "keys": "key",
    "tokens": "token",
    "rotate": "rotation",
    "revoked": "revoke",
    "locked": "lockout",
    "lock": "lockout",
    "passwords": "password",
    "resetting": "reset",
    "deleted": "deletion",
    "delete": "deletion",
    "deleting": "deletion",
    "retained": "retention",
    "backups": "backup",
    "credits": "credit",
    "mines": "mining",
    "cryptocurrency": "crypto",
    "slas": "sla",
    "breaches": "breach",
    "vulnerabilities": "vulnerability",
    "disputes": "dispute",
    "cancellations": "cancel",
    "cancellation": "cancel",
    "cancelled": "cancel",
    "canceled": "cancel",
    "retries": "retry",
    "retried": "retry",
    "suspended": "suspension",
    "suspend": "suspension",
    "caps": "cap",
}


def tokenize(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Normalize and tokenize text into searchable terms."""
    tokens: list[str] = []
    for raw in _WORD_RE.findall(text.lower()):
        parts = re.split(r"[-_]", raw)
        candidates = [raw] if len(parts) == 1 else [raw, *parts]
        for tok in candidates:
            if not tok or (remove_stopwords and tok in _STOPWORDS):
                continue
            if len(tok) == 1 and not tok.isdigit():
                continue
            norm = _SYNONYMS.get(tok, tok)
            if len(norm) > 4 and norm.endswith("s") and not norm.endswith("ss"):
                norm = _SYNONYMS.get(norm[:-1], norm[:-1])
            tokens.append(norm)
    return tokens


def load_knowledge_base(kb_dir: Path) -> list[KnowledgeChunk]:
    """Load structured policy JSON files from disk."""
    chunks: list[KnowledgeChunk] = []
    if not kb_dir.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {kb_dir}")

    for path in sorted(kb_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        doc_id = payload["doc_id"]
        doc_title = payload["title"]
        category = payload["category"]
        version = payload.get("version", "1.0")
        for sec in payload["sections"]:
            chunks.append(
                KnowledgeChunk(
                    doc_id=doc_id,
                    section_id=sec["section_id"],
                    doc_title=doc_title,
                    title=sec["title"],
                    category=category,
                    version=version,
                    tags=tuple(sec.get("tags", [])),
                    content=sec["content"],
                )
            )
    return chunks


class HybridRetriever:
    """In-memory BM25 + TF-IDF cosine hybrid retriever over policy chunks."""

    def __init__(self, chunks: list[KnowledgeChunk], k1: float = 1.4, b: float = 0.72) -> None:
        self.chunks = chunks
        self.chunk_by_id = {c.section_id: c for c in chunks}
        self.k1 = k1
        self.b = b

        # Boost title and tag fields when constructing searchable text.
        self._doc_tokens: list[list[str]] = []
        self._doc_tfs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for chunk in chunks:
            weighted_text = f"{chunk.title} {chunk.title} {' '.join(chunk.tags)} {' '.join(chunk.tags)} {chunk.content}"
            toks = tokenize(weighted_text)
            tf = Counter(toks)
            self._doc_tokens.append(toks)
            self._doc_tfs.append(tf)
            self._doc_lens.append(len(toks))
            for term in tf:
                df[term] += 1

        n_docs = max(len(chunks), 1)
        self._avgdl = sum(self._doc_lens) / n_docs
        self._idf: dict[str, float] = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }
        self._tfidf_norms: list[float] = []
        self._tfidf_vecs: list[dict[str, float]] = []
        for tf in self._doc_tfs:
            vec = {term: (1.0 + math.log(count)) * self._idf[term] for term, count in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._tfidf_vecs.append(vec)
            self._tfidf_norms.append(norm)

        # Vocabulary of domain terms used for remit sanity checks.
        self.domain_vocabulary: frozenset[str] = frozenset(df.keys())

    @classmethod
    def from_dir(cls, kb_dir: Path) -> HybridRetriever:
        return cls(load_knowledge_base(kb_dir))

    def search(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """Return the top-k policy chunks ranked by blended BM25 and cosine score."""
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return []

        q_unique = set(q_tokens)
        q_tf = Counter(q_tokens)

        # Query TF-IDF vector.
        q_vec = {
            term: (1.0 + math.log(count)) * self._idf.get(term, 0.0)
            for term, count in q_tf.items()
        }
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        # Compute raw BM25 and cosine scores.
        bm25_raw: list[float] = []
        cos_scores: list[float] = []
        coverages: list[float] = []

        for idx, doc_tf in enumerate(self._doc_tfs):
            dl = self._doc_lens[idx]
            bm25 = 0.0
            for term, qf in q_tf.items():
                freq = doc_tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-6)))
                bm25 += idf * ((freq * (self.k1 + 1.0)) / denom) * (1.0 + 0.1 * (qf - 1))
            bm25_raw.append(bm25)

            dot = sum(w * self._tfidf_vecs[idx].get(term, 0.0) for term, w in q_vec.items())
            cos = dot / (q_norm * self._tfidf_norms[idx])
            cos_scores.append(cos)

            overlap = sum(1 for term in q_unique if term in doc_tf)
            coverages.append(overlap / max(len(q_unique), 1))

        # Scale BM25 with a bounded saturation curve rather than pure max-norm
        # so weak queries cannot artificially score 1.0.
        results: list[RetrievedChunk] = []
        for idx, chunk in enumerate(self.chunks):
            bm25_norm = 1.0 - math.exp(-bm25_raw[idx] / 6.0)
            combined = 0.55 * bm25_norm + 0.30 * cos_scores[idx] + 0.15 * coverages[idx]
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=combined,
                    bm25_score=bm25_raw[idx],
                    cosine_score=cos_scores[idx],
                    term_coverage=coverages[idx],
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]
