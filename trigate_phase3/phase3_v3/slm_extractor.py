"""TriGate-SLM (Phase 3 v3) Zero-LLM Encoder-Only Write-Path Extractor.

Replaces Qwen2.5-3B (System-1) and Qwen2.5-7B (System-1.5) completely on the write path
with a fast <400M encoder stack (~35 ms/turn, 0 generative LLM tokens):
  1. Clause Splitter (with anaphoric negation attachment, e.g. '; that is their trip, not mine')
  2. DeBERTa-v3-NLI (~184M) — 5-hypothesis attribution, hypothetical/unchanged, update & chitchat gate
  3. Deterministic Schema Enum Matcher + GLiNER (~200M) — span extraction ONLY on verified self-clauses
  4. BGE-M3 (~2 ms, already loaded) — zero-shot domain tagging, 2-level (domain_tag, entity_tag, param_key)
     scoping, and schema-compatible Field binding feeding directly into unmodified TriGate IG / FG.

Retains phase3/ (v2 & v2.1) and core/ / gates/ completely untouched.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import hashlib
import inspect
import os
import re
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from core.models import Candidate, Context, Field, Memory, Scope, Tool
from mcp_adapter import Extraction
from phase3.schema_utils import coerce_to_schema
from phase3.stage3_extractor import (
    CachedBatchEmbedder,
    DOMAIN_DESCRIPTIONS,
    GENERIC_GLINER_LABELS,
    ToolShortlister,
    _tokenize,
    _values_equal,
    decode_scoped_key,
    encode_scoped_key,
    has_attribution_or_hypothetical_cue,
    has_correction_cue,
    normalize_slug,
)

# 5 short atomic NLI hypotheses (zero-shot DeBERTa-v3-NLI scores much cleaner on atomic sentences!).
NLI_HYPOTHESES: tuple[str, ...] = (
    "This is about my own real plan, fact, or preference.",
    "This is about someone else, not me.",
    "This describes an article, book, or hypothetical scenario.",
    "I am changing or updating my previous choice.",
    "This is casual chitchat about a hobby or everyday errand.",
)
H_SELF, H_OTHER, H_HYP, H_UPDATE, H_CHAT = range(5)

_PRONOUN_STOPWORDS: frozenset[str] = frozenset(
    {"i", "me", "my", "mine", "myself", "we", "us", "our", "you", "your", "he", "him", "his", "she", "her", "hers", "they", "them", "their", "it", "its", "this", "that", "these", "those", "someone", "somebody"}
)
_OPEN_SPAN_STOPWORDS: frozenset[str] = frozenset(
    {
        "details", "detail", "info", "information", "data", "stuff", "thing", "things",
        "today", "tomorrow", "yesterday", "now", "latest", "recent", "current", "new", "old",
        "same", "more", "some", "any", "all", "one", "two", "three", "four", "five",
        "time", "day", "week", "month", "year", "user", "account", "profile", "status",
        "list", "results", "result", "item", "items", "option", "options", "way", "help",
        "number", "count", "total", "value", "name", "type", "query", "search", "check",
    }
)
_USER_PROFILE_CUE_RE = re.compile(
    r"\b(?:my\s+(?:wallet|address|email|phone|home|city|location|name|birthday|timezone|language|preference|preferences|favorite|cabin|room|budget|flight|hotel|trip)|"
    r"i\s+(?:live\s+in|am\s+based\s+in|prefer|always\s+use|always\s+fly|always\s+stay))\b",
    re.IGNORECASE,
)
_TOOL_STOPWORDS: frozenset[str] = frozenset(
    {"get", "set", "fetch", "find", "search", "list", "query", "show", "check", "api", "v1", "v2", "by", "for", "of", "the", "a", "an", "to", "from", "all", "one", "info", "details", "data", "post", "put", "delete", "retrieve", "obtain", "lookup"}
)

# High-precision deterministic regex extractors for opaque IDs, hex hashes, tickers, URLs, emails, quoted values
_HEX_ADDR_RE = re.compile(r"\b0x[0-9a-fA-F]{8,}\b")
_URL_RE = re.compile(r"https?://[^\s,;\")'<>]+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_TICKER_LIST_RE = re.compile(r"\b[A-Z]{2,5}(?:\s*,\s*[A-Z]{2,5}){1,8}\b")
_ALNUM_CODE_RE = re.compile(
    r"(?<![\w-])(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*(?![\w-])"
)
_UNIT_OR_ORDINAL_RE = re.compile(
    r"^(?:\d+(?:st|nd|rd|th|am|pm|kg|lb|lbs|km|mi|cm|mm|px|gb|mb|kb|tb|hz|ghz|mhz|min|mins|hr|hrs|h|s|ms|sec|d|w|m|y|yr|yrs|usd|eur|gbp|cad|aud|k|m|b|f|c)|"
    r"19\d{2}s|20\d{2}s|[12]0\d{2})$",
    re.IGNORECASE,
)
_QUOTED_LITERAL_RE = re.compile(r"(?:^|[\s(])['\"`]([^'\"`\n]{2,48})['\"`](?=$|[\s,.;:!? )])")
_UPPER_TICKER_RE = re.compile(r"\b([A-Z]{2,5})\b")
_TICKER_CONTEXT_RE = re.compile(r"\b(?:stock|ticker|share|shares|nasdaq|nyse|price|eps|momentum|crypto|coin|token|etf|market|symbol|symbols)\b", re.IGNORECASE)
_TICKER_EXCLUDE: frozenset[str] = frozenset(
    {"USD", "EUR", "GBP", "CAD", "AUD", "JPY", "CNY", "API", "URL", "URI", "ID", "IDS", "OK", "AI", "ML", "US", "UK", "EU", "UN", "AM", "PM", "TV", "PC", "HR", "IT", "NO", "YES", "THE", "AND", "FOR", "NOT", "BUT", "ALL", "ANY", "NEW", "OLD", "TOP", "MAX", "MIN", "AVG", "PDF", "CSV", "JSON", "HTML", "HTTP", "HTTPS", "UTC", "EST", "PST", "GMT", "CEO", "CFO", "CTO", "IPO", "GDP", "ETF", "NFT", "ETH", "BTC", "MRT", "GPS", "SMS", "FAQ", "VIP", "DIY", "USA", "NYC", "LAX", "SFO", "JFK"}
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CONJ_SPLIT_RE = re.compile(r"\s*;\s*|\s*,\s+(?:but|however|whereas|while)\s+|\s+(?:but|however|whereas)\s+", re.IGNORECASE)
_ANAPHORIC_NEG_RE = re.compile(
    r"^(?:that\s+is|that's|it\s+is|it's|this\s+is)\s+(?:their|his|her|not\s+my|not\s+mine|someone)|^not\s+(?:my|mine)\b",
    re.IGNORECASE,
)
_UNCHANGED_RE = re.compile(
    r"\b(?:is\s+unchanged|remains?\s+unchanged|stay(?:s)?\s+the\s+same|keep\s+(?:the\s+)?[\w\s]{0,20}\s+same|no\s+change\s+to)\b",
    re.IGNORECASE,
)
_FIRST_PERSON_RE = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|my|me|mine)\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"(?<![a-zA-Z0-9_])(\d+(?:\.\d+)?)(?![a-zA-Z0-9_])")
_NUMBER_WORDS: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_NUMBER_WORD_RE = re.compile(r"\b(" + "|".join(_NUMBER_WORDS.keys()) + r")\b", re.IGNORECASE)


def split_clauses(message: str) -> list[str]:
    """Split a message into semantic clauses while attaching anaphoric ownership negations back."""
    text = (message or "").strip()
    if not text:
        return []
    raw_parts: list[str] = []
    for sent in _SENTENCE_SPLIT_RE.split(text):
        sent = sent.strip()
        if not sent:
            continue
        for sub in _CONJ_SPLIT_RE.split(sent):
            sub = sub.strip()
            if sub:
                raw_parts.append(sub)
    if not raw_parts:
        return [text]

    merged: list[str] = []
    for part in raw_parts:
        if merged and _ANAPHORIC_NEG_RE.search(part):
            merged[-1] = f"{merged[-1]}; {part}"
        else:
            merged.append(part)
    return merged


@dataclass
class SlmExtractionStats:
    shortlist_ms: float = 0.0
    nli_ms: float = 0.0
    gliner_ms: float = 0.0
    bind_ms: float = 0.0
    nli_calls: int = 0
    gliner_calls: int = 0
    clauses_total: int = 0
    clauses_kept_self: int = 0
    clauses_dropped_nli: int = 0
    gliner_spans_found: int = 0
    candidates_emitted: int = 0
    candidates_correction: int = 0
    triage_skipped: bool = False
    source_snippet: str = ""
    # Opt-in v6 audit/provenance. Maps are empty in legacy mode.
    candidate_sources: dict[str, str] = field(default_factory=dict)
    candidate_owners: dict[str, str] = field(default_factory=dict)
    clause_audit: list[dict[str, Any]] = field(default_factory=list)
    # Always 0 for TriGate-SLM (kept for schema parity with v2/v2.1 CSVs!)
    system1_input_tokens: int = 0
    system1_output_tokens: int = 0
    verifier_calls: int = 0
    verifier_input_tokens: int = 0
    verifier_output_tokens: int = 0


class TriGateSlmExtractor:
    """Zero-LLM Encoder-Only Write-Path Extractor (DeBERTa-v3-NLI + GLiNER + BGE-M3)."""

    def __init__(
        self,
        shortlister: ToolShortlister,
        *,
        nli_fn: Callable[[list[str], list[str]], dict[str, Any]] | None = None,
        async_nli_fn: Callable[[list[str], list[str]], Any] | None = None,
        gliner_fn: Callable[[str, list[str], float], dict[str, Any]] | None = None,
        async_gliner_fn: Callable[[str, list[str], float], Any] | None = None,
        fused_fn: Callable[[str, list[str], list[str], list[str], float], dict[str, Any]] | None = None,
        async_fused_fn: Callable[[str, list[str], list[str], list[str], float], Any] | None = None,
        ingest_top_k: int = 12,
        gliner_threshold: float = 0.30,
        scoped_keys: bool = False,
        allow_open_keys: bool = False,
        default_scope_level: str = "persistent",
        min_bind_score: float = 0.46,
        conservative_v6: bool = False,
    ):
        if fused_fn is None and async_fused_fn is None:
            if nli_fn is None and async_nli_fn is None:
                raise ValueError("Provide nli_fn, async_nli_fn, fused_fn, or async_fused_fn")
            if gliner_fn is None and async_gliner_fn is None:
                raise ValueError("Provide gliner_fn, async_gliner_fn, fused_fn, or async_fused_fn")
        self.shortlister = shortlister
        self.embedder: CachedBatchEmbedder = shortlister.embedder
        self.nli_fn = nli_fn
        self.async_nli_fn = async_nli_fn
        self.gliner_fn = gliner_fn
        self.async_gliner_fn = async_gliner_fn
        self.fused_fn = fused_fn
        self.async_fused_fn = async_fused_fn
        self.ingest_top_k = ingest_top_k
        self.gliner_threshold = gliner_threshold
        self.scoped_keys = scoped_keys
        self.allow_open_keys = allow_open_keys
        self.default_scope_level = default_scope_level
        self.min_bind_score = min_bind_score
        self.conservative_v6 = conservative_v6

    def _prepare_fields(self, shortlisted_tools: Sequence[Tool]) -> tuple[dict[str, Field], list[Field], list[str]]:
        field_map: dict[str, Field] = {}
        for t in shortlisted_tools:
            for f in t.all_fields:
                if f.key not in field_map:
                    field_map[f.key] = f
        fields_list = list(field_map.values())[:32]
        if self.allow_open_keys:
            gliner_labels = list(GENERIC_GLINER_LABELS)
        else:
            # Strict schema mode: only request GLiNER spans for non-enum, non-numeric fields + location/city
            # (enums are matched deterministically, numbers via numeric extractor — prevents enum text leaking into string fields!)
            labels: list[str] = []
            for f in fields_list:
                if isinstance(f.schema.get("enum"), list):
                    continue
                ftype = f.schema.get("type", "string")
                if ftype in {"integer", "number", "boolean"}:
                    continue
                labels.append(f.name.replace("_", " "))
                if any(k in f"{f.key} {f.name}".lower() for k in ("dest", "city", "loc", "origin")):
                    labels.append("city")
            gliner_labels = list(dict.fromkeys(labels))
        return field_map, fields_list, gliner_labels

    def _classify_clause(self, clause: str, scores: Sequence[float], msg_scores: Sequence[float] | None) -> tuple[bool, bool, float]:
        """Return (keep_self, is_update, confidence) from 5 atomic DeBERTa-v3-NLI entailment probabilities.

        Empirically calibrated rejection boundaries (zero benchmark hardcoding):
        - Real self-facts/updates: p_other <= 0.10, p_hyp <= 0.42
        - Third-party / media / hypothetical distractors: p_other >= 0.39 or p_hyp >= 0.51
        - Explicit updates: p_update >= 0.55 (or explicit correction cue + p_update >= 0.25)
        """
        if self.conservative_v6 and self._v6_acknowledgment(clause):
            return False, False, 0.0
        if _UNCHANGED_RE.search(clause):
            return False, False, 0.0
        p_self, p_other, p_hyp, p_update, p_chat = (float(scores[i]) for i in range(5))
        corr_cue = has_correction_cue(clause)

        # Explicit task requests are not hypothetical
        # merely because they use interrogative language.
        task_request = bool(re.search(
            r"^\s*(?:(?:could|can|would)\s+you\s+"
            r"(?:please\s+)?|please\s+)?"
            r"(?:check|fetch|retrieve|find|show|get|"
            r"search|look up|calculate|pull up|list)\b",
            clause,
            re.IGNORECASE,
        ))

        task_request = (
            task_request
            and not has_attribution_or_hypothetical_cue(clause)
            and p_other < 0.35
        )


        # Reject third-party, media/article, or hypothetical/negated clauses cleanly
        # Optional, narrow rescue for directly stated preferences.
        # Never rescue high other-attribution, high hypothetical scores,
        # or explicit fictional/conditional/reported speech.
        personal_text = clause.replace("’", "'")
        rescue = (
            self.conservative_v6
            and os.environ.get("TRIGATE_V6_PREFERENCE_RESCUE", "0") == "1"
            and 0.50 <= p_hyp < 0.75
            and p_other < 0.10
            and not has_attribution_or_hypothetical_cue(personal_text)
            and not re.search(
                r"[\"“”]|\b(?:if|unless|suppose|imagine|hypothetical(?:ly)?|"
                r"pretend|fiction(?:al)?|would|could|might|maybe|"
                r"according to|said|told|he|she|they|them|their|his|her|someone else)\b",
                personal_text, re.I
            )
            and not re.search(r"\bmy\s+(?:friend|partner|parent|child|colleague|client|customer|boss|wife|husband|son|daughter|mother|father|brother|sister)\b", personal_text, re.I)
            and (
                self._v6_preference_cue(personal_text)
                or bool(re.search(r"\bi(?:'m| am)\s+looking for\b", personal_text, re.I))
            )
            and (
                msg_scores is None
                or (float(msg_scores[H_OTHER]) < 0.35 and float(msg_scores[H_HYP]) < 0.75)
            )
        )
        if p_other >= 0.35 or (p_hyp >= 0.50 and not task_request and not rescue):
            return False, False, 0.0
        # Inherit full-message third-party/hypothetical attribution for follow-up sentences lacking first-person/update cues
        if msg_scores is not None and not _FIRST_PERSON_RE.search(clause) and not corr_cue:
            if float(msg_scores[H_OTHER]) >= 0.45 or float(msg_scores[H_HYP]) >= 0.60:
                return False, False, 0.0
        # Reject explicit casual chitchat only when NLI strongly flags it and there is no update cue
        # A routine/preference is not automatically irrelevant chitchat.
        # The earlier third-party/hypothetical rejection remains unchanged.
        explicit_preference = (
            self.conservative_v6
            and p_self >= 0.50
            and not has_attribution_or_hypothetical_cue(clause)
            and self._v6_preference_cue(clause)
        )
        if p_chat >= 0.65 and not corr_cue and not task_request and not explicit_preference and not rescue:
            return False, False, 0.0

        is_update = bool((p_update >= 0.55) or (corr_cue and p_update >= 0.25))
        conf = max(0.75, min(0.98, 1.0 - max(p_other, p_hyp * 0.5)))
        return True, is_update, conf


    @staticmethod
    def _v6_acknowledgment(clause):
        # Only reject standalone acknowledgments; never a whole mixed-content turn.
        text = re.sub(r"[.!?\s]+$", "", clause.strip().lower())
        return bool(re.fullmatch(
            r"(?:thank(?:s| you)(?: so much| very much| a lot| for (?:your|the) help)?"
            r"|great|perfect|awesome|fantastic|wonderful|okay|ok|got it"
            r"|(?:that|this) (?:sounds|is) (?:great|helpful|perfect|fantastic)"
            r"|sounds like a plan|this is exactly what i needed)",
            text
        ))

    @staticmethod
    def _v6_preference_cue(clause):
        # Positive first-person routine/preference, not a benchmark vocabulary.
        if re.search(r'["“”]|\b(?:if|suppose|imagine|hypothetically|pretend|would)\b', clause, re.I):
            return False
        return bool(re.search(
            r"\bi\s+(?:(?:always|usually|normally|generally|typically|personally|really)\s+)?"
            r"(?:prefer|like|love|favor|favour|choose|opt\s+for|use|pay|book|purchase|buy|value|stay)\b",
            clause, re.I
        ))

    def _v6_span_supported(self, raw, label, clause, f):
        """Conservative local semantic check; reject uncertain mapping, retain clause."""
        value = raw.strip()
        name = f.name.replace("_", " ")
        name_words = self._v5_terms(name)
        clause_words = self._v5_terms(clause)
        label_words = self._v5_terms(label)
        # Field names/labels are metadata; a value cannot be just its label.
        norm = lambda x: re.sub(r"[^a-z0-9]+", " ", x.lower()).strip()
        if not value or norm(value) in {norm(name), norm(label)}:
            return False
        # Enum candidates are handled by exact literal matching; do not infer another enum value.
        if isinstance(f.schema.get("enum"), list):
            return False
        ftype = f.schema.get("type", "string")
        tokens = set(_tokenize(name))
        id_words = {"id", "identifier", "code", "reference", "serial"}
        explicit = bool(name_words & clause_words)
        if tokens & id_words:
            opaque = bool(
                value.isdigit() or _HEX_ADDR_RE.fullmatch(value)
                or (_ALNUM_CODE_RE.fullmatch(value) and not _UNIT_OR_ORDINAL_RE.fullmatch(value))
            )
            if not opaque:
                return False
            return explicit or bool(name_words & label_words)
        if tokens & {"currency"}:
            return bool(re.fullmatch(r"[A-Z]{3}", value)) and (explicit or "currency" in label_words)
        if tokens & {"price", "amount", "cost"}:
            return bool(re.search(r"\d", value)) and (explicit or bool(name_words & label_words))
        if "email" in tokens:
            return bool(_EMAIL_RE.fullmatch(value))
        if tokens & {"url", "uri"}:
            return bool(_URL_RE.fullmatch(value))
        if ftype in {"integer", "number", "boolean"}:
            return explicit
        # A generic GLiNER location/entity span is not enough to assign a tool argument.
        # Require a field-name cue and compatible span label for free-form strings.
        return explicit and bool(name_words & label_words)

    @staticmethod
    def _v5_terms(text):
        text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
        text = re.sub(r"([A-Z])([A-Z][a-z])", r"\1 \2", text)

        stop = {
            "get", "set", "api", "tool", "the", "and",
            "for", "with", "from", "you", "your", "my",
            "can", "could", "would", "please", "check",
            "show", "fetch", "retrieve", "list", "find",
            "current", "detail", "details", "specific",
            "information", "data", "return", "status"
        }

        terms = set()

        for word in re.findall(r"[A-Za-z0-9]+", text.lower()):
            if len(word) < 3 or word.isdigit():
                continue

            if word.endswith("ies") and len(word) > 4:
                word = word[:-3] + "y"
            elif word.endswith("s") and len(word) > 4:
                word = word[:-1]

            if word not in stop:
                terms.add(word)

        return terms

    def _v5_select_tool(self, clause, tools):
        clause_terms = self._v5_terms(clause)
        ranked = []

        for tool in tools:
            name_terms = self._v5_terms(tool.name)
            description_terms = self._v5_terms(
                tool.description or ""
            )

            name_hits = clause_terms & name_terms
            description_hits = clause_terms & description_terms

            # No unsupported tool ownership.
            if not name_hits and len(description_hits) < 2:
                continue

            score = (
                len(name_hits),
                len(name_hits) / max(1, len(name_terms)),
                min(3, len(description_hits))
            )

            ranked.append((score, tool))

        if not ranked:
            return None

        ranked.sort(key=lambda item: item[0], reverse=True)

        # Do not arbitrarily choose between equally supported tools.
        if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
            return None

        return ranked[0][1]

    def _v5_owner_fields(self, owner, fields_list, field_vecs):
        if owner is None:
            return []

        prepared = {f.key: f for f in fields_list}
        eligible = []

        for f in owner.all_fields:
            actual = prepared.get(f.key)

            if actual is None or f.key not in field_vecs:
                continue

            # Prevent ambiguous canonical-key collisions.
            if actual.semantic_text != f.semantic_text:
                continue

            if actual.schema != f.schema:
                continue

            eligible.append(actual)

        return eligible


    def _match_enum_fields(
        self, clause, fields_list, protected_spans=()
    ):
        clause_text = re.sub(r"[_-]+", " ", clause)
        protected_ranges = []

        entity_labels = {
            "city", "country", "location", "destination",
            "origin", "person", "organization", "company",
            "product", "brand", "address", "identifier",
            "place", "airport", "entity"
        }

        def phrase_matches(text, phrase):
            return list(re.finditer(
                r"(?<!\w)" + re.escape(phrase) + r"(?!\w)",
                text,
                re.IGNORECASE
            ))

        for span in protected_spans:
            value = re.sub(
                r"[_-]+", " ",
                str(span.get("text", "")).strip()
            )

            label = str(span.get("label", "")).lower()

            if not value:
                continue

            if label not in entity_labels and not span.get("from_regex"):
                continue

            for match in phrase_matches(clause_text, value):
                protected_ranges.append(
                    (match.start(), match.end())
                )

        # Conservative fallback for multiword proper names.
        for match in re.finditer(
            r"(?<!\w)[A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+)+(?!\w)",
            clause_text
        ):
            protected_ranges.append(
                (match.start(), match.end())
            )

        hits = []

        for f in fields_list:
            enum_values = f.schema.get("enum")

            if not isinstance(enum_values, list):
                continue

            ordered = sorted(
                enum_values,
                key=lambda x: -len(str(x))
            )

            for value in ordered:
                phrase = re.sub(
                    r"[_-]+", " ",
                    str(value).strip().lower()
                )

                if not phrase:
                    continue

                matches = phrase_matches(clause_text, phrase)

                def inside_longer_entity(match):
                    return any(
                        a <= match.start()
                        and match.end() <= b
                        and (a < match.start() or match.end() < b)
                        for a, b in protected_ranges
                    )

                if any(
                    not inside_longer_entity(m)
                    for m in matches
                ):
                    hits.append((f, value, phrase))
                    break

        return hits


    def _extract_numeric_tokens(self, clause: str) -> list[str]:
        nums = [m.group(1) for m in _NUMBER_RE.finditer(clause)]
        for m in _NUMBER_WORD_RE.finditer(clause):
            nums.append(str(_NUMBER_WORDS[m.group(1).lower()]))
        return list(dict.fromkeys(nums))

    def _extract_structured_code_spans(self, clause: str) -> list[dict[str, Any]]:
        """Deterministic extractor for opaque IDs, hex addresses, codes, ticker lists, URLs, emails, and quoted literals."""
        found: list[dict[str, Any]] = []
        seen: set[str] = set()

        def _add(txt: str, label: str, score: float) -> None:
            val = txt.strip()
            low = val.lower()
            if not val or low in seen or low in _PRONOUN_STOPWORDS:
                return
            seen.add(low)
            found.append({"text": val, "label": label, "score": score, "from_regex": True})

        for m in _HEX_ADDR_RE.finditer(clause):
            _add(m.group(0), "address", 0.96)
        for m in _URL_RE.finditer(clause):
            _add(m.group(0).rstrip(".,;:!?)"), "url", 0.95)
        for m in _EMAIL_RE.finditer(clause):
            _add(m.group(0), "email", 0.95)
        for m in _TICKER_LIST_RE.finditer(clause):
            cleaned = re.sub(r"\s*,\s*", ",", m.group(0))
            _add(cleaned, "symbols", 0.94)
        for m in _ALNUM_CODE_RE.finditer(clause):
            tok = m.group(0)
            if _UNIT_OR_ORDINAL_RE.match(tok):
                continue
            # Avoid duplicating substrings of already extracted hex addresses/URLs/emails
            if any(tok.lower() in s for s in seen):
                continue
            _add(tok, "identifier", 0.92)
        for m in _QUOTED_LITERAL_RE.finditer(clause):
            lit = m.group(1).strip()
            if len(lit) >= 2 and lit.lower() not in _OPEN_SPAN_STOPWORDS and len(lit.split()) <= 5:
                _add(lit, "value", 0.88)
        if _TICKER_CONTEXT_RE.search(clause):
            for m in _UPPER_TICKER_RE.finditer(clause):
                tk = m.group(1)
                if tk in _TICKER_EXCLUDE or any(tk.lower() in s for s in seen):
                    continue
                _add(tk, "symbol", 0.89)
        return found

    def _is_valid_open_span(self, span: Mapping[str, Any]) -> bool:
        """Filter out bare numbers, vague stopwords, and low-confidence GLiNER noise from open keys."""
        txt = str(span.get("text") or "").strip()
        lbl = str(span.get("label") or "").strip().lower()
        if not txt or len(txt) < 2:
            return False
        if lbl == "number":
            return False
        if re.fullmatch(r"\d+(?:\.\d+)?", txt):
            return False
        low = re.sub(r"[_-]+", " ", txt.lower()).strip()
        if low in _PRONOUN_STOPWORDS or low in _OPEN_SPAN_STOPWORDS:
            return False
        if bool(span.get("from_regex", False)):
            return True
        return float(span.get("score", 0.0)) >= 0.60

    def _tool_topic_slug(self, shortlisted_tools: Sequence[Tool]) -> str:
        if not shortlisted_tools:
            return "topic"
        toks = [t for t in _tokenize(shortlisted_tools[0].name) if len(t) >= 2 and t not in _TOOL_STOPWORDS]
        if not toks:
            toks = [t for t in _tokenize(shortlisted_tools[0].description) if len(t) >= 3 and t not in _TOOL_STOPWORDS][:2]
        slug = normalize_slug("_".join(toks[:3]), default="topic")
        return slug[:24] if slug else "topic"

    def _infer_entity_tag(
        self,
        clause: str,
        spans: Sequence[Mapping[str, Any]],
        shortlisted_tools: Sequence[Tool] = (),
    ) -> str:
        # 1. Explicit personal-profile / user-preference statements map to 'self' so real updates/conflicts collide
        if _USER_PROFILE_CUE_RE.search(clause):
            for s in spans:
                lbl = str(s.get("label", "")).lower()
                if lbl in {"company", "organization", "product", "symbol", "symbols"} and not bool(s.get("from_regex")):
                    slug = normalize_slug(s.get("text"), default="self")
                    if slug and len(slug) >= 2 and slug not in _OPEN_SPAN_STOPWORDS:
                        return slug[:24]
            return "self"

        # 2. Ground to a distinct concrete entity/organization/product/symbol span when available
        for preferred_labels in (
            {"company", "organization", "product", "brand", "platform", "service"},
            {"symbol", "symbols", "person"},
        ):
            for s in spans:
                lbl = str(s.get("label", "")).lower()
                if lbl in preferred_labels and float(s.get("score", 0.0)) >= 0.55:
                    slug = normalize_slug(s.get("text"), default="")
                    if slug and len(slug) >= 2 and slug not in _OPEN_SPAN_STOPWORDS and not slug.isdigit():
                        return slug[:24]

        # 3. Topic-ground to the top shortlisted tool so unrelated sessions never collide on domain::self::<param>
        if shortlisted_tools:
            return self._tool_topic_slug(shortlisted_tools)

        for s in spans:
            if str(s.get("label", "")).lower() == "number":
                continue
            slug = normalize_slug(s.get("text"), default="")
            if slug and len(slug) >= 2 and slug not in _OPEN_SPAN_STOPWORDS and not slug.isdigit():
                return slug[:24]
        return "self"

    def _cosine(self, u: np.ndarray, v: np.ndarray) -> float:
        nu = float(np.linalg.norm(u))
        nv = float(np.linalg.norm(v))
        if nu == 0.0 or nv == 0.0:
            return 0.0
        return 0.5 * (float(np.dot(u, v) / (nu * nv)) + 1.0)

    def _best_field_for_span(
        self,
        span_text: str,
        span_label: str,
        clause: str,
        clause_vec: np.ndarray,
        span_vec: np.ndarray,
        fields_list: Sequence[Field],
        field_vecs: Mapping[str, np.ndarray],
        *,
        exclude_keys: set[str],
    ) -> tuple[Field | None, Any, float]:
        clause_toks = set(_tokenize(clause))
        label_toks = set(_tokenize(span_label))
        best_f: Field | None = None
        best_val: Any = None
        best_score = -1.0

        for f in fields_list:
            if f.key in exclude_keys:
                continue
            raw = span_text.strip()
            target_type = f.schema.get("type", "string")

            # Never convert opaque identifiers into numeric values.
            if target_type in {"integer", "number"}:
                if not re.fullmatch(
                    r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", raw
                ):
                    continue

            if self.conservative_v6 and not self._v6_span_supported(raw, span_label, clause, f):
                continue
            val = coerce_to_schema(span_text, f.schema)
            if val is None:
                continue

            # Preserve exact opaque identifier strings.
            if span_label.lower() == "identifier":
                if target_type != "string" or val != raw:
                    continue

                field_words = set(
                    _tokenize(f"{f.key} {f.name} {f.description}")
                )

                if not field_words.intersection({
                    "id", "identifier", "number", "no",
                    "code", "reference", "serial", "key"
                }):
                    continue
            # Strictly enforce enum membership so non-enum spans (like '3') never steal an enum field!
            enum_vals = f.schema.get("enum")
            if isinstance(enum_vals, list) and val not in enum_vals:
                continue
            ftype = f.schema.get("type", "string")
            is_pure_num = bool(re.fullmatch(r"\d+(?:\.\d+)?", span_text.strip()))
            if ftype == "string" and is_pure_num:
                f_toks_chk = set(_tokenize(f"{f.key} {f.name} {f.description}"))
                if not (f_toks_chk & {"id", "number", "no", "code", "zip", "postal", "phone", "year", "count", "wagon", "flight"}):
                    continue
            if ftype in {"integer", "number"} and isinstance(val, bool):
                continue

            # Require contextual support for identifier fields.
            if span_label.lower() == "identifier":
                generic = {
                    "id", "identifier", "number", "no",
                    "code", "reference", "serial", "key",
                    "value", "string", "the", "a", "an",
                    "of", "for", "to", "unique"
                }

                field_terms = set(
                    _tokenize(f"{f.key} {f.name}")
                ) - generic

                context_terms = set(_tokenize(clause))

                if field_terms and not any(
                    ct == ft or ct == ft + "s"
                    or ft == ct + "s"
                    for ct in context_terms
                    for ft in field_terms
                ):
                    continue

            f_vec = field_vecs.get(f.key)
            if f_vec is None:
                continue
            sim_clause = self._cosine(clause_vec, f_vec)
            sim_span = self._cosine(span_vec, f_vec)
            f_toks = set(_tokenize(f"{f.key} {f.name} {f.description}"))
            exact_label_bonus = 0.16 if normalize_slug(span_label, default="") in {f.name.lower(), f.key.lower()} else 0.0
            num_type_bonus = 0.10 if (is_pure_num and ftype in {"integer", "number"}) else 0.0
            lex = (len((clause_toks | label_toks) & f_toks) / max(1, len(f_toks))) if f_toks else 0.0
            score = 0.50 * sim_clause + 0.30 * sim_span + 0.20 * min(1.0, lex * 2.5) + exact_label_bonus + num_type_bonus
            if score > best_score:
                best_score = score
                best_f = f
                best_val = val
        return best_f, best_val, best_score

    def _build_candidates_from_clauses(
        self,
        message: str,
        kept_clauses: Sequence[tuple[str, bool, float, list[dict[str, Any]]]],
        ctx: Context,
        now: float,
        active_memories: Mapping[str, Any],
        fields_list: Sequence[Field],
        clause_vecs: Sequence[np.ndarray],
        span_vecs: Mapping[str, np.ndarray],
        field_vecs: Mapping[str, np.ndarray],
        stats: SlmExtractionStats,
        shortlisted_tools: Sequence[Tool] = (),
    ) -> Extraction:
        t0 = perf_counter()
        candidates: list[Candidate] = []
        emitted_keys: set[str] = set()
        snippets: list[str] = []

        def _make_scope() -> tuple[Scope, bool]:
            if self.default_scope_level == "persistent":
                return Scope(ctx.user, ctx.account, "persistent"), True
            if self.default_scope_level == "session":
                return Scope(ctx.user, ctx.account, "session", ctx.session), False
            return Scope(ctx.user, ctx.account, "task", ctx.task), False

        def _resolve_evidence(full_key: str, base_key: str, val: Any, is_update: bool) -> str:
            existing = active_memories.get(full_key)
            has_existing = full_key in active_memories
            if not has_existing and not self.scoped_keys and base_key in active_memories:
                existing = active_memories[base_key]
                has_existing = True
            if has_existing:
                if _values_equal(existing, val):
                    return "verified"
                if is_update:
                    return "correction"
                return "ambiguous"
            return "correction" if is_update else "new"

        scope, durable = _make_scope()
        first_domain = "general"
        first_entity = "self"
        first_conf = 0.85

        for c_i, ((clause, is_update, conf, spans), c_vec) in enumerate(zip(kept_clauses, clause_vecs)):
            clause_start = len(candidates)
            snippets.append(clause)
            domain_tag = (
                self.shortlister.infer_query_domains(clause, c_vec, top_n=1)[0]
                if self.shortlister.domain_matrix.size
                else "general"
            )
            # Combine high-precision regex IDs/codes/tickers + GLiNER spans
            code_spans = self._extract_structured_code_spans(clause)
            aug_spans = list(code_spans)
            existing_texts = {str(s.get("text", "")).strip().lower() for s in aug_spans}
            for sp in spans:
                st = str(sp.get("text", "")).strip()
                if st and st.lower() not in existing_texts:
                    aug_spans.append(dict(sp))
                    existing_texts.add(st.lower())

            owner = self._v5_select_tool(clause, shortlisted_tools)

            clause_fields = self._v5_owner_fields(
                owner, fields_list, field_vecs
            )

            if owner is not None:
                tags = self.shortlister.tool_domains_by_name.get(
                    owner.name, ()
                )

                if isinstance(tags, str):
                    tags = [tags]

                tags = sorted(t for t in tags if isinstance(t, str))

                if tags and domain_tag not in tags:
                    domain_tag = tags[0]

            entity_tag = self._infer_entity_tag(
                clause,
                aug_spans,
                [owner] if owner is not None else []
            )
            if c_i == 0:
                first_domain, first_entity, first_conf = domain_tag, entity_tag, conf
            clause_bound_keys: set[str] = set()

            # 1. Deterministic enum matches first (100% precision for cabin_class, room_type, units, etc.)
            matched_enum_phrases: list[str] = []
            for ef, eval_v, phrase in self._match_enum_fields(clause, clause_fields, aug_spans):
                matched_enum_phrases.append(phrase)
                full_k = encode_scoped_key(domain_tag, entity_tag, ef.key) if self.scoped_keys else ef.key
                if full_k in emitted_keys:
                    continue
                ev = _resolve_evidence(full_k, ef.key, eval_v, is_update)
                if ev == "correction":
                    stats.candidates_correction += 1
                try:
                    candidates.append(
                        Candidate(
                            memory=Memory(full_k, eval_v, scope, now, conf, "user"),
                            evidence=ev,
                            durable_intent=durable,
                        )
                    )
                    emitted_keys.add(full_k)
                    clause_bound_keys.add(ef.key)
                except ValueError:
                    pass

            # 2. Augment spans with explicit numeric tokens when numeric schema fields exist
            has_num_field = any(f.schema.get("type") in {"integer", "number"} for f in clause_fields)
            if has_num_field:
                for num_s in self._extract_numeric_tokens(clause):
                    if num_s.lower() not in existing_texts:
                        aug_spans.append({"text": num_s, "label": "number", "score": 0.85})
                        existing_texts.add(num_s.lower())

            # 3. Bind spans to schema fields via BGE-M3 cosine + lexical overlap (or filtered open key)
            aug_spans.sort(key=lambda s: (0 if s.get("from_regex") else 1, -float(s.get("score", 0.5))))
            for s in aug_spans[:20]:
                s_text = str(s.get("text") or "").strip()
                s_label = str(s.get("label") or "entity").strip()
                s_low = re.sub(r"[_-]+", " ", s_text.lower())
                if not s_text or s_low in _PRONOUN_STOPWORDS:
                    continue
                if any(
                    s_low == ph or re.search(
                        r"(?<!\w)" + re.escape(s_low) + r"(?!\w)",
                        ph
                    )
                    for ph in matched_enum_phrases
                ):
                    continue
                s_key_str = f"{s_label}: {s_text}"
                s_vec = span_vecs.get(s_key_str, c_vec)

                best_f, best_val, best_sc = self._best_field_for_span(
                    s_text,
                    s_label,
                    clause,
                    c_vec,
                    s_vec,
                    clause_fields,
                    field_vecs,
                    exclude_keys=clause_bound_keys,
                )
                bind_thr = self.min_bind_score if not self.allow_open_keys else max(self.min_bind_score, 0.72)
                if best_f is not None and best_val is not None and best_sc >= bind_thr:
                    full_k = encode_scoped_key(domain_tag, entity_tag, best_f.key) if self.scoped_keys else best_f.key
                    if full_k in emitted_keys:
                        continue
                    ev = _resolve_evidence(full_k, best_f.key, best_val, is_update)
                    if ev == "correction":
                        stats.candidates_correction += 1
                    try:
                        candidates.append(
                            Candidate(
                                memory=Memory(full_k, best_val, scope, now, conf, "user"),
                                evidence=ev,
                                durable_intent=durable,
                            )
                        )
                        emitted_keys.add(full_k)
                        clause_bound_keys.add(best_f.key)
                    except ValueError:
                        pass
                elif self.allow_open_keys and not self.conservative_v6 and self._is_valid_open_span(s):
                    open_base = normalize_slug(s_label, default="user_fact")
                    # Scope regex codes/identifiers cleanly so distinct IDs never collide on generic label keys
                    if s.get("from_regex"):
                        tok_h = hashlib.sha1(s_text.lower().encode("utf-8")).hexdigest()[:4]
                        open_base = f"{open_base}_{tok_h}"
                    full_k = encode_scoped_key(domain_tag, entity_tag, open_base) if self.scoped_keys else open_base
                    if full_k in emitted_keys:
                        continue
                    ev = _resolve_evidence(full_k, open_base, s_text, is_update)
                    if ev == "correction":
                        stats.candidates_correction += 1
                    try:
                        candidates.append(
                            Candidate(
                                memory=Memory(full_k, s_text, scope, now, conf, "user"),
                                evidence=ev,
                                durable_intent=durable,
                            )
                        )
                        emitted_keys.add(full_k)
                    except ValueError:
                        pass

            if self.conservative_v6:
                # Preserve the *admitted clause*, not the entire turn, even when a
                # different clause produced a candidate. Do not invent an open span key.
                if self.allow_open_keys and len(candidates) == clause_start:
                    h = hashlib.sha1(clause.strip().lower().encode("utf-8")).hexdigest()[:16]
                    note_base = f"user_note_{h}"
                    full_k = encode_scoped_key(domain_tag, entity_tag, note_base) if self.scoped_keys else note_base
                    if full_k not in emitted_keys:
                        try:
                            candidates.append(Candidate(
                                memory=Memory(full_k, clause[:220], scope, now, conf, "user"),
                                evidence=_resolve_evidence(full_k, note_base, clause[:220], is_update),
                                durable_intent=durable,
                            ))
                            emitted_keys.add(full_k)
                        except ValueError:
                            pass
                for candidate in candidates[clause_start:]:
                    key = candidate.memory.key
                    stats.candidate_sources[key] = clause
                    # Notes may be evidence, but never claim a tool-argument owner.
                    base_key = decode_scoped_key(key)[2] if self.scoped_keys else key
                    if owner is not None and not base_key.startswith("user_note_"):
                        stats.candidate_owners[key] = owner.name

        # 4. In open-key mode, emit AT MOST 1 compact user_note per turn if no KV candidate was emitted
        #    so every NLI-verified self-fact turn still retains its validated source snippet cleanly!
        joined_snips = " ".join(snippets) if snippets else ""
        if not self.conservative_v6:
            joined_snips = joined_snips[:400]
        if not self.conservative_v6 and self.allow_open_keys and not candidates and len(joined_snips.split()) >= 4:
            h6 = hashlib.sha1(joined_snips.lower().encode("utf-8")).hexdigest()[:6]
            note_base = f"user_note_{h6}"
            full_k = encode_scoped_key(first_domain, first_entity, note_base) if self.scoped_keys else note_base
            try:
                candidates.append(
                    Candidate(
                        memory=Memory(full_k, joined_snips[:220], scope, now, first_conf, "user"),
                        evidence="new",
                        durable_intent=durable,
                    )
                )
            except ValueError:
                pass

        stats.bind_ms = (perf_counter() - t0) * 1000.0
        stats.candidates_emitted = len(candidates)
        stats.source_snippet = joined_snips
        return Extraction(intent=message[:120], candidates=candidates)

    def _run_nli_sync(self, premises: list[str]) -> list[list[float]]:
        assert self.nli_fn is not None
        res = self.nli_fn(premises, list(NLI_HYPOTHESES))
        return res["entailment_scores"]

    async def _run_nli_async(self, premises: list[str]) -> list[list[float]]:
        if self.async_nli_fn is not None:
            res = self.async_nli_fn(premises, list(NLI_HYPOTHESES))
            if inspect.isawaitable(res):
                res = await res
            return res["entailment_scores"]
        assert self.nli_fn is not None
        res = await asyncio.to_thread(self.nli_fn, premises, list(NLI_HYPOTHESES))
        return res["entailment_scores"]

    def extract_turn(
        self,
        message: str,
        prior_messages: Sequence[str],
        ctx: Context,
        *,
        now: float,
        active_memories: Mapping[str, Any] | None = None,
    ) -> tuple[Extraction, list[Tool], SlmExtractionStats]:
        stats = SlmExtractionStats()
        active_memories = active_memories or {}
        clauses = split_clauses(message)
        stats.clauses_total = len(clauses)
        if not clauses:
            stats.triage_skipped = True
            return Extraction(intent=message[:120], candidates=[]), [], stats

        shortlisted_tools, shortlist_ms = self.shortlister.shortlist(
            message, top_k=self.ingest_top_k, active_memory_keys=list(active_memories.keys())
        )
        stats.shortlist_ms = shortlist_ms
        field_map, fields_list, gliner_labels = self._prepare_fields(shortlisted_tools)
        if not field_map and not self.allow_open_keys:
            stats.triage_skipped = True
            return Extraction(intent=message[:120], candidates=[]), shortlisted_tools, stats

        # 1. Batched DeBERTa-v3-NLI attribution + update classification
        premises = list(clauses) + ([message] if len(clauses) > 1 else [])
        t_nli = perf_counter()
        nli_scores = self._run_nli_sync(premises)
        stats.nli_ms = (perf_counter() - t_nli) * 1000.0
        stats.nli_calls = 1
        msg_scores = nli_scores[-1] if len(clauses) > 1 else nli_scores[0]

        kept_meta: list[tuple[str, bool, float]] = []
        for idx, cl in enumerate(clauses):
            keep, is_upd, conf = self._classify_clause(cl, nli_scores[idx], msg_scores)
            if self.conservative_v6:
                stats.clause_audit.append({
                    "clause": cl, "scores": [float(x) for x in nli_scores[idx]],
                    "message_scores": [float(x) for x in msg_scores], "kept": bool(keep), "is_update": bool(is_upd),
                })
            if keep:
                kept_meta.append((cl, is_upd, conf))
            else:
                stats.clauses_dropped_nli += 1
        stats.clauses_kept_self = len(kept_meta)
        if not kept_meta:
            stats.triage_skipped = True
            return Extraction(intent=message[:120], candidates=[]), shortlisted_tools, stats

        # 2. GLiNER span extraction ONLY on verified self-clauses
        assert self.gliner_fn is not None
        kept_clauses: list[tuple[str, bool, float, list[dict[str, Any]]]] = []
        t_gl = perf_counter()
        for cl, is_upd, conf in kept_meta:
            gl_out = self.gliner_fn(cl, gliner_labels, self.gliner_threshold) if gliner_labels else {"spans": []}
            spans = gl_out.get("spans", [])
            stats.gliner_calls += 1
            stats.gliner_spans_found += len(spans)
            kept_clauses.append((cl, is_upd, conf, spans))
        stats.gliner_ms = (perf_counter() - t_gl) * 1000.0

        # 3. Precompute embeddings for kept clauses + spans + fields
        span_texts = [
            f"{str(s.get('label') or 'entity').strip()}: {str(s.get('text') or '').strip()}"
            for _, _, _, sp in kept_clauses
            for s in sp
            if str(s.get("text") or "").strip()
        ]
        cl_texts = [c for c, _, _, _ in kept_clauses]
        f_texts = [f.semantic_text for f in fields_list]
        self.embedder.precompute(cl_texts + span_texts + f_texts)

        clause_vecs = [np.asarray(self.embedder(c), dtype=np.float32) for c in cl_texts]
        span_vecs = {st: np.asarray(self.embedder(st), dtype=np.float32) for st in dict.fromkeys(span_texts)}
        field_vecs = {f.key: np.asarray(self.embedder(f.semantic_text), dtype=np.float32) for f in fields_list}

        extraction = self._build_candidates_from_clauses(
            message, kept_clauses, ctx, now, active_memories, fields_list, clause_vecs, span_vecs, field_vecs, stats,
            shortlisted_tools=shortlisted_tools,
        )
        return extraction, shortlisted_tools, stats

    async def aextract_turn(
        self,
        message: str,
        prior_messages: Sequence[str],
        ctx: Context,
        *,
        now: float,
        active_memories: Mapping[str, Any] | None = None,
    ) -> tuple[Extraction, list[Tool], SlmExtractionStats]:
        stats = SlmExtractionStats()
        active_memories = active_memories or {}
        clauses = split_clauses(message)
        stats.clauses_total = len(clauses)
        if not clauses:
            stats.triage_skipped = True
            return Extraction(intent=message[:120], candidates=[]), [], stats

        # Fast path: single fused T4 RPC (BGE-M3 + DeBERTa-v3-NLI + GLiNER) when allow_open_keys=True!
        if self.allow_open_keys and (self.async_fused_fn is not None or self.fused_fn is not None):
            t_fused = perf_counter()
            if self.async_fused_fn is not None:
                fused_res = self.async_fused_fn(
                    message, clauses, list(GENERIC_GLINER_LABELS), list(NLI_HYPOTHESES), self.gliner_threshold
                )
                if inspect.isawaitable(fused_res):
                    fused_res = await fused_res
            else:
                assert self.fused_fn is not None
                fused_res = await asyncio.to_thread(
                    self.fused_fn,
                    message,
                    clauses,
                    list(GENERIC_GLINER_LABELS),
                    list(NLI_HYPOTHESES),
                    self.gliner_threshold,
                )
            fused_wall_ms = (perf_counter() - t_fused) * 1000.0
            # Seed embedder cache directly from fused GPU response (0 extra embed RPCs!)
            if fused_res.get("turn_embedding"):
                self.embedder._put(message, tuple(float(x) for x in fused_res["turn_embedding"]))
            for txt_k, vec_v in (fused_res.get("clause_embeddings") or {}).items():
                self.embedder._put(txt_k, tuple(float(x) for x in vec_v))
            for txt_k, vec_v in (fused_res.get("span_embeddings") or {}).items():
                self.embedder._put(txt_k, tuple(float(x) for x in vec_v))
            self.embedder.estimated_tokens += int(fused_res.get("estimated_tokens", 0))

            nli_scores = fused_res.get("entailment_scores") or []
            stats.nli_calls = 1
            stats.nli_ms = float(fused_res.get("nli_ms", fused_wall_ms * 0.35))
            stats.gliner_ms = float(fused_res.get("gliner_ms", fused_wall_ms * 0.45))

            msg_scores = nli_scores[-1] if len(clauses) > 1 else nli_scores[0]
            spans_by_clause = fused_res.get("spans_by_clause") or {}
            kept_clauses: list[tuple[str, bool, float, list[dict[str, Any]]]] = []
            for idx, cl in enumerate(clauses):
                keep, is_upd, conf = self._classify_clause(cl, nli_scores[idx], msg_scores)
                if self.conservative_v6:
                    stats.clause_audit.append({
                        "clause": cl, "scores": [float(x) for x in nli_scores[idx]],
                        "message_scores": [float(x) for x in msg_scores], "kept": bool(keep), "is_update": bool(is_upd),
                    })
                if keep:
                    sp = list(spans_by_clause.get(str(idx), spans_by_clause.get(idx, [])))
                    stats.gliner_calls += 1
                    stats.gliner_spans_found += len(sp)
                    kept_clauses.append((cl, is_upd, conf, sp))
                else:
                    stats.clauses_dropped_nli += 1
            stats.clauses_kept_self = len(kept_clauses)
            if not kept_clauses:
                stats.triage_skipped = True
                return Extraction(intent=message[:120], candidates=[]), [], stats

            # Local CPU shortlist using cached turn_embedding (0 extra RPCs!)
            shortlisted_tools, shortlist_ms = await self.shortlister.ashortlist(
                message, top_k=self.ingest_top_k, active_memory_keys=list(active_memories.keys())
            )
            stats.shortlist_ms = shortlist_ms + float(fused_res.get("embed_ms", 0.0))
            _, fields_list, _ = self._prepare_fields(shortlisted_tools)

            # Include regex span texts too so they can bind cleanly via BGE-M3
            cl_texts = [c for c, _, _, _ in kept_clauses]
            span_texts = [
                f"{str(s.get('label') or 'entity').strip()}: {str(s.get('text') or '').strip()}"
                for clause, _, _, sp in kept_clauses
                for s in (
                    list(sp)
                    + self._extract_structured_code_spans(clause)
                    + [
                        {"label": "number", "text": n}
                        for n in self._extract_numeric_tokens(clause)
                    ]
                )
                if str(s.get("text") or "").strip()
            ]
            f_texts = [f.semantic_text for f in fields_list]
            missing_texts = [t for t in (cl_texts + span_texts + f_texts) if t not in self.embedder._cache]
            if missing_texts:
                await self.embedder.aprecompute(missing_texts)

            clause_vecs = [np.asarray(self.embedder(c), dtype=np.float32) for c in cl_texts]
            span_vecs = {st: np.asarray(self.embedder(st), dtype=np.float32) for st in dict.fromkeys(span_texts)}
            field_vecs = {f.key: np.asarray(self.embedder(f.semantic_text), dtype=np.float32) for f in fields_list}

            extraction = self._build_candidates_from_clauses(
                message, kept_clauses, ctx, now, active_memories, fields_list, clause_vecs, span_vecs, field_vecs, stats,
                shortlisted_tools=shortlisted_tools,
            )
            return extraction, shortlisted_tools, stats

        shortlisted_tools, shortlist_ms = await self.shortlister.ashortlist(
            message, top_k=self.ingest_top_k, active_memory_keys=list(active_memories.keys())
        )
        stats.shortlist_ms = shortlist_ms
        field_map, fields_list, gliner_labels = self._prepare_fields(shortlisted_tools)
        if not field_map and not self.allow_open_keys:
            stats.triage_skipped = True
            return Extraction(intent=message[:120], candidates=[]), shortlisted_tools, stats

        premises = list(clauses) + ([message] if len(clauses) > 1 else [])
        t_nli = perf_counter()
        nli_scores = await self._run_nli_async(premises)
        stats.nli_ms = (perf_counter() - t_nli) * 1000.0
        stats.nli_calls = 1
        msg_scores = nli_scores[-1] if len(clauses) > 1 else nli_scores[0]

        kept_meta: list[tuple[str, bool, float]] = []
        for idx, cl in enumerate(clauses):
            keep, is_upd, conf = self._classify_clause(cl, nli_scores[idx], msg_scores)
            if self.conservative_v6:
                stats.clause_audit.append({
                    "clause": cl, "scores": [float(x) for x in nli_scores[idx]],
                    "message_scores": [float(x) for x in msg_scores], "kept": bool(keep), "is_update": bool(is_upd),
                })
            if keep:
                kept_meta.append((cl, is_upd, conf))
            else:
                stats.clauses_dropped_nli += 1
        stats.clauses_kept_self = len(kept_meta)
        if not kept_meta:
            stats.triage_skipped = True
            return Extraction(intent=message[:120], candidates=[]), shortlisted_tools, stats

        kept_clauses_std: list[tuple[str, bool, float, list[dict[str, Any]]]] = []
        t_gl = perf_counter()
        for cl, is_upd, conf in kept_meta:
            if not gliner_labels:
                gl_out = {"spans": []}
            elif self.async_gliner_fn is not None:
                gl_out = self.async_gliner_fn(cl, gliner_labels, self.gliner_threshold)
                if inspect.isawaitable(gl_out):
                    gl_out = await gl_out
            else:
                assert self.gliner_fn is not None
                gl_out = await asyncio.to_thread(self.gliner_fn, cl, gliner_labels, self.gliner_threshold)
            spans = gl_out.get("spans", [])
            stats.gliner_calls += 1
            stats.gliner_spans_found += len(spans)
            kept_clauses_std.append((cl, is_upd, conf, spans))
        stats.gliner_ms = (perf_counter() - t_gl) * 1000.0

        span_texts = [
            f"{str(s.get('label') or 'entity').strip()}: {str(s.get('text') or '').strip()}"
            for _, _, _, sp in kept_clauses_std
            for s in sp
            if str(s.get("text") or "").strip()
        ]
        cl_texts = [c for c, _, _, _ in kept_clauses_std]
        f_texts = [f.semantic_text for f in fields_list]
        await self.embedder.aprecompute(cl_texts + span_texts + f_texts)

        cl_embs = await self.embedder.aembed_many(cl_texts)
        clause_vecs = [np.asarray(v, dtype=np.float32) for v in cl_embs]
        uniq_spans = list(dict.fromkeys(span_texts))
        sp_embs = await self.embedder.aembed_many(uniq_spans) if uniq_spans else []
        span_vecs = {st: np.asarray(v, dtype=np.float32) for st, v in zip(uniq_spans, sp_embs)}
        f_embs = await self.embedder.aembed_many(f_texts) if f_texts else []
        field_vecs = {f.key: np.asarray(v, dtype=np.float32) for f, v in zip(fields_list, f_embs)}

        extraction = self._build_candidates_from_clauses(
            message, kept_clauses_std, ctx, now, active_memories, fields_list, clause_vecs, span_vecs, field_vecs, stats,
            shortlisted_tools=shortlisted_tools,
        )
        return extraction, shortlisted_tools, stats
