"""Telemetria real de consumo de tokens e estimativa de custo (USD / BRL) por turno e cliente.

Suporta tanto LangChain Gemini (`ChatGoogleGenerativeAI`) quanto LangChain OpenAI (`ChatOpenAI`),
extrai `input_tokens`, `cached_tokens`, `output_tokens` e `reasoning_tokens`, calcula o custo
com desconto real de Prompt Caching e persiste agregados diários/mensais no Redis (com fallback
em memória).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from redis.exceptions import RedisError

from src.core.schemas import utcnow

logger = logging.getLogger("lobo.usage")

# Tabela oficial de preços (USD por 1.000.000 de tokens):
# (input_normal, input_cached, output_incluindo_thinking) — referência dez/2026
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float, float]] = {
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-6.1-terra": (1.00, 0.05, 5.00),
    "gpt-6.2-sol": (2.00, 0.10, 10.00),
    "gpt-6.2-astra": (8.00, 0.40, 40.00),
    "gemini-3.5-flash-lite": (0.30, 0.03, 2.50),
    "gemini-3.8-flash": (0.75, 0.075, 3.75),
    "gemini-4-hydrogen": (1.50, 0.075, 7.50),
    "gemini-4-argon": (4.00, 0.20, 20.00),
    "gemini-3-pro": (2.00, 0.20, 12.00),
    "gemini-2.5-pro": (2.00, 0.20, 12.00),
}


def normalize_model_key(model_name: str | None) -> str:
    raw = (model_name or "").strip().lower().removeprefix("models/")
    if not raw:
        return "unknown"
    if raw in MODEL_PRICING_USD_PER_1M:
        return raw
    # Casa snapshots datados ou variações (ex.: gpt-6.2-sol-healthcare -> gpt-6.2-sol)
    for key in sorted(MODEL_PRICING_USD_PER_1M.keys(), key=len, reverse=True):
        if raw.startswith(key):
            return key
    return raw


def get_model_pricing(model_name: str | None) -> tuple[float, float, float]:
    """Retorna `(input_usd, cached_input_usd, output_usd)` por 1M tokens."""
    key = normalize_model_key(model_name)
    if key in ("deterministic", "unknown", "default"):
        return (0.0, 0.0, 0.0)
    if key in MODEL_PRICING_USD_PER_1M:
        return MODEL_PRICING_USD_PER_1M[key]
    return MODEL_PRICING_USD_PER_1M["gemini-3.8-flash"]


def estimate_cost_usd(
    model_name: str | None,
    *,
    input_tokens: int = 0,
    cached_tokens: int = 0,
    output_tokens: int = 0,
    reasoning_tokens: int = 0,
) -> float:
    """Calcula custo estimado em USD considerando Prompt Caching (`cached_tokens` dentro de `input_tokens`)."""
    del reasoning_tokens  # já incluído em `output_tokens` na cobrança de Gemini e OpenAI
    in_tok = max(0, int(input_tokens or 0))
    cached_tok = min(in_tok, max(0, int(cached_tokens or 0)))
    uncached_in = max(0, in_tok - cached_tok)
    out_tok = max(0, int(output_tokens or 0))
    if in_tok == 0 and out_tok == 0:
        return 0.0
    p_in, p_cache, p_out = get_model_pricing(model_name)
    cost = (uncached_in * p_in + cached_tok * p_cache + out_tok * p_out) / 1_000_000.0
    return round(cost, 8)


def _safe_int(val: Any) -> int:
    try:
        return max(0, int(val or 0))
    except (TypeError, ValueError):
        return 0


def extract_llm_usage(ai_message: Any) -> dict[str, int]:
    """Extrai contadores de tokens de uma `AIMessage` (LangChain Gemini ou OpenAI).

    Retorna zeros quando o modelo é determinístico ou não expõe metadados de uso.
    """
    input_tokens = 0
    cached_tokens = 0
    output_tokens = 0
    reasoning_tokens = 0
    total_tokens = 0

    um = getattr(ai_message, "usage_metadata", None)
    if isinstance(um, dict):
        input_tokens = _safe_int(um.get("input_tokens"))
        output_tokens = _safe_int(um.get("output_tokens"))
        total_tokens = _safe_int(um.get("total_tokens"))

        in_details = um.get("input_token_details")
        if isinstance(in_details, dict):
            cached_tokens = _safe_int(
                in_details.get("cache_read")
                or in_details.get("cached_tokens")
                or in_details.get("cached_content_tokens")
            )

        out_details = um.get("output_token_details")
        if isinstance(out_details, dict):
            reasoning_tokens = _safe_int(
                out_details.get("reasoning")
                or out_details.get("reasoning_tokens")
                or out_details.get("thoughts")
            )

    rm = getattr(ai_message, "response_metadata", None)
    if isinstance(rm, dict):
        # OpenAI response_metadata.token_usage
        tu = rm.get("token_usage")
        if isinstance(tu, dict):
            if input_tokens == 0:
                input_tokens = _safe_int(tu.get("prompt_tokens") or tu.get("input_tokens"))
            if output_tokens == 0:
                output_tokens = _safe_int(tu.get("completion_tokens") or tu.get("output_tokens"))
            if total_tokens == 0:
                total_tokens = _safe_int(tu.get("total_tokens"))
            if cached_tokens == 0 and isinstance(tu.get("prompt_tokens_details"), dict):
                cached_tokens = _safe_int(tu["prompt_tokens_details"].get("cached_tokens"))
            if reasoning_tokens == 0 and isinstance(tu.get("completion_tokens_details"), dict):
                reasoning_tokens = _safe_int(tu["completion_tokens_details"].get("reasoning_tokens"))

        # Google GenAI response_metadata.usage_metadata
        gum = rm.get("usage_metadata")
        if isinstance(gum, dict):
            if input_tokens == 0:
                input_tokens = _safe_int(gum.get("prompt_token_count"))
            if cached_tokens == 0:
                cached_tokens = _safe_int(gum.get("cached_content_token_count"))
            thoughts = _safe_int(gum.get("thoughts_token_count"))
            if reasoning_tokens == 0 and thoughts:
                reasoning_tokens = thoughts
            if output_tokens == 0:
                candidates = _safe_int(gum.get("candidates_token_count"))
                output_tokens = candidates + thoughts
            if total_tokens == 0:
                total_tokens = _safe_int(gum.get("total_token_count"))

    cached_tokens = min(cached_tokens, input_tokens) if input_tokens else 0
    if total_tokens == 0:
        total_tokens = input_tokens + output_tokens

    return {
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
    }


def build_turn_usage_summary(
    *,
    model: str | None,
    llm_calls: int,
    input_tokens: int,
    cached_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    total_tokens: int | None = None,
    usd_to_brl_rate: float = 5.80,
) -> dict[str, Any]:
    """Monta o resumo serializável de uso de tokens e custo estimado de um turno."""
    cost_usd = estimate_cost_usd(
        model,
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
    )
    in_tok = max(0, int(input_tokens or 0))
    cache_tok = min(in_tok, max(0, int(cached_tokens or 0)))
    out_tok = max(0, int(output_tokens or 0))
    reas_tok = max(0, int(reasoning_tokens or 0))
    tot_tok = max(0, int(total_tokens if total_tokens is not None else (in_tok + out_tok)))
    return {
        "model": normalize_model_key(model) if model else "unknown",
        "llm_calls": max(0, int(llm_calls or 0)),
        "input_tokens": in_tok,
        "cached_tokens": cache_tok,
        "output_tokens": out_tok,
        "reasoning_tokens": reas_tok,
        "total_tokens": tot_tok,
        "cache_hit_ratio": round(cache_tok / in_tok, 4) if in_tok > 0 else 0.0,
        "estimated_cost_usd": round(cost_usd, 6),
        "estimated_cost_brl": round(cost_usd * float(usd_to_brl_rate or 5.80), 4),
    }


def _empty_bucket(period: str) -> dict[str, Any]:
    return {
        "period": period,
        "turns": 0,
        "llm_calls": 0,
        "followup_calls": 0,
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
        "estimated_cost_usd": 0.0,
        "by_model": {},
    }


def _enrich_bucket(bucket: dict[str, Any], *, usd_to_brl_rate: float) -> dict[str, Any]:
    out = dict(bucket)
    rate = float(usd_to_brl_rate or 5.80)
    cost_usd = float(out.get("estimated_cost_usd") or 0.0)
    in_tok = _safe_int(out.get("input_tokens"))
    cache_tok = _safe_int(out.get("cached_tokens"))
    out["estimated_cost_usd"] = round(cost_usd, 6)
    out["estimated_cost_brl"] = round(cost_usd * rate, 4)
    out["cache_hit_ratio"] = round(cache_tok / in_tok, 4) if in_tok > 0 else 0.0
    by_model_enriched: dict[str, Any] = {}
    for m_key, m_data in (out.get("by_model") or {}).items():
        if not isinstance(m_data, dict):
            continue
        mc_usd = float(m_data.get("estimated_cost_usd") or 0.0)
        m_in = _safe_int(m_data.get("input_tokens"))
        m_cache = _safe_int(m_data.get("cached_tokens"))
        by_model_enriched[m_key] = {
            **m_data,
            "estimated_cost_usd": round(mc_usd, 6),
            "estimated_cost_brl": round(mc_usd * rate, 4),
            "cache_hit_ratio": round(m_cache / m_in, 4) if m_in > 0 else 0.0,
        }
    out["by_model"] = by_model_enriched
    return out


class UsageTracker:
    """Persiste consumo agregado de tokens e custo estimado por `(tenant_id, YYYY-MM)` e `(tenant_id, YYYY-MM-DD)`."""

    def __init__(
        self,
        redis: Any | None = None,
        *,
        prefix: str = "lobo:usage",
        month_ttl_seconds: int = 90 * 24 * 3600,
        day_ttl_seconds: int = 35 * 24 * 3600,
    ) -> None:
        self._redis = redis
        self._prefix = prefix
        self._month_ttl = month_ttl_seconds
        self._day_ttl = day_ttl_seconds
        self._memory: dict[str, dict[str, Any]] = {}

    def _month_key(self, tenant_id: str, month_str: str) -> str:
        return f"{self._prefix}:month:{tenant_id}:{month_str}"

    def _day_key(self, tenant_id: str, day_str: str) -> str:
        return f"{self._prefix}:day:{tenant_id}:{day_str}"

    async def _load_bucket(self, key: str, period: str) -> dict[str, Any]:
        if self._redis is not None:
            try:
                raw = await self._redis.get(key)
                if raw:
                    decoded = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
                    parsed = json.loads(decoded)
                    if isinstance(parsed, dict):
                        base = _empty_bucket(period)
                        base.update(parsed)
                        if not isinstance(base.get("by_model"), dict):
                            base["by_model"] = {}
                        return base
            except (RedisError, OSError, ValueError, TypeError):
                logger.debug("Fallback em memória ao ler uso em %s", key)
        mem = self._memory.get(key)
        if isinstance(mem, dict):
            return json.loads(json.dumps(mem))
        return _empty_bucket(period)

    async def _save_bucket(self, key: str, bucket: dict[str, Any], ttl: int) -> None:
        self._memory[key] = json.loads(json.dumps(bucket))
        if self._redis is not None:
            try:
                await self._redis.set(key, json.dumps(bucket, ensure_ascii=False), ex=ttl)
            except (RedisError, OSError):
                logger.debug("Fallback em memória ao gravar uso em %s", key)

    @staticmethod
    def _apply_delta(
        bucket: dict[str, Any],
        *,
        model: str,
        turns: int,
        llm_calls: int,
        followup_calls: int,
        input_tokens: int,
        cached_tokens: int,
        output_tokens: int,
        reasoning_tokens: int,
        total_tokens: int,
        cost_usd: float,
    ) -> dict[str, Any]:
        bucket["turns"] = _safe_int(bucket.get("turns")) + max(0, turns)
        bucket["llm_calls"] = _safe_int(bucket.get("llm_calls")) + max(0, llm_calls)
        bucket["followup_calls"] = _safe_int(bucket.get("followup_calls")) + max(0, followup_calls)
        bucket["input_tokens"] = _safe_int(bucket.get("input_tokens")) + max(0, input_tokens)
        bucket["cached_tokens"] = _safe_int(bucket.get("cached_tokens")) + max(0, cached_tokens)
        bucket["output_tokens"] = _safe_int(bucket.get("output_tokens")) + max(0, output_tokens)
        bucket["reasoning_tokens"] = _safe_int(bucket.get("reasoning_tokens")) + max(0, reasoning_tokens)
        bucket["total_tokens"] = _safe_int(bucket.get("total_tokens")) + max(0, total_tokens)
        bucket["estimated_cost_usd"] = round(float(bucket.get("estimated_cost_usd") or 0.0) + cost_usd, 8)

        by_model = bucket.setdefault("by_model", {})
        entry = by_model.get(model)
        if not isinstance(entry, dict):
            entry = {
                "llm_calls": 0,
                "followup_calls": 0,
                "input_tokens": 0,
                "cached_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
                "estimated_cost_usd": 0.0,
            }
            by_model[model] = entry
        entry["llm_calls"] = _safe_int(entry.get("llm_calls")) + max(0, llm_calls)
        entry["followup_calls"] = _safe_int(entry.get("followup_calls")) + max(0, followup_calls)
        entry["input_tokens"] = _safe_int(entry.get("input_tokens")) + max(0, input_tokens)
        entry["cached_tokens"] = _safe_int(entry.get("cached_tokens")) + max(0, cached_tokens)
        entry["output_tokens"] = _safe_int(entry.get("output_tokens")) + max(0, output_tokens)
        entry["reasoning_tokens"] = _safe_int(entry.get("reasoning_tokens")) + max(0, reasoning_tokens)
        entry["total_tokens"] = _safe_int(entry.get("total_tokens")) + max(0, total_tokens)
        entry["estimated_cost_usd"] = round(float(entry.get("estimated_cost_usd") or 0.0) + cost_usd, 8)
        return bucket

    async def record(
        self,
        tenant_id: str,
        *,
        model: str | None,
        input_tokens: int = 0,
        cached_tokens: int = 0,
        output_tokens: int = 0,
        reasoning_tokens: int = 0,
        total_tokens: int | None = None,
        turns: int = 0,
        llm_calls: int = 1,
        followup_calls: int = 0,
        at: datetime | None = None,
    ) -> dict[str, Any]:
        """Registra um turno ou chamada de follow-up nos agregados mensal e diário (nunca levanta erro)."""
        ts = at or utcnow()
        month_str = ts.strftime("%Y-%m")
        day_str = ts.strftime("%Y-%m-%d")
        model_key = normalize_model_key(model)
        in_tok = _safe_int(input_tokens)
        cache_tok = min(in_tok, _safe_int(cached_tokens))
        out_tok = _safe_int(output_tokens)
        reas_tok = _safe_int(reasoning_tokens)
        tot_tok = _safe_int(total_tokens) if total_tokens is not None else (in_tok + out_tok)
        cost_usd = estimate_cost_usd(
            model_key,
            input_tokens=in_tok,
            cached_tokens=cache_tok,
            output_tokens=out_tok,
            reasoning_tokens=reas_tok,
        )

        try:
            m_key = self._month_key(tenant_id, month_str)
            m_bucket = await self._load_bucket(m_key, month_str)
            self._apply_delta(
                m_bucket,
                model=model_key,
                turns=turns,
                llm_calls=llm_calls,
                followup_calls=followup_calls,
                input_tokens=in_tok,
                cached_tokens=cache_tok,
                output_tokens=out_tok,
                reasoning_tokens=reas_tok,
                total_tokens=tot_tok,
                cost_usd=cost_usd,
            )
            await self._save_bucket(m_key, m_bucket, self._month_ttl)

            d_key = self._day_key(tenant_id, day_str)
            d_bucket = await self._load_bucket(d_key, day_str)
            self._apply_delta(
                d_bucket,
                model=model_key,
                turns=turns,
                llm_calls=llm_calls,
                followup_calls=followup_calls,
                input_tokens=in_tok,
                cached_tokens=cache_tok,
                output_tokens=out_tok,
                reasoning_tokens=reas_tok,
                total_tokens=tot_tok,
                cost_usd=cost_usd,
            )
            await self._save_bucket(d_key, d_bucket, self._day_ttl)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Falha silenciosa ao gravar telemetria de uso (%s)", type(exc).__name__)

        return {
            "model": model_key,
            "input_tokens": in_tok,
            "cached_tokens": cache_tok,
            "output_tokens": out_tok,
            "reasoning_tokens": reas_tok,
            "total_tokens": tot_tok,
            "estimated_cost_usd": round(cost_usd, 6),
        }

    async def get_tenant_usage(
        self,
        tenant_id: str,
        *,
        now: datetime | None = None,
        usd_to_brl_rate: float = 5.80,
    ) -> dict[str, Any]:
        ts = now or utcnow()
        month_str = ts.strftime("%Y-%m")
        day_str = ts.strftime("%Y-%m-%d")
        m_bucket = await self._load_bucket(self._month_key(tenant_id, month_str), month_str)
        d_bucket = await self._load_bucket(self._day_key(tenant_id, day_str), day_str)
        return {
            "tenant_id": tenant_id,
            "usd_to_brl_rate": float(usd_to_brl_rate or 5.80),
            "month": _enrich_bucket(m_bucket, usd_to_brl_rate=usd_to_brl_rate),
            "today": _enrich_bucket(d_bucket, usd_to_brl_rate=usd_to_brl_rate),
        }


__all__ = [
    "MODEL_PRICING_USD_PER_1M",
    "UsageTracker",
    "build_turn_usage_summary",
    "estimate_cost_usd",
    "extract_llm_usage",
    "get_model_pricing",
    "normalize_model_key",
]
