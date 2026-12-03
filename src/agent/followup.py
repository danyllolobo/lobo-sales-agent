"""Motor de Régua de Follow-up Progressiva e Humanizada para leads inativos no WhatsApp.

Como funciona a Cadência Progressiva Real (não usa tempo fixo repetido):
- Etapa 1 (`warm_check` — ex.: 2h ou 30min após silêncio): Retomada leve sobre a dúvida/produto consultado.
- Etapa 2 (`value_reinforce` — ex.: +1 dia / 24h após o 1º toque): Reforço de diferencial (parcelamento sem juros,
  frete grátis, reembolso ou horário na agenda da semana).
- Etapa 3 (`objection_break` — ex.: +3 dias / 72h após o 2º toque): Pergunta consultiva curta para destravar
  objeção ou saber se o cliente ainda busca a solução.
- Etapa 4 (`breakup` — ex.: +7 dias após o 3º toque): Encerramento elegante sem pressão ("vou encerrar seu
  atendimento por aqui para não incomodar, mas continuo à disposição").

Regras de Segurança:
1. Só avalia tenants ativos com `followup_enabled=True` e cujo plano permita follow-up (ou quando `force=True`).
2. Só envia para leads em `in_progress` ou `qualified` cuja última mensagem tenha sido da IA (`last_role in ("ia", "ai")`).
3. NUNCA envia se a IA estiver pausada (`lead.ai_paused` ou `pause_registry.is_paused`), nem em `visit_scheduled` / `human_handoff`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.agent.graph import LeadConversationStore
from src.agent.jev_guard import load_session_authorized_prices, verify_no_unbacked_prices
from src.config import Settings
from src.core.schemas import (
    PLAN_SPECS,
    FollowUpStep,
    LeadProfile,
    LeadStatus,
    OutgoingMessage,
    Provider,
    Segment,
    StandardTag,
    TenantConfig,
    default_followup_steps,
    effective_sales_intensity,
    mask_phone,
    sanitize_whatsapp_formatting,
    utcnow,
)
from src.core.usage import UsageTracker, extract_llm_usage
from src.gateways.base import WhatsAppGateway
from src.tools.handoff import AIPauseRegistry
from src.tools.tenant_data import TenantData, TenantDataStore

logger = logging.getLogger("lobo.agent.followup")


def _load_followup_history(lead: LeadProfile) -> list[dict[str, Any]]:
    raw = lead.attributes.get("followup_history")
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
    except Exception:  # noqa: BLE001
        pass
    return []


def _append_followup_history(lead: LeadProfile, event: dict[str, Any]) -> None:
    history = _load_followup_history(lead)
    history.append(event)
    if len(history) > 40:
        history = history[-40:]
    lead.attributes["followup_history"] = json.dumps(history, ensure_ascii=False)


def _extract_first_name(raw_name: str | None) -> str:
    parts = (raw_name or "").strip().split()
    if not parts:
        return ""
    if parts[0].lower().rstrip(".") in ("dr", "dra", "sr", "sra", "prof", "profa") and len(parts) > 1:
        first_name = f"{parts[0]} {parts[1]}"
    else:
        first_name = parts[0]
    if first_name.lower() in ("lead", "cliente", "não", "nao"):
        return ""
    return first_name


def resolve_effective_steps(t_cfg: TenantConfig) -> list[FollowUpStep]:
    """Retorna a lista de etapas progressivas do tenant, respeitando o teto do plano e overrides.

    A tabela de etapas do painel (`followup_steps`) é a fonte da verdade: se ela foi configurada, todas as
    suas etapas valem (limitadas ao teto do plano). `followup_max_attempts` só limita a régua padrão legada.
    """
    explicit_steps = bool(t_cfg.followup_steps) and "followup_steps" in t_cfg.model_fields_set
    steps = list(t_cfg.followup_steps) if t_cfg.followup_steps else default_followup_steps()
    if not steps:
        steps = default_followup_steps()
    # Compatibilidade: se o usuário/teste alterou `followup_delay_minutes` do padrão 120 e manteve o step 1 em 120
    if t_cfg.followup_delay_minutes != 120 and steps[0].delay_minutes == 120:
        steps[0] = steps[0].model_copy(update={"delay_minutes": t_cfg.followup_delay_minutes})

    plan_spec = PLAN_SPECS.get(t_cfg.plan_tier) or PLAN_SPECS["pro"]
    max_plan_steps = int(plan_spec.get("max_followup_steps") or 4)
    attempts_cap = len(steps) if explicit_steps else max(1, t_cfg.followup_max_attempts)
    limit = min(len(steps), attempts_cap, max(1, max_plan_steps))
    return steps[:limit]


_CARD_ITEM_TITLE_RE = re.compile(r"^\*([^*\n]{4,90})\*$")
_CARD_TITLE_IGNORE_RE = re.compile(
    r"^(?:à vista|no cartão|base\s*\+\s*colchão|até\s+\d+x|investimento|parcelamento|garantia)\b",
    re.IGNORECASE,
)


def _extract_last_presented_item(history: list[Any] | None) -> str | None:
    for msg in reversed(list(history or [])):
        if isinstance(msg, HumanMessage):
            continue
        txt = _extract_llm_text(getattr(msg, "content", ""))
        for line in txt.splitlines():
            m = _CARD_ITEM_TITLE_RE.match(line.strip())
            if m:
                title = m.group(1).strip().rstrip(":")
                if title and not _CARD_TITLE_IGNORE_RE.match(title):
                    return title
    return None


def _history_has_preference_clue(history: list[Any] | None) -> bool:
    joined = " ".join(_extract_llm_text(getattr(m, "content", "")) for m in list(history or [])).lower()
    return any(
        kw in joined
        for kw in (
            "molas ensacadas",
            "ortopédic",
            "espuma",
            "mais firme",
            "mais macio",
            "intermediári",
            "d45",
            "d33",
        )
    )


def build_followup_message(
    lead: LeadProfile,
    display_name: str,
    segment: Segment,
    *,
    step: FollowUpStep | None = None,
    history: list[Any] | None = None,
) -> str:
    """Gera a mensagem da etapa atual da régua (1º toque, +1 dia, +3 dias ou +7 dias break-up)."""
    first_name = _extract_first_name(lead.name)
    greeting = f"Oi, {first_name}! Tudo bem?" if first_name else "Oi! Tudo bem por aí?"
    strategy = step.strategy if step is not None else "warm_check"

    if step is not None and step.custom_message and step.custom_message.strip():
        msg = step.custom_message.strip()
        msg = msg.replace("{nome}", first_name or "tudo bem").replace("{empresa}", display_name)
        return msg

    size = lead.attributes.get("tamanho")
    firmeza = lead.attributes.get("firmeza")
    tecnologia = lead.attributes.get("tecnologia")
    specialty = lead.attributes.get("especialidade")
    city = lead.attributes.get("bairro") or lead.attributes.get("cidade")
    presented_item = _extract_last_presented_item(history)
    has_pref_clue = bool(firmeza or tecnologia or _history_has_preference_clue(history))

    # Etapa 4 — Break-up / Encerramento elegante (+7 dias)
    if strategy == "breakup":
        return (
            f"Oi{f', {first_name}' if first_name else ''}! Tudo joia? 😊 "
            f"Como não conseguimos continuar por aqui, vou encerrar seu atendimento na {display_name} "
            "pra não ficar te mandando mensagem. Quando quiser retomar, é só dar um oi!"
        )

    # Etapa 3 — Quebra de objeção / Reativação (+3 dias)
    if strategy == "objection_break":
        if segment is Segment.MATTRESS:
            item_ref = f"*{presented_item}*" if presented_item else (f"o colchão {size}" if size else "o colchão novo")
            return (
                f"{first_name}, tudo bom? Sei que a semana é corrida! " if first_name else "Oi, tudo bom? Sei que a semana é corrida! "
            ) + (
                f"Você ainda tá vendo {item_ref} aqui na {display_name} ou quer comparar outra opção pra gente fechar certinho?"
            )
        if segment is Segment.PSYCHOLOGY:
            return (
                f"Oi{f', {first_name}' if first_name else ''}! Passando por aqui da {display_name} "
                "pra saber se você ainda quer ver um horário pra este mês ou se prefere deixar mais pra frente."
            )
        return (
            f"Oi{f', {first_name}' if first_name else ''}, tudo joia? Sei que a rotina é corrida! "
            f"Você ainda pensa em avançar com a {display_name} agora ou prefere deixar pro próximo mês?"
        )

    # Etapa 2 — Reforço de Valor / Condição (+1 dia)
    if strategy == "value_reinforce":
        if segment is Segment.MATTRESS:
            if presented_item:
                return (
                    f"{first_name}, passando rapidinho! 😊 " if first_name else "Oi! Passando rapidinho 😊 "
                ) + (
                    f"Ainda consigo manter aquela condição do *{presented_item}* e entrega grátis na {display_name}. "
                    "Quer que eu já deixe reservado pra você ou prefere dar um pulo na loja pra experimentar?"
                )
            item_part = f"pro {size}" if size else "nos modelos da loja"
            return (
                f"{greeting} 😊 Passando pra avisar que ainda consigo segurar até 10x sem juros "
                f"(ou desconto no Pix à vista) e entrega grátis aqui na {display_name} {item_part}. "
                "Prefere fechar por aqui ou dar uma passada na loja pra testar?"
            )
        if segment is Segment.PSYCHOLOGY:
            return (
                f"{greeting} 😊 Aqui na {display_name} abriram novos horários na agenda desta semana "
                "(com recibo detalhado pra reembolso no plano de saúde). Quer que eu veja o melhor dia pra você?"
            )
        if segment is Segment.POOLS:
            return (
                f"{greeting} Nossa equipe técnica da {display_name} vai estar na sua região esta semana. "
                "Quer aproveitar pra gente agendar a visita no seu espaço sem compromisso?"
            )
        return (
            f"{greeting} 😊 Passando aqui da {display_name} porque ainda consigo manter aquela condição "
            "que a gente conversou ontem. Ficou alguma dúvida pra avançar?"
        )

    # Etapa 1 — Retomada Quente no mesmo dia (warm_check — leve e natural como um atendente real)
    if segment is Segment.MATTRESS:
        if presented_item:
            return (
                f"Oi{f', {first_name}' if first_name else ''}! Conseguiu ver minha última mensagem sobre o "
                f"*{presented_item}*? Ficou alguma dúvida?"
            )
        if size and has_pref_clue:
            pref_label = firmeza or tecnologia or "nessa linha"
            return (
                f"Oi{f', {first_name}' if first_name else ''}! Você viu minha última mensagem sobre o colchão "
                f"{size} ({pref_label})? Ficou alguma dúvida?"
            )
        if size:
            return (
                f"{greeting} 😊 Você conseguiu ver minha última mensagem sobre o colchão {size}? "
                "Ficou alguma dúvida?"
            )
        return (
            f"{greeting} 😊 Conseguiu ver minha última mensagem aqui da {display_name}? "
            "Ficou alguma dúvida que eu possa te ajudar?"
        )

    if segment is Segment.PSYCHOLOGY:
        if specialty:
            return (
                f"{greeting} 😊 Passando aqui da {display_name} pra saber se ficou alguma dúvida "
                f"sobre o atendimento de {specialty}. Se quiser, posso ver os horários desta semana pra você."
            )
        return (
            f"{greeting} 😊 Passando aqui da {display_name} pra saber se ficou alguma dúvida "
            "sobre nossos atendimentos e horários desta semana."
        )

    if segment is Segment.POOLS:
        loc_part = f" aí em {city}" if city else ""
        return (
            f"{greeting} Passando aqui da {display_name} pra saber se você já conseguiu medir o espaço do terreno{loc_part}. "
            "Quer que eu separe um horário pra nossa visita técnica?"
        )

    return (
        f"{greeting} 😊 Passando aqui da {display_name} pra saber se ficou alguma dúvida sobre o que conversamos. "
        "Consegue falar rapidinho por aqui?"
    )


_STRATEGY_OBJECTIVES: dict[str, str] = {
    "warm_check": (
        "Etapa 1 (1º toque — leve e ultra-natural como atendente humano): escreva 1 ou 2 linhas bem curtas e espontâneas "
        "checando se o cliente viu a última mensagem e se ficou alguma dúvida (ex.: 'Olá, [Nome]! Conseguiu ver minha "
        "última mensagem sobre o [item/assunto]? Ficou alguma dúvida?' ou 'Oi, [Nome]! Tudo bem? Você viu o que te "
        "mandei agora pouco?'). Sem textão nem excesso de argumentos de venda ainda — deixe o aprofundamento pro 2º toque."
    ),
    "value_reinforce": (
        "Etapa 2 (Reforço de valor persuasivo): agora sim aprofunde com base na conversa — conecte um diferencial real "
        "da empresa (pronta-entrega, garantia, teste presencial no showroom, entrega na região, condição autorizada "
        "ou horário disponível) ao item exato que o cliente estava vendo, sem repetir o 1º toque."
    ),
    "objection_break": (
        "Etapa 3 (Destravar objeção com empatia): reconheça que a rotina é corrida, aborde de leve uma possível "
        "dúvida (conforto, prazo ou condição) oferecendo comparação prática ou visita sem compromisso, com 1 pergunta leve."
    ),
    "breakup": (
        "Etapa 4 (Despedida elegante sem pressão): avise com cordialidade que vai encerrar o contato por aqui "
        "para não incomodar, deixando a porta aberta caso decida retomar depois."
    ),
}


def _extract_llm_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type", "text") == "text" and item.get("text"):
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts).strip()
    return str(content or "").strip()


_EXPENSIVE_OPENAI_MODELS: frozenset[str] = frozenset(
    {"gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra"}
)
_EXPENSIVE_GEMINI_MODELS: frozenset[str] = frozenset(
    {"gemini-4-hydrogen", "gemini-4-argon", "gemini-3-pro", "gemini-2.5-pro"}
)


def resolve_followup_model_name(t_cfg: TenantConfig, settings: Settings) -> str:
    """Resolve o modelo econômico ideal para follow-ups (mantendo a família do cliente).

    Regras:
    - `settings.followup_llm_model` tem prioridade máxima quando definido no `.env`.
    - Modelos caros OpenAI (`gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`) -> `gpt-6-luna`.
    - Modelos caros Gemini (`gemini-4-hydrogen`, `gemini-4-argon`, `gemini-3-pro`, `gemini-2.5-pro`)
      -> `gemini-3.5-flash-lite`.
    - Modelos já econômicos (`gpt-6-luna`, `gemini-3.5-flash-lite`, `gemini-3.8-flash`) permanecem iguais.
    """
    override = (settings.followup_llm_model or "").strip()
    if override and override != "default":
        return override.removeprefix("models/")

    preferred = (t_cfg.llm_model or "").strip()
    default_model = (settings.gemini_model or "gemini-3.8-flash").strip()
    base_model = (default_model if (not preferred or preferred == "default") else preferred).removeprefix("models/")
    low = base_model.lower()

    if low in _EXPENSIVE_OPENAI_MODELS and settings.openai_enabled:
        return "gpt-6-luna"
    if low in _EXPENSIVE_GEMINI_MODELS and settings.gemini_enabled:
        return "gemini-3.5-flash-lite"
    return base_model


class FollowUpService:
    """Serviço de varredura e disparo da Régua Progressiva de Follow-up."""

    def __init__(
        self,
        *,
        store: TenantDataStore,
        conversation_store: LeadConversationStore,
        pause_registry: AIPauseRegistry,
        gateway_resolver: Callable[[Any], WhatsAppGateway],
        crm_resolver: Callable[[Any], Any] | None = None,
        buffer: Any | None = None,
        llm: BaseChatModel | None = None,
        settings: Settings | None = None,
        usage_tracker: UsageTracker | None = None,
        llm_timeout_seconds: float = 25.0,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._store = store
        self._conv_store = conversation_store
        self._pause = pause_registry
        self._gateway_resolver = gateway_resolver
        self._crm_resolver = crm_resolver
        self._buffer = buffer
        self._llm = llm
        self._settings = settings
        self._usage_tracker = usage_tracker
        self._llm_cache: dict[str, BaseChatModel] = {}
        self._llm_timeout_seconds = max(0.5, float(llm_timeout_seconds))
        self._clock = clock

    async def _sync_followup_crm_kanban(
        self,
        tenant: TenantData,
        lead: LeadProfile,
        *,
        stage_key: str,
        add_nurturing_tag: bool = False,
        enroll_nurturing: bool = False,
    ) -> None:
        """Sincroniza estágio de Follow-up / Nutrição no AstraChat Kanban (100% opt-in e não-bloqueante)."""
        if self._crm_resolver is None:
            return
        is_sandbox = bool(
            lead.is_sandbox or str(lead.attributes.get("is_sandbox") or "").lower() in ("true", "1", "sim")
        )
        try:
            crm = self._crm_resolver(tenant)
        except Exception:  # noqa: BLE001
            return
        if crm is None or not getattr(crm, "kanban_enabled", False):
            return
        if is_sandbox and not getattr(crm, "allow_crm_in_sandbox", False):
            return
        try:
            if add_nurturing_tag and hasattr(crm, "add_tags"):
                await crm.add_tags(lead, [StandardTag.NURTURING])
            if hasattr(crm, "sync_lead_kanban_stage"):
                # REGRA DE OURO: Nutrição JAMAIS marca lead_status="lost"
                await crm.sync_lead_kanban_stage(lead, stage_key)
            if enroll_nurturing and hasattr(crm, "enroll_in_sequence"):
                seq_id = getattr(crm, "nurturing_sequence_id", None)
                if seq_id:
                    await crm.enroll_in_sequence(lead, int(seq_id))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Falha não-crítica ao sincronizar Kanban (%s) no follow-up tenant=%s contato=%s (%s)",
                stage_key,
                lead.tenant_id,
                mask_phone(lead.phone),
                type(exc).__name__,
            )

    def _build_followup_model_instance(self, target_model: str, *, minimal_thinking: bool = True) -> BaseChatModel | None:
        if self._settings is None:
            return None
        from src.agent.nodes import (
            DeterministicSalesChatModel,
            create_gemini_chat_model,
            create_openai_chat_model,
            is_openai_model,
        )

        cache_key = f"{target_model}:{'min' if minimal_thinking else 'std'}"
        if cache_key in self._llm_cache:
            return self._llm_cache[cache_key]

        max_out = min(self._settings.llm_max_output_tokens, 512)
        t_level = "minimal" if minimal_thinking else None
        if is_openai_model(target_model):
            try:
                if self._settings.openai_api_key is not None:
                    oa_llm = create_openai_chat_model(
                        self._settings,
                        target_model,
                        reasoning_effort_override=t_level,
                        max_output_tokens_override=max_out,
                    )
                    self._llm_cache[cache_key] = oa_llm
                    return oa_llm
            except Exception as exc:  # noqa: BLE001
                logger.debug("Fallback do modelo OpenAI %s no follow-up (%s)", target_model, type(exc).__name__)
        else:
            try:
                try:
                    candidate = create_gemini_chat_model(
                        self._settings,
                        model_name=target_model,
                        thinking_level_override=t_level,
                        max_output_tokens_override=max_out,
                    )
                except TypeError:
                    candidate = create_gemini_chat_model(self._settings, model_name=target_model)
                if not isinstance(candidate, DeterministicSalesChatModel):
                    self._llm_cache[cache_key] = candidate
                    return candidate
            except Exception as exc:  # noqa: BLE001
                logger.debug("Fallback do modelo Gemini %s no follow-up (%s)", target_model, type(exc).__name__)
        return None

    def _resolve_followup_llm(self, t_cfg: TenantConfig) -> BaseChatModel | None:
        """Resolve o LLM econômico para follow-up (respeitando overrides e testes determinísticos)."""
        from src.agent.nodes import DeterministicSalesChatModel

        if self._settings is not None and not self._settings.is_test:
            target_model = resolve_followup_model_name(t_cfg, self._settings)
            if self._llm is not None and not isinstance(self._llm, DeterministicSalesChatModel):
                injected_name = str(
                    getattr(self._llm, "model_name", None) or getattr(self._llm, "model", None) or ""
                ).removeprefix("models/")
                if injected_name == target_model:
                    return self._llm
            built = self._build_followup_model_instance(target_model, minimal_thinking=True)
            if built is not None:
                return built
        if self._llm is not None and not isinstance(self._llm, DeterministicSalesChatModel):
            return self._llm
        return None

    def _resolve_secondary_fallback_llm(self, t_cfg: TenantConfig) -> BaseChatModel | None:
        """Se o modelo econômico falhar, cai no modelo principal do tenant (ou modelo padrão global) antes do fallback determinístico."""
        if self._settings is None or self._settings.is_test:
            return None
        economical = resolve_followup_model_name(t_cfg, self._settings)
        preferred = (t_cfg.llm_model or "").strip()
        default_model = (self._settings.gemini_model or "gemini-3.8-flash").strip().removeprefix("models/")
        primary = (default_model if (not preferred or preferred == "default") else preferred).removeprefix("models/")
        for candidate_name in (primary, default_model):
            if candidate_name and candidate_name != economical:
                built = self._build_followup_model_instance(candidate_name, minimal_thinking=False)
                if built is not None:
                    return built
        return None

    async def _invoke_contextual_model(
        self,
        llm: BaseChatModel,
        sys_prompt: str,
        user_prompt: str,
        session_prices: list[str],
        *,
        tenant_id: str | None = None,
    ) -> str | None:
        llm_calls = 0
        acc = {"input_tokens": 0, "cached_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0}

        def _add_usage(msg: Any) -> None:
            nonlocal llm_calls
            llm_calls += 1
            delta = extract_llm_usage(msg)
            for k in acc:
                acc[k] += delta[k]

        resp = await asyncio.wait_for(
            llm.ainvoke([SystemMessage(content=sys_prompt), HumanMessage(content=user_prompt)]),
            timeout=self._llm_timeout_seconds,
        )
        _add_usage(resp)
        candidate = sanitize_whatsapp_formatting(_extract_llm_text(getattr(resp, "content", resp)))
        prices_ok, unbacked = verify_no_unbacked_prices(
            candidate, [], session_authorized_prices=session_prices
        )
        if not candidate or not prices_ok:
            retry_prompt = (
                f"{user_prompt}\n\n"
                f"[CORREÇÃO]: Sua tentativa anterior citou valor(es) não autorizado(s) ({', '.join(unbacked)}). "
                "Reescreva de forma curta e humana SEM inventar nenhum preço ou parcela fora de `session_authorized_prices`."
            )
            retry_resp = await asyncio.wait_for(
                llm.ainvoke([SystemMessage(content=sys_prompt), HumanMessage(content=retry_prompt)]),
                timeout=self._llm_timeout_seconds,
            )
            _add_usage(retry_resp)
            candidate = sanitize_whatsapp_formatting(_extract_llm_text(getattr(retry_resp, "content", retry_resp)))
            prices_ok, _ = verify_no_unbacked_prices(
                candidate, [], session_authorized_prices=session_prices
            )

        if tenant_id and self._usage_tracker is not None and llm_calls > 0:
            model_name = str(getattr(llm, "model_name", None) or getattr(llm, "model", None) or "unknown")
            await self._usage_tracker.record(
                tenant_id,
                model=model_name,
                input_tokens=acc["input_tokens"],
                cached_tokens=acc["cached_tokens"],
                output_tokens=acc["output_tokens"],
                reasoning_tokens=acc["reasoning_tokens"],
                total_tokens=acc["total_tokens"],
                turns=0,
                llm_calls=llm_calls,
                followup_calls=1,
                at=self._clock(),
            )
        return candidate if (candidate and prices_ok) else None

    async def generate_contextual_followup_message(
        self,
        lead: LeadProfile,
        tenant: TenantData,
        history: list[Any],
        *,
        step: FollowUpStep,
    ) -> tuple[str, str]:
        """Gera follow-up cirúrgico via IA lendo o histórico real, com guarda anti-alucinação de preço e fallback."""
        t_cfg = tenant.tenant
        if step.custom_message and step.custom_message.strip():
            return (
                build_followup_message(lead, t_cfg.display_name, t_cfg.segment, step=step, history=history),
                "custom_template",
            )

        try:
            llm = self._resolve_followup_llm(t_cfg)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Falha ao resolver LLM no follow-up (%s); usando fallback determinístico", type(exc).__name__)
            llm = None
        if llm is None:
            return (
                build_followup_message(lead, t_cfg.display_name, t_cfg.segment, step=step, history=history),
                "deterministic_fallback",
            )

        first_name = _extract_first_name(lead.name)
        recent_msgs = list(history or [])[-14:]
        transcript_lines: list[str] = []
        for msg in recent_msgs:
            role_label = "Cliente" if isinstance(msg, HumanMessage) else "Você (Atendente)"
            raw = _extract_llm_text(getattr(msg, "content", ""))
            if raw:
                transcript_lines.append(f"[{role_label}]: {raw[:420]}")
        transcript = "\n".join(transcript_lines) or "(sem mensagens anteriores)"

        attrs_clean = {
            k: v
            for k, v in sorted((lead.attributes or {}).items())
            if k not in ("whatsapp_push_name", "followup_history") and not k.startswith("_") and v
        }
        raw_biz = tenant.business_info
        if isinstance(raw_biz, dict):
            biz_dict = raw_biz
        elif hasattr(raw_biz, "model_dump"):
            biz_dict = raw_biz.model_dump()
        else:
            biz_dict = {}
        business_facts = {
            k: v
            for k, v in biz_dict.items()
            if v is not None and v != "" and isinstance(v, (str, int, float, bool, list, dict))
        }
        session_prices = sorted(load_session_authorized_prices(lead))
        prior_openings = [
            " ".join(str(ev.get("message") or "").split())[:260]
            for ev in _load_followup_history(lead)
            if ev.get("event") == "sent" and ev.get("message")
        ]

        intensity = effective_sales_intensity(t_cfg)
        tone_hint = (
            "Tom acolhedor, sereno e empático (área clínica/saúde), zero pressão."
            if intensity == "empathetic_careful"
            else (
                "Tom leve, persuasivo e consultivo de vendedor sênior no WhatsApp: gere desejo com benefícios reais "
                "e conduza naturalmente para o próximo passo."
                if intensity == "consultative_assertive"
                else "Tom cordial, envolvente e consultivo, focado em avançar a conversa."
            )
        )
        strategy_guide = _STRATEGY_OBJECTIVES.get(step.strategy, _STRATEGY_OBJECTIVES["warm_check"])
        sys_prompt = (
            f"Você é o consultor humano da empresa {t_cfg.display_name} (segmento: {t_cfg.segment.value}) "
            "escrevendo UMA mensagem persuasiva e natural de retomada (follow-up) no WhatsApp PT-BR.\n"
            "REGRAS OBRIGATÓRIAS:\n"
            f"0. {tone_hint}\n"
            "1. Leia TODO o histórico real e continue EXATAMENTE de onde a conversa parou: cite o último produto/modelo "
            "ou assunto tratado, nunca repita perguntas sobre medida, preferência (firme vs molas ensacadas) ou bairro "
            "que já foram respondidos ou já constam no histórico.\n"
            "2. PERSUASÃO NATURAL: destaque 1 benefício concreto e verdadeiro ligado ao interesse do cliente "
            "(ex.: conforto específico do modelo, garantia, pronta-entrega, teste presencial ou condição já citada) "
            "e termine com UMA pergunta objetiva que facilite responder (ex.: bairro da entrega, horário para testar ou dúvida pontual).\n"
            "3. ZERO REPETIÇÃO ENTRE TOQUES: escreva de 1 a 3 linhas curtas em português fluido de WhatsApp e varie TANTO "
            "a abertura quanto o argumento e a pergunta em relação a `Follow-ups anteriores já enviados` (se um toque anterior "
            "já falou de garantia/parcelamento ou já perguntou o bairro, no próximo traga um ângulo novo — ex.: convite para "
            "testar pessoalmente no showroom ou disponibilidade a pronta-entrega — e NUNCA comece com 'Oi, Nome! Tudo bem?').\n"
            "4. PROIBIDO: duplo asterisco (**), travessão (—), clichês de IA ('Claro!', 'Fico à disposição!', "
            "'Em resumo', 'Aconchego', 'Passando para saber se conseguiu ver as opções'), jargão de sistema ('cadastrado', 'no sistema').\n"
            "5. VERDADE DE PREÇOS: Só cite valores em R$ que estejam literalmente em `session_authorized_prices` "
            "(se estiver vazio, NÃO cite nenhum número de R$ ou parcela)."
        )
        user_prompt = (
            f"Etapa atual: {step.label} ({strategy_guide})\n"
            f"Nome do cliente: {first_name or 'não informado (não invente nome)'}\n"
            f"Dados reais da empresa: {json.dumps(business_facts, ensure_ascii=False)}\n"
            f"Atributos coletados: {json.dumps(attrs_clean, ensure_ascii=False)}\n"
            f"Preços autorizados na sessão: {json.dumps(session_prices, ensure_ascii=False)}\n"
            f"Follow-ups anteriores já enviados (PROIBIDO repetir abertura, mesmo argumento ou mesma pergunta): "
            f"{json.dumps(prior_openings, ensure_ascii=False)}\n\n"
            f"Últimas mensagens da conversa:\n{transcript}\n\n"
            "Escreva somente o texto final da mensagem de follow-up:"
        )

        last_exc: Exception | None = None
        for idx, model_candidate in enumerate((llm, self._resolve_secondary_fallback_llm(t_cfg))):
            if model_candidate is None or (idx > 0 and model_candidate is llm):
                continue
            try:
                candidate = await self._invoke_contextual_model(
                    model_candidate,
                    sys_prompt,
                    user_prompt,
                    session_prices,
                    tenant_id=lead.tenant_id,
                )
                if candidate:
                    return candidate, "llm_contextual"
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                logger.warning(
                    "Tentativa LLM no follow-up contextual falhou tenant=%s contato=%s (%s: %s)",
                    lead.tenant_id,
                    mask_phone(lead.phone),
                    type(exc).__name__,
                    str(exc)[:180],
                )

        if last_exc is not None:
            logger.warning(
                "Fallback determinístico no follow-up contextual tenant=%s contato=%s (%s)",
                lead.tenant_id,
                mask_phone(lead.phone),
                type(last_exc).__name__,
            )

        return (
            build_followup_message(lead, t_cfg.display_name, t_cfg.segment, step=step, history=history),
            "deterministic_fallback",
        )

    @staticmethod
    def _parse_iso_dt(raw: Any) -> datetime | None:
        if not raw or not isinstance(raw, str):
            return None
        try:
            dt = datetime.fromisoformat(raw.strip())
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=utcnow().tzinfo)
        except ValueError:
            return None

    async def _active_conversation_conflict(self, lead: LeadProfile) -> str | None:
        """Retorna motivo de skip se houver mensagem em debounce, turno em processamento ou inbound mais recente."""
        if self._buffer is not None:
            session_id = lead.attributes.get("_wa_session")
            try:
                if await self._buffer.has_active_turn_or_pending(
                    lead.tenant_id, lead.phone, session_id=session_id
                ):
                    return "active_buffer_or_turn_lock"
            except Exception:  # noqa: BLE001
                pass

        last_inbound: datetime | None = None
        if hasattr(self._conv_store, "get_last_inbound_at"):
            try:
                last_inbound = await self._conv_store.get_last_inbound_at(lead.tenant_id, lead.phone)
            except Exception:  # noqa: BLE001
                last_inbound = None
        if last_inbound is None:
            last_inbound = self._parse_iso_dt(lead.attributes.get("_last_inbound_at"))

        last_outbound = self._parse_iso_dt(lead.attributes.get("_last_outbound_at")) or lead.last_interaction_at
        if last_inbound is not None and last_outbound is not None and last_inbound > last_outbound:
            return "recent_inbound_pending_reply"
        return None

    async def run_sweep(
        self,
        *,
        tenant_id: str | None = None,
        dry_run: bool = False,
        force: bool = False,
    ) -> dict[str, Any]:
        """Avalia conversas ativas e envia (ou simula em `dry_run=True`) a próxima etapa da régua."""
        now = self._clock()
        conversations = await self._conv_store.list_conversations(tenant_id=tenant_id)
        evaluated = 0
        eligible: list[dict[str, Any]] = []
        sent: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []

        for item in conversations:
            evaluated += 1
            lead: LeadProfile = item["lead"]
            last_role = item.get("last_role")
            try:
                tenant = self._store.get(lead.tenant_id)
            except Exception:  # noqa: BLE001
                skipped.append({"tenant_id": lead.tenant_id, "phone": mask_phone(lead.phone), "reason": "tenant_inactive"})
                continue

            t_cfg = tenant.tenant
            plan_spec = PLAN_SPECS.get(t_cfg.plan_tier) or PLAN_SPECS["pro"]
            if not plan_spec.get("followup_allowed", True) and not force:
                skipped.append({"tenant_id": lead.tenant_id, "phone": mask_phone(lead.phone), "reason": "plan_not_allowed"})
                continue

            if not t_cfg.followup_enabled and not force:
                skipped.append({"tenant_id": lead.tenant_id, "phone": mask_phone(lead.phone), "reason": "followup_disabled"})
                continue

            if lead.status in (
                LeadStatus.CLOSED_NOT_FIT,
                LeadStatus.CLOSED_LOST,
                LeadStatus.CLOSED_WON,
                LeadStatus.HUMAN_HANDOFF,
                LeadStatus.VISIT_SCHEDULED,
                LeadStatus.NURTURING,
                LeadStatus.WON,
                LeadStatus.LOST,
            ) or lead.status not in (LeadStatus.IN_PROGRESS, LeadStatus.QUALIFIED):
                skipped.append({"tenant_id": lead.tenant_id, "phone": mask_phone(lead.phone), "reason": f"status_{lead.status.value}"})
                continue

            _STOP_FOLLOWUP_TAGS = frozenset(
                {
                    StandardTag.NO_FOLLOWUP.value,
                    StandardTag.VISIT_SCHEDULED.value,
                    StandardTag.HUMAN_HANDOFF.value,
                    StandardTag.NURTURING.value,
                    StandardTag.LOST.value,
                    "followup_desativado",
                    "agendado",
                }
            )
            if lead.attributes.get("followup_cancelled") == "true" or any(t in _STOP_FOLLOWUP_TAGS for t in lead.tags):
                skipped.append(
                    {
                        "tenant_id": lead.tenant_id,
                        "phone": mask_phone(lead.phone),
                        "reason": "followup_cancelled",
                    }
                )
                continue

            if last_role not in ("ia", "ai"):
                skipped.append({"tenant_id": lead.tenant_id, "phone": mask_phone(lead.phone), "reason": "waiting_ai_not_lead"})
                continue

            if lead.ai_paused or await self._pause.is_paused(lead.tenant_id, lead.phone):
                skipped.append({"tenant_id": lead.tenant_id, "phone": mask_phone(lead.phone), "reason": "ai_paused"})
                continue

            if self._crm_resolver is not None:
                is_sb = bool(
                    lead.is_sandbox
                    or str(lead.attributes.get("is_sandbox") or "").lower() in ("true", "1", "sim")
                )
                try:
                    fu_crm = self._crm_resolver(tenant)
                except Exception:  # noqa: BLE001
                    fu_crm = None
                if (
                    fu_crm is not None
                    and getattr(fu_crm, "assignee_means_human", False)
                    and (not is_sb or getattr(fu_crm, "allow_crm_in_sandbox", False))
                ):
                    try:
                        if await fu_crm.is_human_active(lead):
                            skipped.append(
                                {
                                    "tenant_id": lead.tenant_id,
                                    "phone": mask_phone(lead.phone),
                                    "reason": "crm_human_active",
                                }
                            )
                            continue
                    except Exception:  # noqa: BLE001
                        pass

            if lead.attributes.get("followup_paused") == "true":
                skipped.append(
                    {
                        "tenant_id": lead.tenant_id,
                        "phone": mask_phone(lead.phone),
                        "reason": "followup_paused_manual",
                    }
                )
                continue

            conflict_reason = await self._active_conversation_conflict(lead)
            if conflict_reason:
                skipped.append(
                    {
                        "tenant_id": lead.tenant_id,
                        "phone": mask_phone(lead.phone),
                        "reason": conflict_reason,
                    }
                )
                continue

            steps = resolve_effective_steps(t_cfg)
            followup_count = int(lead.attributes.get("followup_count") or 0)
            if followup_count >= len(steps):
                if not dry_run:
                    _, nut_history = await self._conv_store.load(lead.tenant_id, lead.phone)
                    lead.status = LeadStatus.NURTURING
                    lead.add_tag(StandardTag.NURTURING)
                    lead.attributes["nurturing_entered_at"] = now.isoformat()
                    _append_followup_history(
                        lead,
                        {
                            "event": "moved_to_nurturing",
                            "step": len(steps),
                            "reason": f"Ciclo de {len(steps)} follow-ups concluído sem resposta; movido para Nutrição",
                            "at": now.isoformat(),
                        },
                    )
                    await self._sync_followup_crm_kanban(
                        tenant,
                        lead,
                        stage_key="nurturing",
                        add_nurturing_tag=True,
                        enroll_nurturing=True,
                    )
                    await self._conv_store.save(lead, nut_history)
                skipped.append({"tenant_id": lead.tenant_id, "phone": mask_phone(lead.phone), "reason": "moved_to_nurturing"})
                continue

            current_step = steps[followup_count]
            required_minutes = current_step.delay_minutes
            elapsed_minutes = (now - lead.last_interaction_at).total_seconds() / 60.0
            if elapsed_minutes < required_minutes and not force:
                skipped.append(
                    {
                        "tenant_id": lead.tenant_id,
                        "phone": mask_phone(lead.phone),
                        "reason": "delay_not_reached",
                        "step": followup_count + 1,
                        "strategy": current_step.strategy,
                        "elapsed_minutes": round(elapsed_minutes, 1),
                        "required_minutes": required_minutes,
                    }
                )
                continue

            _, conv_history = await self._conv_store.load(lead.tenant_id, lead.phone)
            text, generation_mode = await self.generate_contextual_followup_message(
                lead, tenant, conv_history, step=current_step
            )
            candidate_info = {
                "tenant_id": lead.tenant_id,
                "phone": lead.phone,
                "phone_masked": mask_phone(lead.phone),
                "name": lead.name,
                "attempt": followup_count + 1,
                "total_steps": len(steps),
                "step_label": current_step.label,
                "strategy": current_step.strategy,
                "generation_mode": generation_mode,
                "required_minutes": required_minutes,
                "elapsed_minutes": round(elapsed_minutes, 1),
                "message": text,
            }
            eligible.append(candidate_info)

            if dry_run:
                continue

            # Dupla checagem antes do disparo para evitar condição de corrida com nova mensagem do cliente
            late_conflict = await self._active_conversation_conflict(lead)
            if late_conflict:
                skipped.append(
                    {
                        "tenant_id": lead.tenant_id,
                        "phone": mask_phone(lead.phone),
                        "reason": late_conflict,
                    }
                )
                continue

            try:
                provider = t_cfg.whatsapp_provider
                raw_provider = lead.attributes.get("_wa_provider")
                if raw_provider:
                    with contextlib.suppress(ValueError):
                        provider = Provider(raw_provider)
                gateway = self._gateway_resolver(provider)
                session_id = (
                    lead.attributes.get("_wa_session") or t_cfg.whatsapp_session_id or gateway.default_session
                )
                outgoing = OutgoingMessage(
                    tenant_id=lead.tenant_id,
                    provider=provider,
                    session_id=session_id,
                    contact_phone=lead.phone,
                    chat_id=lead.attributes.get("_wa_chat_id") or None,
                    text=text,
                    simulate_typing=True,
                    typing_seconds=1.8,
                )
                await self._pause.register_bot_outbound(lead.tenant_id, lead.phone, text=text)
                res = await gateway.deliver(outgoing)
                if res.message_id:
                    await self._pause.register_bot_outbound(lead.tenant_id, lead.phone, message_id=res.message_id)

                _, history = await self._conv_store.load(lead.tenant_id, lead.phone)
                lead.attributes["followup_count"] = str(followup_count + 1)
                lead.attributes["last_followup_at"] = now.isoformat()
                lead.attributes["last_followup_strategy"] = current_step.strategy
                lead.attributes.pop("followup_last_error", None)
                _append_followup_history(
                    lead,
                    {
                        "event": "sent",
                        "step": followup_count + 1,
                        "label": current_step.label,
                        "strategy": current_step.strategy,
                        "generation_mode": generation_mode,
                        "delay_minutes": required_minutes,
                        "message": text,
                        "message_id": res.message_id,
                        "at": now.isoformat(),
                    },
                )
                if followup_count == 0:
                    await self._sync_followup_crm_kanban(tenant, lead, stage_key="followup")
                if followup_count + 1 >= len(steps):
                    lead.status = LeadStatus.NURTURING
                    lead.add_tag(StandardTag.NURTURING)
                    lead.attributes["nurturing_entered_at"] = now.isoformat()
                    _append_followup_history(
                        lead,
                        {
                            "event": "moved_to_nurturing",
                            "step": followup_count + 1,
                            "reason": f"Ciclo de {len(steps)} follow-ups concluído sem resposta; movido para Nutrição",
                            "at": now.isoformat(),
                        },
                    )
                    await self._sync_followup_crm_kanban(
                        tenant,
                        lead,
                        stage_key="nurturing",
                        add_nurturing_tag=True,
                        enroll_nurturing=True,
                    )
                lead.last_interaction_at = now
                lead.attributes["_last_outbound_at"] = now.isoformat()
                history.append(AIMessage(content=text))
                await self._conv_store.save(lead, history)
                sent.append({**candidate_info, "message_id": res.message_id})
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Falha ao enviar follow-up tenant=%s contato=%s: %s",
                    lead.tenant_id,
                    mask_phone(lead.phone),
                    exc,
                )
                with contextlib.suppress(Exception):
                    _, err_history = await self._conv_store.load(lead.tenant_id, lead.phone)
                    lead.attributes["followup_last_error"] = f"{type(exc).__name__}: {exc}"[:200]
                    _append_followup_history(
                        lead,
                        {
                            "event": "failed",
                            "step": followup_count + 1,
                            "label": current_step.label,
                            "strategy": current_step.strategy,
                            "error": lead.attributes["followup_last_error"],
                            "at": now.isoformat(),
                        },
                    )
                    await self._conv_store.save(lead, err_history)
                skipped.append({"tenant_id": lead.tenant_id, "phone": mask_phone(lead.phone), "reason": "send_error"})

        return {
            "evaluated": evaluated,
            "eligible_count": len(eligible),
            "sent_count": len(sent),
            "dry_run": dry_run,
            "eligible": eligible,
            "sent": sent,
            "skipped": skipped,
        }

    async def pause_lead_followup(
        self,
        tenant_id: str,
        phone: str,
        *,
        reason: str = "Pausado manualmente pelo painel",
    ) -> dict[str, Any]:
        """Pausa o follow-up individual de um lead sem apagar seu histórico."""
        now = self._clock()
        lead, history = await self._conv_store.load(tenant_id, phone)
        clean_reason = (reason or "Pausado manualmente pelo painel").strip()[:200]
        lead.attributes["followup_paused"] = "true"
        lead.attributes["followup_paused_reason"] = clean_reason
        lead.attributes["followup_paused_at"] = now.isoformat()
        _append_followup_history(
            lead,
            {
                "event": "paused",
                "step": int(lead.attributes.get("followup_count") or 0) + 1,
                "reason": clean_reason,
                "at": now.isoformat(),
            },
        )
        await self._conv_store.save(lead, history)
        return {
            "tenant_id": tenant_id,
            "phone": lead.phone,
            "followup_paused": True,
            "reason": clean_reason,
            "paused_at": now.isoformat(),
        }

    async def resume_lead_followup(self, tenant_id: str, phone: str) -> dict[str, Any]:
        """Retoma o follow-up individual de um lead pausado."""
        now = self._clock()
        lead, history = await self._conv_store.load(tenant_id, phone)
        lead.attributes.pop("followup_paused", None)
        lead.attributes.pop("followup_paused_reason", None)
        lead.attributes.pop("followup_paused_at", None)
        lead.attributes.pop("followup_last_error", None)
        _append_followup_history(
            lead,
            {
                "event": "resumed",
                "step": int(lead.attributes.get("followup_count") or 0) + 1,
                "reason": "Retomado manualmente pelo painel",
                "at": now.isoformat(),
            },
        )
        await self._conv_store.save(lead, history)
        return {
            "tenant_id": tenant_id,
            "phone": lead.phone,
            "followup_paused": False,
            "resumed_at": now.isoformat(),
        }

    async def get_tenant_board(self, tenant_id: str) -> dict[str, Any]:
        """Retorna a visão operacional completa de Follow-ups do cliente (KPIs + Kanban por etapa + Tabela)."""
        now = self._clock()
        tenant = self._store.get(tenant_id)
        t_cfg = tenant.tenant
        steps = resolve_effective_steps(t_cfg)
        plan_spec = PLAN_SPECS.get(t_cfg.plan_tier) or PLAN_SPECS["pro"]
        plan_allowed = bool(plan_spec.get("followup_allowed", True))

        conversations = await self._conv_store.list_conversations(tenant_id=tenant_id)
        step_columns: dict[int, dict[str, Any]] = {}
        for idx, st in enumerate(steps, start=1):
            step_columns[idx] = {
                "step": idx,
                "label": st.label,
                "strategy": st.strategy,
                "delay_minutes": st.delay_minutes,
                "custom_message": st.custom_message or "",
                "total_leads": 0,
                "sent_count": 0,
                "waiting_count": 0,
                "replied_count": 0,
                "paused_count": 0,
                "interrupted_count": 0,
                "failed_count": 0,
                "next_execution_at": None,
                "cards": [],
            }

        lead_rows: list[dict[str, Any]] = []
        waiting_count = 0
        replied_count = 0
        paused_count = 0
        nurturing_count = 0
        lost_count = 0
        completed_count = 0
        failed_count = 0
        total_sent_events = 0

        for item in conversations:
            lead: LeadProfile = item["lead"]
            last_role = item.get("last_role")
            followup_count = int(lead.attributes.get("followup_count") or 0)
            fu_history = _load_followup_history(lead)
            ai_paused_redis = await self._pause.is_paused(lead.tenant_id, lead.phone)
            manual_fu_paused = lead.attributes.get("followup_paused") == "true"
            last_error = lead.attributes.get("followup_last_error")

            # Contabiliza envios realizados por etapa a partir do histórico (ou do followup_count)
            sent_steps_recorded = {
                int(ev.get("step") or 0)
                for ev in fu_history
                if ev.get("event") == "sent" and int(ev.get("step") or 0) in step_columns
            }
            for s_idx in range(1, min(followup_count, len(steps)) + 1):
                sent_steps_recorded.add(s_idx)
            for s_idx in sent_steps_recorded:
                if s_idx in step_columns:
                    step_columns[s_idx]["sent_count"] += 1
                    total_sent_events += 1

            # Determina o estado operacional do lead na régua
            next_execution_at: str | None = None
            due_in_minutes: float | None = None
            next_step_num: int | None = None
            next_step_label: str | None = None

            if last_error:
                fu_state = "failed"
                status_label = "Com falha no envio"
                status_reason = f"Erro no disparo: {last_error}"
                board_step = min(len(steps), followup_count + 1) if steps else 1
                failed_count += 1
            elif manual_fu_paused:
                fu_state = "paused"
                status_label = "Pausado manualmente"
                status_reason = lead.attributes.get("followup_paused_reason") or "Follow-up pausado manualmente pelo painel"
                board_step = min(len(steps), max(1, followup_count + 1)) if steps else 1
                paused_count += 1
            elif lead.human_active or ai_paused_redis or lead.status == LeadStatus.HUMAN_HANDOFF:
                fu_state = "paused"
                status_label = "Pausado (Atendimento humano)"
                status_reason = (
                    f"Handoff humano ativo ({lead.attributes.get('last_handoff_reason') or 'atendente no controle'})"
                )
                board_step = min(len(steps), max(1, followup_count if followup_count > 0 else 1)) if steps else 1
                paused_count += 1
            elif (
                lead.status in (LeadStatus.CLOSED_NOT_FIT, LeadStatus.CLOSED_LOST, LeadStatus.LOST)
                or StandardTag.LOST.value in lead.tags
            ):
                fu_state = "lost"
                status_label = "Perdido (Desqualificado)"
                status_reason = f"Descarte confirmado ({lead.status.value}) — follow-up cancelado"
                board_step = min(len(steps), max(1, followup_count if followup_count > 0 else 1)) if steps else 1
                lost_count += 1
            elif (
                lead.status is LeadStatus.NURTURING
                or StandardTag.NURTURING.value in lead.tags
                or (
                    followup_count >= len(steps)
                    and len(steps) > 0
                    and lead.status not in (LeadStatus.VISIT_SCHEDULED, LeadStatus.CLOSED_WON, LeadStatus.WON)
                )
            ):
                fu_state = "nurturing"
                status_label = "Em Nutrição"
                status_reason = f"Concluiu os {len(steps)} toques sem resposta — movido para Nutrição"
                board_step = len(steps) if steps else 1
                nurturing_count += 1
            elif (
                lead.status
                in (
                    LeadStatus.VISIT_SCHEDULED,
                    LeadStatus.CLOSED_WON,
                    LeadStatus.WON,
                )
                or lead.attributes.get("followup_cancelled") == "true"
                or StandardTag.NO_FOLLOWUP.value in lead.tags
                or "followup_desativado" in lead.tags
            ):
                fu_state = "completed"
                cancel_reason = lead.attributes.get("followup_cancelled_reason") or lead.status.value
                status_label = (
                    "Concluído (Agendado)"
                    if lead.status is LeadStatus.VISIT_SCHEDULED or cancel_reason == "visit_scheduled"
                    else "Concluído (Follow-up desativado)"
                )
                status_reason = f"Fluxo conclusivo ({cancel_reason}) — follow-up desativado"
                board_step = min(len(steps), max(1, followup_count if followup_count > 0 else 1)) if steps else 1
                completed_count += 1
            elif last_role == "lead":
                fu_state = "replied"
                status_label = "Respondeu"
                recovered_step = int(lead.attributes.get("last_followup_recovered_step") or 0)
                board_step = min(len(steps), max(1, recovered_step or followup_count or 1)) if steps else 1
                status_reason = (
                    f"Lead respondeu após o {recovered_step}º toque"
                    if recovered_step > 0
                    else "Última mensagem foi enviada pelo próprio lead"
                )
                replied_count += 1
            elif not t_cfg.followup_enabled or not plan_allowed:
                fu_state = "paused"
                status_label = "Régua desativada no cliente"
                status_reason = "Follow-up global do cliente está desativado ou indisponível no plano"
                board_step = min(len(steps), max(1, followup_count + 1)) if steps else 1
                paused_count += 1
            else:
                fu_state = "waiting"
                next_step_idx = min(followup_count, len(steps) - 1)
                target_step = steps[next_step_idx]
                next_step_num = next_step_idx + 1
                next_step_label = target_step.label
                board_step = next_step_num
                next_dt = lead.last_interaction_at + timedelta(minutes=target_step.delay_minutes)
                next_execution_at = next_dt.isoformat()
                due_in_minutes = round((next_dt - now).total_seconds() / 60.0, 1)
                status_label = f"Aguardando {next_step_num}º toque"
                if due_in_minutes <= 0:
                    status_reason = f"Pronto para disparo do {next_step_num}º toque ({target_step.label})"
                else:
                    status_reason = f"Aguardando {target_step.delay_minutes} min de inatividade para o {next_step_num}º toque"
                waiting_count += 1

            row = {
                "tenant_id": lead.tenant_id,
                "phone": lead.phone,
                "phone_masked": mask_phone(lead.phone),
                "name": lead.name or "Sem nome confirmado",
                "lead_status": lead.status.value,
                "followup_state": fu_state,
                "state": fu_state,
                "status_label": status_label,
                "status_reason": status_reason,
                "reason": status_reason,
                "board_step": board_step,
                "followup_count": followup_count,
                "total_steps": len(steps),
                "last_followup_at": lead.attributes.get("last_followup_at"),
                "last_followup_strategy": lead.attributes.get("last_followup_strategy"),
                "last_followup_replied_at": lead.attributes.get("last_followup_replied_at"),
                "last_interaction_at": lead.last_interaction_at.isoformat(),
                "created_at": lead.first_seen_at.isoformat(),
                "next_step": next_step_num,
                "next_step_label": next_step_label,
                "next_execution_at": next_execution_at,
                "due_in_minutes": due_in_minutes,
                "followup_paused": manual_fu_paused,
                "ai_paused": bool(lead.human_active or ai_paused_redis),
                "last_role": last_role,
                "last_preview": item.get("last_preview") or "",
                "message_count": item.get("message_count") or 0,
                "history_count": len(fu_history),
            }
            lead_rows.append(row)

            if board_step in step_columns:
                col = step_columns[board_step]
                col["total_leads"] += 1
                if fu_state == "waiting":
                    col["waiting_count"] += 1
                    if next_execution_at and (
                        col["next_execution_at"] is None or next_execution_at < col["next_execution_at"]
                    ):
                        col["next_execution_at"] = next_execution_at
                elif fu_state == "replied":
                    col["replied_count"] += 1
                elif fu_state == "paused":
                    col["paused_count"] += 1
                elif fu_state in ("completed", "nurturing", "lost"):
                    col["interrupted_count"] += 1
                elif fu_state == "failed":
                    col["failed_count"] += 1
                col["cards"].append(row)

        ordered_steps = [step_columns[idx] for idx in sorted(step_columns)]
        return {
            "tenant_id": tenant_id,
            "display_name": t_cfg.display_name,
            "followup_enabled": t_cfg.followup_enabled,
            "plan_tier": t_cfg.plan_tier,
            "plan_allowed": plan_allowed,
            "summary": {
                "total_leads": len(lead_rows),
                "total_tracked": len(lead_rows),
                "waiting_count": waiting_count,
                "awaiting_next": waiting_count,
                "replied_count": replied_count,
                "paused_count": paused_count,
                "nurturing_count": nurturing_count,
                "lost_count": lost_count,
                "completed_count": completed_count,
                "failed_count": failed_count,
                "total_sent_events": total_sent_events,
            },
            "steps": ordered_steps,
            "kanban_columns": ordered_steps,
            "leads": lead_rows,
        }

    async def get_lead_followup_detail(self, tenant_id: str, phone: str) -> dict[str, Any]:
        """Retorna o histórico detalhado de follow-up e conversa de um lead específico (R5.3)."""
        now = self._clock()
        tenant = self._store.get(tenant_id)
        t_cfg = tenant.tenant
        steps = resolve_effective_steps(t_cfg)
        lead, messages = await self._conv_store.load(tenant_id, phone)
        ai_paused_redis = await self._pause.is_paused(lead.tenant_id, lead.phone)
        manual_fu_paused = lead.attributes.get("followup_paused") == "true"
        followup_count = int(lead.attributes.get("followup_count") or 0)
        fu_history = _load_followup_history(lead)

        # Se houve toques enviados antes da auditoria de histórico detalhado, reconstrói linha de base
        if followup_count > 0 and not any(ev.get("event") == "sent" for ev in fu_history):
            for idx in range(1, min(followup_count, len(steps)) + 1):
                st = steps[idx - 1]
                fu_history.append(
                    {
                        "event": "sent",
                        "step": idx,
                        "label": st.label,
                        "strategy": st.strategy,
                        "delay_minutes": st.delay_minutes,
                        "message": build_followup_message(
                            lead, t_cfg.display_name, t_cfg.segment, step=st, history=messages
                        ),
                        "at": lead.attributes.get("last_followup_at") or lead.last_interaction_at.isoformat(),
                    }
                )

        next_step_info: dict[str, Any] | None = None
        if (
            not manual_fu_paused
            and lead.attributes.get("followup_cancelled") != "true"
            and not lead.human_active
            and not ai_paused_redis
            and lead.status in (LeadStatus.IN_PROGRESS, LeadStatus.QUALIFIED)
            and followup_count < len(steps)
        ):
            st = steps[followup_count]
            next_dt = lead.last_interaction_at + timedelta(minutes=st.delay_minutes)
            next_step_info = {
                "step": followup_count + 1,
                "label": st.label,
                "strategy": st.strategy,
                "delay_minutes": st.delay_minutes,
                "scheduled_at": next_dt.isoformat(),
                "due_in_minutes": round((next_dt - now).total_seconds() / 60.0, 1),
                "preview_message": build_followup_message(
                    lead, t_cfg.display_name, t_cfg.segment, step=st, history=messages
                ),
            }

        serialized_messages: list[dict[str, Any]] = []
        for m in messages[-30:]:
            role = "lead" if isinstance(m, HumanMessage) else ("ia" if isinstance(m, AIMessage) else "tool")
            if role in ("lead", "ia"):
                serialized_messages.append({"role": role, "content": str(m.content)})

        return {
            "tenant_id": tenant_id,
            "phone": lead.phone,
            "phone_masked": mask_phone(lead.phone),
            "name": lead.name or "Sem nome confirmado",
            "status": lead.status.value,
            "entered_at": lead.first_seen_at.isoformat(),
            "last_interaction_at": lead.last_interaction_at.isoformat(),
            "followup_count": followup_count,
            "total_steps": len(steps),
            "followup_paused": manual_fu_paused,
            "followup_paused_reason": lead.attributes.get("followup_paused_reason"),
            "ai_paused": bool(lead.human_active or ai_paused_redis),
            "last_followup_at": lead.attributes.get("last_followup_at"),
            "last_followup_replied_at": lead.attributes.get("last_followup_replied_at"),
            "last_followup_recovered_step": lead.attributes.get("last_followup_recovered_step"),
            "next_step": next_step_info,
            "events": fu_history,
            "followup_history": fu_history,
            "messages": serialized_messages,
            "attributes": lead.attributes,
        }


class FollowUpScheduler:
    """Executa a varredura da régua automaticamente em segundo plano (antes só rodava pelo painel).

    - Intervalo configurável (`FOLLOWUP_SWEEP_INTERVAL_SECONDS`, padrão 60s): um toque de "1 min" sai entre
      1 e 2 minutos após o silêncio do lead.
    - Trava distribuída no Redis (`SET NX EX`): com 2+ réplicas/workers, só uma varre por ciclo (sem duplicar envio).
    - Falhas nunca derrubam o loop; o status fica disponível para o painel (`status()`).
    """

    LOCK_KEY = "lobo:followup:sweep_lock"

    def __init__(
        self,
        service: FollowUpService,
        *,
        redis: Any | None = None,
        interval_seconds: float = 60.0,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._service = service
        self._redis = redis
        self.interval_seconds = max(10.0, float(interval_seconds))
        self._clock = clock
        self._task: asyncio.Task[None] | None = None
        self.last_run_at: datetime | None = None
        self.last_result: dict[str, Any] | None = None
        self.last_error: str | None = None
        self.total_sent = 0

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        if not self.running:
            self._task = asyncio.create_task(self._loop(), name="followup-scheduler")
            logger.info("Régua de follow-up automática ativa (varredura a cada %.0fs)", self.interval_seconds)

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
            self._task = None

    async def _acquire_lock(self) -> bool:
        if self._redis is None:
            return True
        try:
            ttl = max(5, int(self.interval_seconds) - 2)
            return bool(await self._redis.set(self.LOCK_KEY, "1", nx=True, ex=ttl))
        except Exception:  # noqa: BLE001 - sem Redis, segue (instância única)
            return True

    async def run_once(self) -> dict[str, Any] | None:
        if not await self._acquire_lock():
            return None
        try:
            result = await self._service.run_sweep()
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"{type(exc).__name__}: {exc}"[:300]
            logger.exception("Falha na varredura automática de follow-up")
            return None
        self.last_run_at = self._clock()
        self.last_result = {k: result.get(k) for k in ("evaluated", "eligible_count", "sent_count")}
        self.last_error = None
        self.total_sent += int(result.get("sent_count") or 0)
        if result.get("sent_count"):
            logger.info("Follow-up automático: %s mensagem(ns) enviada(s)", result["sent_count"])
        return result

    async def _loop(self) -> None:
        await asyncio.sleep(5)  # deixa o app terminar de subir
        while True:
            await self.run_once()
            await asyncio.sleep(self.interval_seconds)

    def status(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "interval_seconds": self.interval_seconds,
            "last_run_at": self.last_run_at.isoformat() if self.last_run_at else None,
            "last_result": self.last_result,
            "last_error": self.last_error,
            "total_sent": self.total_sent,
        }


def reset_followup_cadence(lead: LeadProfile) -> bool:
    """Lead respondeu: a régua recomeça do 1º toque na próxima vez que ele silenciar."""
    changed = False
    prev_count_raw = lead.attributes.get("followup_count")
    try:
        prev_count = int(prev_count_raw or 0)
    except ValueError:
        prev_count = 0
    if prev_count > 0:
        now_iso = utcnow().isoformat()
        lead.attributes["last_followup_replied_at"] = now_iso
        lead.attributes["last_followup_recovered_step"] = str(prev_count)
        _append_followup_history(
            lead,
            {
                "event": "replied",
                "step": prev_count,
                "reason": f"Lead respondeu após o {prev_count}º toque",
                "at": now_iso,
            },
        )
    for key in ("followup_count", "last_followup_at", "last_followup_strategy", "followup_last_error"):
        if lead.attributes.pop(key, None) is not None:
            changed = True
    return changed


__all__ = [
    "FollowUpScheduler",
    "FollowUpService",
    "build_followup_message",
    "reset_followup_cadence",
    "resolve_effective_steps",
]
