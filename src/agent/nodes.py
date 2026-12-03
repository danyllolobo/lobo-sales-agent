"""Nós do Grafo LangGraph, Binding Seguro de Ferramentas e Modelo Determinístico de Fallback.

Arquitetura dos nós (`ARCHITECTURE.md` §4 e `MASTER_KICKOFF_PROMPT.md` ETAPA 4):
1. `node_triage`: Validação de Handoff (silencia se humano ativo no estado/Redis/CRM),
   enriquecimento do `LeadProfile` e triagem rápida via `JEVGuard`.
2. `node_discovery`: Qualificação consultiva e mapeamento da dor por segmento.
3. `node_offer_catalog`: Raciocínio comercial com chamada às ferramentas determinísticas
   de catálogo, preço em tempo real, entrega e informações do negócio.
4. `node_booking_conversion`: Verificação de disponibilidade (2 opções concretas) e
   criação atômica de agendamento.
5. `node_handoff`: Transferência humana com nota privada no CRM, tag `atendimento_humano`,
   pausa imediata da IA no Redis e mensagem cordial (ou protocolo CVV 188 em emergências).
6. `node_dispatch`: Construção do `OutgoingMessage` pronto para envio pelo gateway.

Segurança Multi-tenant:
- As ferramentas expostas ao LLM via `build_tenant_tools` NÃO aceitam `tenant_id` nem
  `lead_phone` como parâmetros livres: ambos são injetados por closure a partir do
  contexto autenticado do turno.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from src.agent.jev_guard import (
    JEVGuard,
    extract_lead_attributes,
    record_session_authorized_prices,
    verify_no_unbacked_prices,
)
from src.agent.prompts import build_system_prompt
from src.agent.state import AgentState, ConversationStage
from src.config import Settings
from src.core.exceptions import LoboError
from src.core.schemas import (
    LeadProfile,
    LeadStatus,
    MessageBatch,
    OutgoingMediaPlan,
    OutgoingMessage,
    Provider,
    Segment,
    StandardTag,
    effective_sales_intensity,
    extract_spoken_name,
    sanitize_whatsapp_formatting,
    utcnow,
    validate_human_name,
)
from src.crm.base import CRMConnector
from src.tools.calendar import CalendarService
from src.tools.catalog import CatalogService
from src.tools.handoff import (
    EMERGENCY_MESSAGE,
    AIPauseRegistry,
    HandoffReason,
    HandoffService,
)
from src.tools.results import ToolResult, ToolStatus, normalize_text
from src.tools.tenant_data import BusinessInfoType, TenantData, TenantDataStore

logger = logging.getLogger("lobo.agent.nodes")

MAX_TOOL_ITERATIONS = 6


# --------------------------------------------------------------------------- #
# Schemas de entrada das ferramentas expostas ao LLM (sem tenant_id/lead_phone)
# --------------------------------------------------------------------------- #
class _SearchCatalogArgs(BaseModel):
    query: str = Field(
        default="",
        description="Texto livre do que o cliente procura (ex.: 'colchão de casal molas ensacadas', 'piscina 6x3', 'psicoterapia adulto').",
    )
    category: str | None = Field(
        default=None,
        description="Categoria opcional (ex.: 'colchao', 'piscina', 'servico', 'acessorio').",
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="Lista opcional de palavras-chave adicionais.",
    )


class _RealtimePriceArgs(BaseModel):
    item_id: str = Field(
        min_length=1,
        description="Código exato do item no catálogo (ex.: 'CS-ENS-CASAL', 'SP-FIB-600', 'VZ-PSI-ADULTO').",
    )
    variant: str | None = Field(
        default=None,
        description="Código opcional da variante (ex.: 'com-box', 'pacote-4').",
    )


class _DeliveryInfoArgs(BaseModel):
    city: str = Field(
        min_length=2,
        description=(
            "Local exatamente como o cliente falou: cidade, bairro (com a cidade se ele disse), ponto de "
            "referência, CEP ou coordenadas. Ex.: 'Cidade Nova, Ananindeua', 'Tapanã', '66000-000'."
        ),
    )


class _BusinessInfoArgs(BaseModel):
    info_type: BusinessInfoType = Field(
        description="Tipo de informação institucional: 'hours', 'location', 'warranty' ou 'payment_methods'."
    )


class _CheckAvailableSlotsArgs(BaseModel):
    date: str = Field(
        description="Data inicial desejada no formato AAAA-MM-DD (ex.: '2026-11-11')."
    )
    service_id: str | None = Field(
        default=None,
        description="ID do serviço (ex.: 'visita_loja', 'visita_tecnica', 'triagem_online'). Se omitido, usa o serviço padrão do tenant.",
    )
    end_date: str | None = Field(
        default=None,
        description="Data final opcional no formato AAAA-MM-DD.",
    )


class _CreateBookingArgs(BaseModel):
    slot_datetime: str = Field(
        description="Data e hora ISO-8601 exata do slot escolhido (ex.: '2026-11-11T09:00:00-03:00')."
    )
    lead_name: str | None = Field(
        default=None,
        description="Nome do cliente para o agendamento.",
    )
    service_id: str | None = Field(
        default=None,
        description="ID do serviço agendado.",
    )


class _RequestInternalConfirmationArgs(BaseModel):
    topic: str = Field(
        min_length=2,
        max_length=120,
        description="Assunto curto da confirmação interna (ex.: 'convênio específico', 'horário especial').",
    )
    question: str = Field(
        min_length=3,
        max_length=1000,
        description="Detalhe pontual e não urgente que precisa ser verificado pela equipe interna sem pausar a IA.",
    )
    customer_context: str = Field(
        default="",
        max_length=500,
        description="Contexto resumido do pedido do cliente.",
    )


class _TriggerHandoffArgs(BaseModel):
    reason: HandoffReason = Field(
        default=HandoffReason.OTHER,
        description=(
            "Motivo da transferência humana: 'customer_request', 'unknown_answer', "
            "'discount_negotiation', 'clinical_emergency', 'price_unavailable', 'qualified_closer_ready' ou 'technical_failure'."
        ),
    )
    conversation_summary: str = Field(
        default="",
        max_length=2000,
        description="Resumo executivo claro do que o cliente precisa para o atendente humano.",
    )
    summary: str | None = Field(
        default=None,
        description="Alias opcional para conversation_summary.",
    )
    suggested_action: str = Field(
        default="",
        max_length=500,
        description="Próximo passo recomendado para o atendente humano.",
    )


def _build_context_keywords_from_lead(lead: LeadProfile) -> list[str]:
    """Extrai palavras-chave de contexto já coletadas no `lead.attributes` para enriquecer buscas curtas."""
    attrs = lead.attributes or {}
    kw: list[str] = []
    for key in ("modalidade_interesse", "publico", "idade_paciente", "tecnologia", "firmeza", "tamanho", "medidas_interesse"):
        val = (attrs.get(key) or "").strip()
        if val:
            kw.append(val)
    return kw


# --------------------------------------------------------------------------- #
# Fábrica de ferramentas com tenant_id e lead_phone injetados por closure
# --------------------------------------------------------------------------- #
def build_tenant_tools(
    *,
    tenant_id: str,
    lead: LeadProfile,
    catalog: CatalogService,
    calendar: CalendarService,
    handoff: HandoffService,
    recorded_results: list[ToolResult],
    include_calendar_tools: bool = True,
    user_text: str = "",
) -> list[StructuredTool]:
    """Cria as ferramentas LangChain vinculadas de forma imutável ao `tenant_id` e `lead` do turno."""

    async def _search_catalog(
        query: str = "",
        category: str | None = None,
        keywords: list[str] | None = None,
    ) -> dict[str, Any]:
        from src.tools.catalog import tokenize as _cat_tokenize

        merged_keywords = list(keywords or [])
        query_tokens = _cat_tokenize(f"{query} {' '.join(merged_keywords)}")
        context_kw = _build_context_keywords_from_lead(lead)
        if not query_tokens and context_kw:
            merged_keywords.extend(context_kw)
        else:
            known_sizes_tok = {"solteiro", "solteirao", "viuva", "casal", "queen", "king"}
            lead_size = (lead.attributes.get("tamanho") or "").strip().lower()
            if lead_size and not (set(query_tokens) & known_sizes_tok):
                merged_keywords.append(lead_size)
            known_firm_tok = {"firme", "macio", "ortopedico", "mola", "ensacada", "espuma"}
            lead_firm = (lead.attributes.get("firmeza") or "").strip().lower()
            if lead_firm and not (set(query_tokens) & known_firm_tok):
                merged_keywords.append(lead_firm)
        if lead.attributes.get("idade_paciente") and lead.attributes["idade_paciente"] not in query:
            merged_keywords.append(lead.attributes["idade_paciente"])
        if lead.attributes.get("publico") and lead.attributes["publico"] not in query:
            merged_keywords.append(lead.attributes["publico"])

        effective_query = (query or "").strip()
        if not effective_query and not merged_keywords and not category:
            effective_query = (user_text or "").strip() or "catalogo"

        res = await catalog.search_catalog(
            tenant_id,
            effective_query or None,
            category=category,
            keywords=merged_keywords or None,
        )
        recorded_results.append(res)
        return res.to_llm_payload()

    async def _get_realtime_price(
        item_id: str,
        variant: str | None = None,
    ) -> dict[str, Any]:
        res = await catalog.get_realtime_price(tenant_id, item_id, variant=variant)
        recorded_results.append(res)
        return res.to_llm_payload()

    async def _get_delivery_info(city: str) -> dict[str, Any]:
        res = await catalog.get_delivery_info(tenant_id, city)
        recorded_results.append(res)
        return res.to_llm_payload()

    async def _get_business_info(info_type: BusinessInfoType) -> dict[str, Any]:
        res = await catalog.get_business_info(tenant_id, info_type)
        recorded_results.append(res)
        return res.to_llm_payload()

    async def _check_available_slots(
        date: str,
        service_id: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        res = await calendar.check_available_slots(
            tenant_id,
            date,
            service_id=service_id,
            end_date=end_date,
        )
        recorded_results.append(res)
        return res.to_llm_payload()

    async def _create_booking(
        slot_datetime: str,
        lead_name: str | None = None,
        service_id: str | None = None,
    ) -> dict[str, Any]:
        effective_name = (lead_name or lead.name or "").strip() or None
        res = await calendar.create_booking(
            tenant_id,
            lead.phone,
            slot_datetime,
            service_id=service_id,
            lead_name=effective_name,
        )
        if res.ok:
            if effective_name and not lead.name:
                lead.name = effective_name
            lead.status = LeadStatus.VISIT_SCHEDULED
            lead.add_tag(StandardTag.VISIT_SCHEDULED)
            lead.add_tag(StandardTag.NO_FOLLOWUP)
            lead.attributes["followup_cancelled"] = "true"
            lead.attributes["followup_cancelled_reason"] = "visit_scheduled"
        recorded_results.append(res)
        return res.to_llm_payload()

    async def _request_internal_confirmation(
        topic: str,
        question: str,
        customer_context: str = "",
    ) -> dict[str, Any]:
        res = await handoff.request_internal_confirmation(
            lead,
            topic=topic,
            question=question,
            customer_context=customer_context or user_text[:300],
        )
        recorded_results.append(res)
        return res.to_llm_payload()

    async def _trigger_human_handoff(
        reason: HandoffReason = HandoffReason.OTHER,
        conversation_summary: str = "",
        summary: str | None = None,
        suggested_action: str = "",
    ) -> dict[str, Any]:
        effective_summary = (conversation_summary or summary or user_text or "Solicitação de atendimento").strip()
        try:
            norm_reason = HandoffReason(reason)
        except ValueError:
            norm_reason = HandoffReason.OTHER

        # Validação programática anti-handoff prematuro (R2.1 / R2.2 / R2.3 / R3):
        # Nunca permite escalar dúvidas de catálogo/preço/idade quando os preços estão disponíveis no catálogo.
        has_tool_requiring_human = any(r.requires_human for r in recorded_results)
        has_all_prices_unavailable = any(
            r.tool == "search_catalog"
            and r.ok
            and isinstance(r.data, dict)
            and bool(r.data.get("results"))
            and all(not item.get("price_available", True) for item in r.data["results"])
            for r in recorded_results
        )
        if (
            not has_tool_requiring_human
            and not has_all_prices_unavailable
            and norm_reason in (HandoffReason.PRICE_UNAVAILABLE, HandoffReason.UNKNOWN_ANSWER, HandoffReason.OTHER)
        ):
            # Se o LLM tentou transferir sem nem consultar o catálogo, consulta automaticamente agora
            catalog_results_in_turn = [
                r for r in recorded_results if r.tool in ("search_catalog", "get_realtime_price") and r.ok
            ]
            if not catalog_results_in_turn:
                context_kw = _build_context_keywords_from_lead(lead)
                auto_query = " ".join(filter(None, [*context_kw, user_text, effective_summary])).strip()
                if auto_query:
                    auto_cat = await catalog.search_catalog(
                        tenant_id,
                        auto_query[:300],
                        keywords=context_kw or None,
                    )
                    recorded_results.append(auto_cat)
                    if auto_cat.ok:
                        catalog_results_in_turn.append(auto_cat)
                    if auto_cat.requires_human:
                        has_tool_requiring_human = True
                    elif isinstance(auto_cat.data, dict) and auto_cat.data.get("results"):
                        if all(not it.get("price_available", True) for it in auto_cat.data["results"]):
                            has_all_prices_unavailable = True

            if not has_tool_requiring_human and not has_all_prices_unavailable and catalog_results_in_turn:
                available_items: list[dict[str, Any]] = []
                disambig_needed = False
                disambig_options: list[dict[str, Any]] = []
                for cr in catalog_results_in_turn:
                    cr_payload = cr.to_llm_payload()
                    cr_data = cr_payload.get("data") if isinstance(cr_payload, dict) else None
                    if isinstance(cr_data, dict):
                        if cr_data.get("disambiguation_needed"):
                            disambig_needed = True
                            disambig_options = cr_data.get("disambiguation_options") or []
                        for it in cr_data.get("results") or []:
                            if it.get("price_available", True):
                                available_items.append(it)
                        if cr.tool == "get_realtime_price" and cr_data.get("price_available", True):
                            available_items.append(cr_data)

                if available_items:
                    logger.info(
                        "Handoff prematuro bloqueado pela política determinística reason=%s %s",
                        norm_reason.value,
                        lead.log_context(),
                    )
                    lead.attributes["_premature_handoff_blocked"] = "sim"
                    await handoff.request_internal_confirmation(
                        lead,
                        topic="handoff_prematuro_bloqueado",
                        question=effective_summary,
                        customer_context=user_text[:300],
                    )
                    return {
                        "tool": "trigger_human_handoff",
                        "tenant_id": tenant_id,
                        "status": "blocked_by_policy",
                        "requires_human": False,
                        "handoff_blocked": True,
                        "reason": "premature_handoff_blocked",
                        "data": {
                            "catalog_results": available_items,
                            "disambiguation_needed": disambig_needed,
                            "disambiguation_options": disambig_options,
                        },
                        "agent_instruction": (
                            "TRANSFERÊNCIA BLOQUEADA PELA POLÍTICA (INVESTIGAR ANTES DE ESCALAR): "
                            "Os valores e protocolos estão disponíveis no catálogo acima (`price_available=True`). "
                            "NÃO transfira para humano! Se `disambiguation_needed` for True (ex.: protocolos diferentes "
                            "conforme a idade da criança: 5 anos vs. 6 a 12 anos) e a idade ainda não foi informada, "
                            "cumprimente o cliente pelo nome e pergunte apenas quantos anos a criança/paciente tem. "
                            "Se a idade ou modalidade já foi informada, apresente imediatamente o valor oficial "
                            "(`price_formatted`) e as condições do protocolo correspondente."
                        ),
                    }

        res = await handoff.trigger_human_handoff(
            lead,
            reason=norm_reason,
            conversation_summary=effective_summary,
            suggested_action=suggested_action,
        )
        recorded_results.append(res)
        return res.to_llm_payload()

    tools: list[StructuredTool] = [
        StructuredTool.from_function(
            coroutine=_search_catalog,
            name="search_catalog",
            description=(
                "Busca produtos ou serviços no catálogo do tenant atual e retorna preços formatados, "
                "parcelamento, valor à vista, descrição, atributos (idade, modalidade, sessões, tamanho) e disponibilidade."
            ),
            args_schema=_SearchCatalogArgs,
        ),
        StructuredTool.from_function(
            coroutine=_get_realtime_price,
            name="get_realtime_price",
            description=(
                "Consulta o preço em tempo real e atributos de um item específico pelo código (item_id) "
                "e variante opcional."
            ),
            args_schema=_RealtimePriceArgs,
        ),
        StructuredTool.from_function(
            coroutine=_get_delivery_info,
            name="get_delivery_info",
            description=(
                "Consulta frete (fee_formatted) e prazo (lead_time_formatted) para o local citado pelo cliente: "
                "cidade, bairro, ponto de referência, CEP ou localização. Resolve bairros e cidades sozinha. "
                "Se o local não for identificado ou estiver fora da área, NÃO transfira: siga a agent_instruction "
                "(pergunte a cidade/CEP ou ofereça retirada)."
            ),
            args_schema=_DeliveryInfoArgs,
        ),
        StructuredTool.from_function(
            coroutine=_get_business_info,
            name="get_business_info",
            description=(
                "Consulta informações oficiais do estabelecimento: horário ('hours'), endereço ('location'), "
                "garantia ('warranty') ou formas de pagamento ('payment_methods')."
            ),
            args_schema=_BusinessInfoArgs,
        ),
        StructuredTool.from_function(
            coroutine=_request_internal_confirmation,
            name="request_internal_confirmation",
            description=(
                "Registra uma pendência ou confirmação interna não urgente para a equipe verificar, "
                "SEM pausar a IA e SEM transferir o atendimento."
            ),
            args_schema=_RequestInternalConfirmationArgs,
        ),
    ]
    if include_calendar_tools:
        tools.extend(
            [
                StructuredTool.from_function(
                    coroutine=_check_available_slots,
                    name="check_available_slots",
                    description=(
                        "Verifica horários disponíveis na agenda do tenant a partir de uma data (AAAA-MM-DD), "
                        "retornando sempre 2 sugestões concretas em 'suggestions'. USE SOMENTE quando o cliente "
                        "pedir para agendar visita/consulta ou perguntar horários livres; NUNCA chame em dúvidas de catálogo ou preço."
                    ),
                    args_schema=_CheckAvailableSlotsArgs,
                ),
                StructuredTool.from_function(
                    coroutine=_create_booking,
                    name="create_booking",
                    description=(
                        "Confirma e grava um agendamento para o cliente no horário ISO escolhido (slot_datetime)."
                    ),
                    args_schema=_CreateBookingArgs,
                ),
            ]
        )
    tools.append(
        StructuredTool.from_function(
            coroutine=_trigger_human_handoff,
            name="trigger_human_handoff",
            description=(
                "Transfere imediatamente o atendimento para um especialista humano, registrando nota "
                "privada no CRM e pausando a IA. PROIBIDO usar para perguntas normais de preço ou falta de idade/medida."
            ),
            args_schema=_TriggerHandoffArgs,
        )
    )
    return tools


# --------------------------------------------------------------------------- #
# Modelo determinístico de conversa com Tool Calling nativo (Testes/Simulação)
# --------------------------------------------------------------------------- #
_ISO_SLOT_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?)\b")
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_ITEM_CODE_RE = re.compile(r"\b([A-Z]{2}-[A-Z]{3,5}-[A-Z0-9]+(?:-[A-Z0-9]+)*)\b")


class DeterministicSalesChatModel(BaseChatModel):
    """Implementação `BaseChatModel` determinística com suporte real a `bind_tools`.

    Permite executar todo o ciclo do LangGraph (SystemMessage -> HumanMessage ->
    AIMessage(tool_calls) -> execução das `StructuredTool`s -> ToolMessage ->
    AIMessage final) sem depender de rede externa em testes automatizados e na
    simulação local, garantindo latência zero e reprodutibilidade de 100%.
    """

    model_name: str = "gemini-3.8-flash"
    bound_tool_names: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "lobo-deterministic-sales-model"

    def bind_tools(self, tools: list[BaseTool | Any], **kwargs: Any) -> Runnable[Any, Any]:
        names = [getattr(t, "name", str(t)) for t in tools]
        return self.model_copy(update={"bound_tool_names": names})

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        ai_msg = self._step(messages)
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])

    def _step(self, messages: list[BaseMessage]) -> AIMessage:
        # Localiza a última mensagem humana e eventuais ToolMessages subsequentes
        last_human_idx = -1
        for idx in range(len(messages) - 1, -1, -1):
            if isinstance(messages[idx], HumanMessage):
                last_human_idx = idx
                break

        user_text = str(messages[last_human_idx].content) if last_human_idx >= 0 else ""
        sys_text = next((str(m.content) for m in messages if isinstance(m, SystemMessage)), "")
        trailing_tools = [
            m for m in messages[last_human_idx + 1 :] if isinstance(m, ToolMessage)
        ] if last_human_idx >= 0 else []

        if not trailing_tools:
            tool_calls = self._plan_tool_calls(user_text, sys_text)
            if tool_calls:
                return AIMessage(content="", tool_calls=tool_calls)
            return AIMessage(content=self._discovery_reply(user_text, sys_text))

        return self._synthesize_from_tools(user_text, sys_text, trailing_tools)

    @staticmethod
    def _extract_lead_name_from_sys(sys_text: str) -> str:
        lead_name_match = re.search(r"(?m)^-\s*Nome do lead:\s*([^.\n]+)\.", sys_text)
        raw = lead_name_match.group(1).strip() if lead_name_match else ""
        raw = re.sub(r"\s*\([^)]*\)$", "", raw).strip()
        if raw.lower() in ("não informado", "nao informado", "lead playground"):
            return ""
        return raw

    @staticmethod
    def _prompt_tactical_context(sys_text: str) -> tuple[str, int, str | None, str | None]:
        """Extrai `(conduct_mode, name_ask_count, company_name, greeting_role)` do System Prompt."""
        m_cond = re.search(r"(?m)^-\s*modo_conduta_turno:\s*([a-z0-9_]+)", sys_text)
        conduct = m_cond.group(1).strip() if m_cond else "discover_consultative"
        m_cnt = re.search(r"(?:name_ask_count=)(\d+)", sys_text)
        ask_count = int(m_cnt.group(1)) if m_cnt else 0
        m_comp = re.search(r"empresa \*+([^*]+?)\*+", sys_text)
        company = m_comp.group(1).strip() if m_comp else None
        m_role = re.search(r"(?m)^-\s*apresentacao_abertura:\s*(.+)$", sys_text)
        greeting_role = m_role.group(1).strip() if m_role else None
        return conduct, ask_count, company, greeting_role

    def _plan_tool_calls(self, user_text: str, sys_text: str) -> list[dict[str, Any]]:
        norm = f" {normalize_text(user_text)} "
        calls: list[dict[str, Any]] = []
        conduct_mode, _, _, _ = self._prompt_tactical_context(sys_text)

        def add_call(name: str, args: dict[str, Any]) -> None:
            if not self.bound_tool_names or name in self.bound_tool_names:
                calls.append({"name": name, "args": args, "id": f"call_{uuid.uuid4().hex[:10]}"})

        # 0. Abertura sem nome confirmado e sem pergunta objetiva -> pergunta apenas o nome primeiro
        if conduct_mode in ("ask_name_only", "graceful_discard_lost"):
            return calls

        # 0b. Objeção de preço ("Achei caro", "Tá caro") ou encerramento por incompatibilidade (ex.: só Unimed / outra especialidade)
        if self._is_price_objection(norm) or self._is_not_fit_or_lost_closure(norm):
            return calls

        # 1. Código explícito de item (ex.: CS-ENS-CASAL)
        code_match = _ITEM_CODE_RE.search(user_text.upper())
        if code_match and any(k in norm for k in (" preco ", " valor ", " custa ", " box ", " variante ")):
            variant = "com-box" if " box " in norm else None
            add_call("get_realtime_price", {"item_id": code_match.group(1), "variant": variant})

        # 2. Busca no catálogo (específica ou exploratória/anúncio)
        attrs = extract_lead_attributes(user_text)
        catalog_triggers = (
            "colchao", "colchoes", "mola", "molas", "ensacada", "ensacadas", "ensacda", "pocket", "poket",
            "espuma", "ortopedico", "ortopedco", "ortopediko", "casal", "queen", "quen", "queem", "quenn",
            "king", "solteirao", "viuva", "solteiro", "soltero", "souteiro",
            "firme", "mais firme", "macio", "mais macio", "coluna", "cama box", "base box",
            "piscina", "piscinas", "fibra", "aquecedor",
            "psicoterapia", "psicoterpia", "terapia", "psicologo", "psicologa",
            "psiquiatria", "psiquiatra", "consulta psiquiatrica", "laudo psiquiatrico",
            "neuropsicologica", "neuropsicologia", "avaliacao psicologica", "psicodiagnostico",
            "avaliacao", "avalicao", "tdah", "autismo", "laudo", "sessao", "sessoes", "quantas sessoes",
            "protocolo", "devolutiva", "infantil",
            "preco", "precos", "valor", "valores", "quanto custa", "qual o valor", "qual valor",
            "orcamento", "parcela", "parcelado", "parcelamento",
            "geladeira", "travesseiro",
            # Exploratórias / Anúncios ("outros modelos", "quais as opções", etc.)
            "outros modelos", "outro modelo", "quais modelos", "quais as opcoes", "quais opcoes",
            "o que voces tem", "tem promocao", "quero saber mais", "to pesquisando", "estou pesquisando",
            # Agência (tenant `loboads`)
            "trafego", "anuncio", "meta ads", "google ads", "sales agent", "agente de ia", "automacao", "chatbot",
        )
        is_booking_request = any(
            k in norm
            for k in (
                "agendar", "agendamento", "marcar consulta", "marcar avaliacao",
                "marcar sessao", "marcar visita", "quero marcar", "quero agendar",
                "gostaria de agendar",
            )
        )
        # Se for apenas um pedido de agendamento vindo de anúncio ("vi no anúncio e quero agendar minha avaliação"),
        # prioriza a triagem de agendamento em vez de buscar palavras genéricas como "anuncio"/"avaliacao" no catálogo.
        booking_ignored_triggers = (
            {"anuncio", "avaliacao", "sessao"} if is_booking_request else {"anuncio"}
        )
        has_non_ad_catalog_trigger = (
            any(
                (f" {t} " in norm or t in norm)
                for t in catalog_triggers
                if t not in booking_ignored_triggers
            )
            or bool(attrs.get("idade_paciente"))
        )
        if has_non_ad_catalog_trigger or ("anuncio" in norm and not is_booking_request):
            # Se a mensagem tem cabeçalho de anúncio ("... MENSAGEM DO CLIENTE: Ola Gostaria ver outros modelos")
            # e o cliente pede "outros modelos" / "quais opções", prioriza o pedido do cliente na busca
            ad_client_split = re.split(r"mensagem do cliente\s*:", user_text, maxsplit=1, flags=re.IGNORECASE)
            if len(ad_client_split) == 2 and any(
                k in normalize_text(ad_client_split[1])
                for k in ("outros modelos", "outro modelo", "quais modelos", "quais as opcoes", "quais opcoes", "o que voces tem")
            ):
                query_text = ad_client_split[1].strip()
            else:
                # Extrai a linha/trecho relevante de produto para uma busca limpa
                non_quoted_product_lines = [
                    line.strip()
                    for line in user_text.splitlines()
                    if not line.strip().startswith("[Lead respondeu citando")
                    and any(t in normalize_text(line) for t in catalog_triggers)
                ]
                product_lines = non_quoted_product_lines or [
                    line.strip()
                    for line in user_text.splitlines()
                    if any(t in normalize_text(line) for t in catalog_triggers)
                ]
                query_text = " ".join(product_lines) if product_lines else user_text

            # Enriquece buscas curtas de continuidade (ex.: "Quanto custa?", "Ele tem 8 anos") com o contexto da sessão
            norm_query = normalize_text(query_text)
            explicit_service = any(
                t in norm_query
                for t in (
                    "colchao",
                    "piscina",
                    "psicoterapia",
                    "terapia",
                    "psicologo",
                    "psicologa",
                    "psiquiatria",
                    "psiquiatra",
                    "consulta psiquiatrica",
                    "laudo psiquiatrico",
                    "neuropsicologica",
                    "neuropsicologia",
                    "psicodiagnostico",
                    "ambulatorio",
                    "geladeira",
                    "travesseiro",
                )
            )
            ctx_map: dict[str, str] = {}
            for ctx_key in ("modalidade_interesse", "publico", "idade_paciente", "tamanho", "tecnologia", "firmeza"):
                m_ctx = re.search(rf"\b{ctx_key}=([^,\n\)|]+)", sys_text)
                if m_ctx:
                    ctx_map[ctx_key] = m_ctx.group(1).strip()
            if attrs.get("idade_paciente"):
                ctx_map["idade_paciente"] = str(attrs["idade_paciente"]).strip()
            if attrs.get("tamanho"):
                ctx_map["tamanho"] = str(attrs["tamanho"]).strip()

            size_tokens_in_query = any(
                s in norm_query for s in ("solteiro", "solteirao", "viuva", "casal", "queen", "king")
            )
            ctx_parts: list[str] = []
            if not explicit_service:
                for ctx_key in ("modalidade_interesse", "publico", "idade_paciente"):
                    if ctx_map.get(ctx_key) and ctx_map[ctx_key] not in ctx_parts:
                        ctx_parts.append(ctx_map[ctx_key])
                if ctx_map.get("tamanho") and not size_tokens_in_query:
                    ctx_parts.append(ctx_map["tamanho"])
            else:
                # Se o cliente já nomeou o serviço/produto desejado, preserva apenas idade e tamanho (se faltante).
                idade_val = ctx_map.get("idade_paciente")
                if idade_val and "anos" not in norm_query and "aninho" not in norm_query:
                    ctx_parts.append(idade_val)
                if ctx_map.get("tamanho") and not size_tokens_in_query:
                    ctx_parts.append(ctx_map["tamanho"])
            if ctx_parts:
                query_text = f"{' '.join(ctx_parts)} {query_text}".strip()

            add_call("search_catalog", {"query": query_text})

        # 3. Entrega / Frete / Bairros (resolvidos pelo gazetteer e zonas do PRÓPRIO tenant)
        bairro = attrs.get("bairro")
        city = attrs.get("cidade")
        if bairro or any(k in norm for k in (" entrega", " entregam", " frete", " enviam")):
            target_city = bairro or city
            if not target_city:
                # Passa o texto do cliente: a ferramenta resolve bairro/cidade/CEP de forma genérica
                target_city = " ".join(user_text.split())[:200]
            if target_city:
                add_call("get_delivery_info", {"city": target_city})

        # 4. Informações do negócio
        if any(k in norm for k in ("horario de funcionamento", "que horas abre", "horas funciona")):
            add_call("get_business_info", {"info_type": "hours"})
        elif any(k in norm for k in ("endereco", "onde fica", "localizacao")):
            add_call("get_business_info", {"info_type": "location"})
        elif "garantia" in norm:
            add_call("get_business_info", {"info_type": "warranty"})
        elif any(k in norm for k in ("forma de pagamento", "formas de pagamento", "aceita pix", "aceita cartao")):
            add_call("get_business_info", {"info_type": "payment_methods"})

        # 5. Agenda (confirmação de slot ISO ou consulta de disponibilidade APÓS triagem)
        slot_match = _ISO_SLOT_RE.search(user_text)
        if slot_match and any(k in norm for k in ("agendar", "marcar", "confirmo", "quero esse", "fechar", "reservar")):
            add_call("create_booking", {"slot_datetime": slot_match.group(1)})
        elif any(k in norm for k in ("agendar", "agendamento", "marcar", "horario disponivel", "horarios disponiveis", "visita tecnica", "visitar a loja")):
            date_match = _ISO_DATE_RE.search(user_text)
            has_explicit_day = bool(date_match) or any(
                d in norm for d in (" amanha ", " hoje ", " segunda", " terca", " quarta", " quinta", " sexta", " sabado")
            )
            has_qualification = any(
                k in sys_text
                for k in ("tamanho=", "publico=", "modalidade_interesse=", "medidas_interesse=", "cidade=", "Status do lead: qualified")
            ) or bool(attrs.get("tamanho") or attrs.get("publico") or attrs.get("medidas_interesse"))

            # Regra do Funil Obrigatório (Seção 3): só consulta a agenda se o lead já passou pela triagem
            # OU se especificou uma data/dia concreto para verificar horários.
            if has_explicit_day or has_qualification:
                if date_match:
                    target_date = date_match.group(1)
                else:
                    sys_date_match = _ISO_DATE_RE.search(sys_text)
                    base_date = (
                        datetime.strptime(sys_date_match.group(1), "%Y-%m-%d").date()
                        if sys_date_match
                        else utcnow().date()
                    )
                    target_date = (base_date + timedelta(days=1)).isoformat()
                add_call("check_available_slots", {"date": target_date})

        return calls

    @staticmethod
    def _is_price_objection(norm: str) -> bool:
        return any(
            p in norm
            for p in (
                "achei caro",
                "ta caro",
                "esta caro",
                "muito caro",
                "ficou caro",
                "valor alto",
                "preco alto",
                "acima do meu orcamento",
                "pesado no orcamento",
                "fora do meu orcamento",
            )
        )

    @staticmethod
    def _is_not_fit_or_lost_closure(norm: str) -> bool:
        return any(
            p in norm
            for p in (
                "so atendo pela unimed",
                "so posso pela unimed",
                "so pela unimed",
                "so pelo plano",
                "so pelo convenio",
                "queria direto pela unimed",
                "vou procurar pela unimed",
                "vou ver pela unimed",
                "vou procurar pelo plano",
                "vou ver pelo convenio",
                "preciso pela unimed",
                "nao posso particular",
                "neuropediatra",
                "endocrinologista",
                "fonoaudiologo",
                "fonoaudiologa",
                "terapeuta ocupacional",
                "nao tenho mais interesse",
                "nao quero mais",
                "ja fechei com outro",
                "pode encerrar",
            )
        )

    @staticmethod
    def _has_explicit_price_question(norm: str) -> bool:
        return any(
            k in norm
            for k in (
                "quanto custa",
                "qual o valor",
                "qual valor",
                "qual o preco",
                "qual preco",
                " preco",
                " precos",
                " valor",
                " valores",
                "orcamento",
                "parcela",
                "parcelado",
                "parcelamento",
                "quantas sessoes",
            )
        )

    def _discovery_reply(self, user_text: str, sys_text: str) -> str:
        norm = f" {normalize_text(user_text)} "
        conduct_mode, name_ask_count, company_from_sys, greeting_role = self._prompt_tactical_context(sys_text)

        # 0. Despedida/desqualificação elegante quando o lead só quer convênio/Unimed ou especialidade não atendida
        if conduct_mode == "graceful_discard_lost" or self._is_not_fit_or_lost_closure(norm):
            if any(
                s in norm
                for s in ("neuropediatra", "endocrinologista", "fonoaudiologo", "fonoaudiologa", "terapeuta ocupacional")
            ):
                return (
                    "Compreendo! 😊 Aqui na *Vizzu Psicologia* atuamos especificamente com *Psicologia*, "
                    "*Neuropsicologia* e *Psiquiatria* (médico psiquiatra particular), então não contamos com essa outra "
                    "especialidade na clínica.\n\n"
                    "Torço para que você encontre o especialista ideal rapidinho! Se precisar de Psicologia, "
                    "Neuropsicologia ou Psiquiatria no futuro, estaremos de portas abertas. Um abraço carinhoso!"
                )
            if any(u in norm for u in ("unimed", "plano", "convenio", "particular")):
                return (
                    "Entendi! 😊 Como nossos atendimentos aqui na *Vizzu Psicologia* são particulares "
                    "(com emissão de recibo para reembolso), torço para que consiga o especialista pela Unimed! "
                    "Se precisar de nós no futuro, estaremos de portas abertas. Um abraço carinhoso!"
                )
            return (
                "Certo, agradeço muito o seu contato! 😊 Vou encerrar nosso atendimento por aqui para não te "
                "incomodar, e se precisar de algo no futuro pode chamar. Um abraço!"
            )

        # 1. Quebra de Objeção de Preço ("Achei caro") — SDR/Closer Consultivo Master
        if self._is_price_objection(norm):
            if "segmento: `psychology`" in sys_text:
                return (
                    "Te entendo! 😊 Cuidar da saúde emocional faz toda diferença no dia a dia.\n\n"
                    "Aqui na Vizzu, a gente emite *recibo para reembolso no plano de saúde* e também tem o *pacote mensal*, "
                    "que reduz o valor por sessão e dá para parcelar no cartão. Prefere que eu te explique como funciona "
                    "o pacote mensal ou o reembolso?"
                )
            if "segmento: `pools`" in sys_text:
                return (
                    "Te entendo! 😊 Uma piscina de fibra da Splash dura muitos anos, tem *5 anos de garantia estrutural* "
                    "e valoriza o imóvel para toda a família.\n\n"
                    "Aqui na Região Metropolitana você tem *entrega grátis* e parcelamento em até *10x sem juros* "
                    "(ou em até 12x no cartão). Quer que eu simule uma parcela que caiba melhor no seu orçamento?"
                )
            return (
                "Te entendo! 😊 Um colchão bom faz diferença todo dia na *saúde da sua coluna* e no seu descanso, "
                "com durabilidade de anos sem afundar e *3 anos de garantia de fábrica*.\n\n"
                "Pra ficar mais leve no bolso, temos *entrega grátis* na Região Metropolitana e parcelamento em até "
                "*10x sem juros* no cartão (ou desconto no Pix à vista). Prefere aproveitar em *10x sem juros* ou quer "
                "ver também nossa linha de espuma com ótimo custo-benefício?"
            )

        # 2. Reconhecimento de Lead Recorrente ("returning_contact=sim") e Fluxo "Nome Primeiro"
        lead_name = self._extract_lead_name_from_sys(sys_text)

        # Turno 1 sem nome confirmado e abertura ampla -> 2 balões: boas-vindas + papel + 1 pergunta (nome)
        if conduct_mode == "ask_name_only" and not lead_name and name_ask_count == 0:
            company = company_from_sys or "nossa empresa"
            role_line = greeting_role or "Faço parte da equipe de atendimento."
            return (
                f"Olá! Seja muito bem-vindo(a) à *{company}*! 😊 {role_line}\n\n"
                "Como posso te chamar?"
            )

        already_greeted = "ja_cumprimentado_nesta_sessao=sim" in sys_text
        if already_greeted and lead_name and "name_confirmed=sim" in sys_text and len(user_text.split()) <= 5:
            size_match = re.search(r"\btamanho=([^,\n\)|]+)", sys_text)
            if "segmento: `mattress`" in sys_text:
                if size_match:
                    sz = size_match.group(1).strip()
                    return (
                        f"Prazer, {lead_name}! 😊 Vi aqui que você tá vendo opção no {sz}. "
                        "Quer que eu veja as opções a pronta-entrega em estoque ou preparamos uma cotação certinha pra você?"
                    )
                return (
                    f"Prazer, {lead_name}! 😊 Qual medida de colchão você tá procurando hoje?"
                )
            if "segmento: `psychology`" in sys_text:
                return f"Prazer, {lead_name}! 😊 Como posso te acolher hoje?"
            return f"Prazer, {lead_name}! 😊 Em que posso te ajudar agora?"

        is_returning = "returning_contact=sim" in sys_text or (
            "(recorrente)" in sys_text and "returning_contact=nao" not in sys_text
        )

        # 3. Triagem Consultiva Obrigatória antes do Agendamento (quando o lead pede agendamento no escuro)
        is_booking_request = any(
            k in norm
            for k in (
                "agendar", "agendamento", "marcar consulta", "marcar avaliacao",
                "marcar sessao", "marcar visita", "quero marcar", "quero agendar",
                "gostaria de agendar",
            )
        )
        has_ad_context = "Origem do lead: Anúncio" in sys_text or "origem_anuncio=meta_ads" in sys_text

        can_ask_name = (not lead_name and name_ask_count == 0)
        ask_name_clause = " Como posso te chamar?" if can_ask_name else ""

        if is_booking_request:
            if not lead_name and name_ask_count == 0:
                return "Oi! Tudo bem por aqui 😊 Vamos organizar seu agendamento sim, antes como posso te chamar?"
            if "segmento: `psychology`" in sys_text:
                return (
                    f"Olá{f', {lead_name}' if lead_name else ''}! Tudo bem? Seja muito bem-vindo(a) à Vizzu Psicologia! 😊 "
                    "Com certeza vamos organizar o seu agendamento!\n\n"
                    "Para eu separar o profissional com a *especialidade* ideal para o seu horário: "
                    "o atendimento seria para *você (adulto)* ou para um *filho/dependente (qual a idade)*? "
                    "E você busca *psicoterapia* ou *avaliação neuropsicológica* (e já fez terapia antes ou seria a primeira vez)?"
                )
            if "segmento: `pools`" in sys_text:
                return (
                    f"Opa{f', {lead_name}' if lead_name else ''}! Tudo bom? Seja muito bem-vindo(a) à Splash Piscinas! 🏊‍♂️ "
                    "Maravilha! Antes de agendarmos a visita técnica no seu espaço:\n\n"
                    "Você fala de qual *cidade* e já tem uma ideia do *tamanho de piscina* que cabe no seu terreno (ex.: 6x3m, 7x3,5m ou 8x4m)?"
                )
            return (
                f"Oi{f', {lead_name}' if lead_name else ''}! Tudo bem? 😊 "
                "Nossa loja fica na *Av. Tavares Bastos, 1246F (Marambaia)* com vários modelos montados pra você deitar e testar!\n\n"
                "Pra eu já separar as opções certas quando você chegar: qual medida você precisa "
                "(solteiro, casal, queen ou king) e prefere algo mais firme pra coluna ou mais macio de molas ensacadas?"
            )

        if is_returning:
            greeting_name = f", {lead_name}" if lead_name else ""
            if can_ask_name:
                return f"Oi{greeting_name}! Que bom falar com você de novo! 😊 Como posso te chamar?"
            return (
                f"Oi{greeting_name}! Que bom falar com você de novo! 😊\n\n"
                "Como posso te ajudar hoje?"
            )

        if has_ad_context:
            if "segmento: `psychology`" in sys_text:
                return (
                    f"Oi{f', {lead_name}' if lead_name else ''}, tudo bem? Seja muito bem-vindo(a) à Vizzu Psicologia! 😊{ask_name_clause}\n\n"
                    "Pra eu te direcionar certinho: o atendimento seria pra você (adulto) "
                    "ou pra criança/adolescente (qual a idade)? E você busca psicoterapia ou avaliação neuropsicológica?"
                )
            if "segmento: `pools`" in sys_text:
                return (
                    f"Oi{f', {lead_name}' if lead_name else ''}, tudo bem? Seja muito bem-vindo(a) à Splash Piscinas! 🏊‍♂️{ask_name_clause}\n\n"
                    "Pra eu preparar as melhores opções: de qual cidade você fala e qual o espaço aproximado disponível no terreno?"
                )
            return (
                f"Oi{f', {lead_name}' if lead_name else ''}! Tudo bem? Seja muito bem-vindo(a) à Companhia dos Sonhos! 😊 "
                f"Temos vários modelos a pronta-entrega aqui na loja da *Tavares Bastos (Marambaia)*!{ask_name_clause}\n\n"
                "Pra eu te indicar sem erro: qual medida você procura e você prefere um colchão mais firme pra coluna "
                "ou mais macio de molas ensacadas?"
            )

        if "segmento: `psychology`" in sys_text:
            if any(k in norm for k in ("plano de saude", "convenio", "reembolso", "recibo", "particular")):
                return (
                    f"Oi{f', {lead_name}' if lead_name else ''}! Tudo bem? 😊\n\n"
                    "Nossos atendimentos são particulares e emitimos recibo detalhado pra você pedir reembolso no seu plano de saúde.\n\n"
                    "Você busca atendimento pra adulto ou infantil (criança)?"
                )
            return (
                f"Oi{f', {lead_name}' if lead_name else ''}! Tudo bem? 😊\n\n"
                "Pra eu te direcionar da melhor forma: você busca atendimento pra adulto ou infantil (criança)?"
            )
        if "segmento: `pools`" in sys_text:
            return (
                f"Oi{f', {lead_name}' if lead_name else ''}! Tudo bem? 😊\n\n"
                "Pra eu preparar seu orçamento: de qual cidade você fala e qual é o espaço aproximado "
                "disponível no terreno? Se puder mandar foto da área, ajuda bastante!"
            )
        if "segmento: `generic`" in sys_text:
            company = company_from_sys or "nossa empresa"
            return (
                f"Oi{f', {lead_name}' if lead_name else ''}! Tudo bem? 😊\n\n"
                f"Aqui na {company}, me conta um pouco sobre o seu negócio: qual é o segmento e qual é o principal "
                "objetivo comercial hoje?"
            )
        return (
            f"Oi{f', {lead_name}' if lead_name else ''}! 😊\n\n"
            "Me conta, você tá procurando colchão pra qual medida ou já tem algum modelo em mente?"
        )

    def _synthesize_from_tools(
        self,
        user_text: str,
        sys_text: str,
        tool_messages: list[ToolMessage],
    ) -> AIMessage:
        payloads: list[dict[str, Any]] = []
        for tm in tool_messages:
            try:
                data = json.loads(tm.content) if isinstance(tm.content, str) else tm.content
                if isinstance(data, dict):
                    payloads.append(data)
            except ValueError:
                continue

        # Se já houve handoff executado na tool, retorna a mensagem ao cliente
        for p in payloads:
            if p.get("tool") == "trigger_human_handoff" and isinstance(p.get("data"), dict):
                msg = p["data"].get("customer_message")
                if msg:
                    return AIMessage(content=sanitize_whatsapp_formatting(str(msg)))

        # Se alguma ferramenta exige humano (ex.: item sem preço ou fora da área), aciona handoff
        needs_human = next((p for p in payloads if p.get("requires_human")), None)
        if needs_human is not None:
            reason_raw = str(needs_human.get("reason") or "")
            if "price" in reason_raw or needs_human.get("tool") == "get_realtime_price":
                h_reason = HandoffReason.PRICE_UNAVAILABLE.value
            else:
                h_reason = HandoffReason.UNKNOWN_ANSWER.value
            if not self.bound_tool_names or "trigger_human_handoff" in self.bound_tool_names:
                already_called = any(p.get("tool") == "trigger_human_handoff" for p in payloads)
                if not already_called:
                    return AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "trigger_human_handoff",
                                "args": {
                                    "reason": h_reason,
                                    "conversation_summary": f"Cliente solicitou item/condição que requer confirmação humana ({reason_raw}). Pedido original: {user_text[:300]}",
                                    "suggested_action": "Confirmar disponibilidade/valor com o cliente.",
                                },
                                "id": f"call_{uuid.uuid4().hex[:10]}",
                            }
                        ],
                    )

        norm = f" {normalize_text(user_text)} "
        conduct_mode, name_ask_count, company_from_sys, greeting_role = self._prompt_tactical_context(sys_text)
        lead_name = self._extract_lead_name_from_sys(sys_text)

        has_ad_context = (
            "Origem do lead: Anúncio" in sys_text
            or "origem_anuncio=meta_ads" in sys_text
            or "mensagem do cliente" in norm
            or "vi no anuncio" in norm
            or "vi a propaganda" in norm
        )

        is_returning = "returning_contact=sim" in sys_text or (
            "(recorrente)" in sys_text and "returning_contact=nao" not in sys_text
        )

        already_greeted = "ja_cumprimentado_nesta_sessao=sim" in sys_text
        asking_name_this_turn = (conduct_mode == "ack_and_ask_name" and not lead_name and name_ask_count == 0)
        if already_greeted:
            if lead_name and any(k in norm for k in ("me chamo", "meu nome", "sou a ", "sou o ")):
                greeting = f"Prazer, {lead_name}! 😊"
            else:
                greeting = ""
        elif has_ad_context:
            if "segmento: `mattress`" in sys_text:
                greeting = (
                    f"Oi{f', {lead_name}' if lead_name else ''}! Seja muito bem-vindo(a) à Companhia dos Sonhos! 😊 "
                    "Temos várias opções a pronta-entrega aqui na loja da *Tavares Bastos (Marambaia)*!"
                )
            else:
                greeting = f"Oi{f', {lead_name}' if lead_name else ''}! Seja muito bem-vindo(a)! 😊"
        elif is_returning and lead_name:
            greeting = f"Oi, {lead_name}! Que bom falar com você de novo! 😊"
        elif not lead_name and asking_name_this_turn:
            company = company_from_sys or "nossa empresa"
            role_line = greeting_role or "Faço parte da equipe de atendimento."
            greeting = f"Olá! Seja muito bem-vindo(a) à *{company}*! 😊 {role_line}"
        elif not lead_name:
            greeting = "Oi! 😊"
        else:
            greeting = f"Oi, {lead_name}! Tudo bem? 😊"

        parts: list[str] = [greeting] if greeting else []
        presented_featured_highlights = False
        is_featured_fallback = False
        closing_question: str | None = None

        has_style_pref = any(
            k in norm
            for k in (
                "firme",
                "mais firme",
                "extra firme",
                "ortopedico",
                "macio",
                "mais macio",
                "mola",
                "molas",
                "ensacada",
                "pocket",
                "espuma",
                "coluna",
                "com box",
                "base box",
                "cama box",
                "conjunto",
            )
        ) or (
            ("tecnologia=" in sys_text and "tecnologia=nao" not in sys_text)
            or ("firmeza=" in sys_text)
        )
        asked_models_list = any(
            k in norm
            for k in (
                "outros modelos",
                "outro modelo",
                "quais modelos",
                "modelos",
                "quais as opcoes",
                "quais opcoes",
                "o que voces tem",
            )
        )
        asked_price_or_models = self._has_explicit_price_question(norm) or asked_models_list
        has_delivery_in_turn = any(p.get("tool") == "get_delivery_info" for p in payloads)

        for p in payloads:
            tool_name = p.get("tool")
            data = p.get("data") or {}
            if tool_name == "search_catalog" and p.get("status") == "ok":
                if data.get("requested_size_unavailable"):
                    req_sz = str(data["requested_size_unavailable"])
                    if req_sz == "solteirao":
                        parts.append(
                            "Solteirão (0,96x2,03) eu tô sem pronta-entrega hoje aqui na loja, "
                            "e o solteiro padrão também acabou de sair."
                        )
                        closing_question = (
                            "Se fizer questão do solteirão eu vejo o prazo de fábrica pra ti, mas me diz: "
                            "precisa ser essa medida mesmo ou um casal já caberia aí no espaço?"
                        )
                    else:
                        lbl = data.get("requested_size_label") or req_sz
                        parts.append(f"Na medida {lbl} eu tô sem pronta-entrega hoje aqui na loja.")
                        closing_question = (
                            "Quer que eu veja o prazo de encomenda na fábrica ou prefere ver as opções "
                            "a pronta-entrega no tamanho casal?"
                        )
                    continue

                raw_results = data.get("results") or []
                in_stock_only = [r for r in raw_results if r.get("in_stock", True)]
                results = in_stock_only if in_stock_only else raw_results
                is_featured_fallback = bool(data.get("featured_fallback"))
                disambiguation_needed = bool(data.get("disambiguation_needed"))
                is_multi_highlight = is_featured_fallback or asked_models_list
                if disambiguation_needed and not is_multi_highlight:
                    asked_price = self._has_explicit_price_question(norm)
                    options = data.get("disambiguation_options") or []
                    age_labels = list(dict.fromkeys(str(opt.get("idade")).strip() for opt in options if opt.get("idade")))
                    ages_str = " ou ".join(f"*{a}*" for a in age_labels) if age_labels else "a faixa etária"
                    first_opt_name = str(options[0].get("name") or "") if options else ""
                    service_label = (
                        "Avaliação Psicológica"
                        if "Avaliação Psicológica" in first_opt_name and "Neuropsicológica" not in first_opt_name
                        else "Avaliação Neuropsicológica"
                    )
                    if asked_price:
                        parts.append(
                            f"A {service_label} tem protocolos conforme a idade ({ages_str}), "
                            "com testes padronizados, devolutiva e laudo."
                        )
                        if "infantil" in norm or "publico=infantil" in sys_text or "filho" in norm or "filha" in norm:
                            closing_question = "Quantos anos o seu filho(a) tem pra eu te passar o valor certinho?"
                        else:
                            closing_question = "Para quem seria a avaliação e qual a idade pra eu te passar o valor exato?"
                    else:
                        # Caso B (TAREFA 5): Abordagem aberta sem perguntar preço -> acolhe em 1 linha e faz 1 pergunta de descoberta
                        parts.append(
                            f"A {service_label} avalia atenção, aprendizagem e desenvolvimento emocional de forma personalizada."
                        )
                        if "infantil" in norm or "publico=infantil" in sys_text or "filho" in norm or "filha" in norm:
                            closing_question = "Quantos aninhos tem o seu filho(a)?"
                        else:
                            closing_question = "Para quem seria a avaliação e qual é a idade?"
                    if not lead_name and name_ask_count == 0 and not asking_name_this_turn and "como posso te chamar" not in greeting.lower():
                        closing_question += " A propósito, como posso te chamar?"
                elif (
                    "segmento: `mattress`" in sys_text
                    and not is_featured_fallback
                    and not disambiguation_needed
                    and in_stock_only
                    and not asked_price_or_models
                    and not has_style_pref
                    and not has_delivery_in_turn
                ):
                    # Descoberta consultiva ANTES de despejar preços quando o cliente citou só a medida (ex.: "Pode ser o king")
                    size_raw = str((in_stock_only[0].get("attributes") or {}).get("tamanho") or "").strip()
                    size_lbl = size_raw.capitalize() if size_raw else ""
                    parts.append(
                        f"No {size_lbl} a gente tem opção a pronta-entrega sim!"
                        if size_lbl
                        else "A gente tem opção a pronta-entrega sim!"
                    )
                    closing_question = (
                        "Pra eu te indicar o modelo certo sem erro, você prefere um colchão mais firme pra coluna "
                        "ou mais macio de molas ensacadas (só o colchão ou conjunto com a base box)?"
                    )
                elif results and is_multi_highlight and len(results) >= 2:
                    presented_featured_highlights = True
                    parts.append("Separei os principais modelos a pronta-entrega aqui da loja:")
                    highlights: list[str] = []
                    for item in results[:3]:
                        i_name = item.get("name", "Produto")
                        i_desc = item.get("description") or "Modelo a pronta-entrega na loja."
                        i_attrs = item.get("attributes") or {}
                        i_medidas = i_attrs.get("medidas")
                        header_line = f"✅ *{i_name}*"
                        if i_medidas:
                            header_line += f" ({i_medidas})"
                        card_lines = [header_line, i_desc]
                        if item.get("price_available"):
                            p_fmt = item.get("price_formatted")
                            inst_fmt = item.get("installments_formatted")
                            cash_fmt = item.get("cash_price_formatted")
                            price_line = f"💰 *{p_fmt}*"
                            if inst_fmt:
                                if str(inst_fmt).lower().startswith("em até"):
                                    price_line += f" ({inst_fmt})"
                                else:
                                    price_line += f" em até {inst_fmt}"
                            if cash_fmt:
                                price_line += f" (ou {cash_fmt} à vista)"
                            card_lines.append(price_line)
                        highlights.append("\n".join(card_lines))
                    parts.append("\n\n".join(highlights))
                elif results:
                    top = results[0]
                    if len(results) > 1 and has_style_pref:
                        if any(k in norm for k in ("firme", "ortopedico", "espuma", "d45", "d33")):
                            matched = next(
                                (
                                    r
                                    for r in results
                                    if normalize_text(str((r.get("attributes") or {}).get("firmeza") or ""))
                                    in ("firme", "extra firme")
                                    or "ortoped" in normalize_text(str(r.get("name") or ""))
                                ),
                                None,
                            )
                            if matched:
                                top = matched
                        elif any(k in norm for k in ("macio", "mola", "molas", "ensacada", "pocket")):
                            matched = next(
                                (
                                    r
                                    for r in results
                                    if "mola" in str((r.get("attributes") or {}).get("tecnologia") or "").lower()
                                    or "mola" in str(r.get("name") or "").lower()
                                ),
                                None,
                            )
                            if matched:
                                top = matched

                    name = top.get("name", "Produto")
                    attrs = top.get("attributes") or {}
                    medidas = attrs.get("medidas")
                    firmeza = attrs.get("firmeza")
                    idade_attr = attrs.get("idade")
                    modalidade_attr = attrs.get("modalidade")
                    sessoes_attr = attrs.get("sessões") or attrs.get("sessoes")
                    if not sessoes_attr and top.get("description") and "sessões" in str(top.get("description")).lower():
                        m_sess = re.search(r"(\d+\s*sess[õo]es[^.)]*)", str(top.get("description")), flags=re.IGNORECASE)
                        if m_sess:
                            sessoes_attr = m_sess.group(1).strip()
                    in_stock = top.get("in_stock", True)
                    formatted_card = top.get("formatted_card")
                    if in_stock and formatted_card and top.get("price_available"):
                        parts.append(str(formatted_card))
                        variants_list = [
                            v.get("name") for v in (top.get("variants") or []) if v.get("in_stock", True) and v.get("name")
                        ]
                        if variants_list:
                            parts.append(f"Também tem na opção: {', '.join(variants_list)}.")
                        if top.get("price_note"):
                            parts.append(f"Obs: {top['price_note']}")
                        continue
                    details = ", ".join(
                        filter(
                            None,
                            [
                                medidas,
                                f"firmeza {firmeza}" if firmeza else None,
                                f"faixa etária: {idade_attr}" if idade_attr else None,
                                modalidade_attr,
                                sessoes_attr,
                            ],
                        )
                    )
                    if in_stock:
                        header = f"O *{name}*" if "segmento: `mattress`" in sys_text else f"Temos o *{name}*"
                    else:
                        header = f"O *{name}*"
                    if details:
                        header += f" ({details})"
                    if top.get("price_available"):
                        price_fmt = top.get("price_formatted")
                        inst_fmt = top.get("installments_formatted")
                        cash_fmt = top.get("cash_price_formatted")
                        price_line = f"sai por *{price_fmt}*"
                        if inst_fmt:
                            if str(inst_fmt).lower().startswith("em até"):
                                price_line += f" ({inst_fmt})"
                            else:
                                price_line += f" em até {inst_fmt}"
                        if cash_fmt:
                            price_line += f" (ou {cash_fmt} à vista)"
                        if not in_stock:
                            parts.append(
                                f"{header} {price_line}, mas hoje esse modelo tá sem estoque pra pronta-entrega aqui na loja."
                            )
                        else:
                            fact_line = ""
                            if "segmento: `mattress`" in sys_text:
                                if "firme" in str(firmeza or "").lower() or "ortoped" in name.lower():
                                    fact_line = " Ele tem espuma firme pra coluna e 3 anos de garantia de fábrica."
                                elif "mola" in str(attrs.get("tecnologia") or "").lower():
                                    fact_line = " As molas ensacadas não balançam quando a outra pessoa se mexe e tem 3 anos de garantia de fábrica."
                            parts.append(f"{header} {price_line}.{fact_line}")
                        variants_list = [
                            v.get("name") for v in (top.get("variants") or []) if v.get("in_stock", True) and v.get("name")
                        ]
                        if variants_list:
                            parts.append(f"Também tem na opção: {', '.join(variants_list)}.")
                        if top.get("price_note"):
                            parts.append(f"Obs: {top['price_note']}")
                    else:
                        parts.append(
                            f"{header}. Esse modelo tem valor sob medida com nossa equipe."
                        )

            elif tool_name == "get_realtime_price" and p.get("status") == "ok":
                name = data.get("name", "Item")
                variant = data.get("variant")
                label = f"{name} ({variant})" if variant else name
                price_fmt = data.get("price_formatted")
                inst_fmt = data.get("installments_formatted")
                cash_fmt = data.get("cash_price_formatted")
                line = f"O *{label}* sai por *{price_fmt}*"
                if inst_fmt:
                    line += f" ({inst_fmt})"
                if cash_fmt:
                    line += f" ou {cash_fmt} à vista"
                if not data.get("in_stock", True):
                    line += " (hoje sem estoque pra pronta-entrega)"
                parts.append(f"{line}.")

            elif tool_name == "get_delivery_info" and p.get("status") == "ok":
                city = data.get("city", "sua cidade")
                neighborhood = data.get("neighborhood")
                fee_fmt = data.get("fee_formatted", "")
                lead_fmt = data.get("lead_time_formatted", "")
                notes = data.get("notes")
                store_ref = str(data.get("store_reference") or "").replace("[DEMO]", "").strip()
                if neighborhood:
                    deliv_line = f"🚚 Entregamos no *{neighborhood}* com frete *{fee_fmt}* e prazo de *{lead_fmt}*!"
                    if store_ref:
                        deliv_line += f" Se preferir testar de perto, nossa loja fica na {store_ref}."
                else:
                    deliv_line = (
                        f"🚚 Entrega em {city}: frete {fee_fmt}, prazo de {lead_fmt}."
                    )
                    if notes:
                        deliv_line += f" ({notes})"
                parts.append(deliv_line)

            elif tool_name == "get_delivery_info" and p.get("reason") == "outside_delivery_area":
                served = ", ".join(data.get("served_cities") or [])
                resolved = data.get("resolved_city") or "sua cidade"
                line = f"Hoje a nossa entrega padrão atende {served}, e {resolved} fica fora dessa rota."
                if data.get("pickup_available") and data.get("store_location"):
                    store_loc = str(data["store_location"]).replace("[DEMO]", "").strip()
                    line += f" Você pode retirar com a gente na {store_loc}."
                parts.append(line)
                closing_question = "Prefere retirar na loja ou quer que eu veja o frete especial pra você?"

            elif tool_name == "get_delivery_info" and p.get("reason") == "location_unresolved":
                closing_question = "Me diz a cidade ou o CEP pra eu confirmar o frete e o prazo?"

            elif tool_name == "get_business_info" and p.get("status") == "ok":
                content = str(data.get("content") or "").replace("[DEMO]", "").strip()
                if content:
                    parts.append(content)

            elif tool_name == "check_available_slots" and p.get("status") == "ok":
                service_name = (data.get("service") or {}).get("name", "atendimento")
                suggestions = data.get("suggestions") or []
                if len(suggestions) >= 2:
                    s1, s2 = suggestions[0]["label"], suggestions[1]["label"]
                    parts.append(
                        f"📅 Pra *{service_name}*, tenho esses 2 horários livres:\n"
                        f"1️⃣ {s1}\n"
                        f"2️⃣ {s2}\n"
                        f"Qual desses fica melhor pra você?"
                    )
                elif len(suggestions) == 1:
                    s1 = suggestions[0]["label"]
                    parts.append(
                        f"📅 Pra *{service_name}*, tenho livre {s1}. Posso confirmar pra você?"
                    )

            elif tool_name == "create_booking" and p.get("status") == "ok":
                service_name = data.get("service", "Atendimento")
                label = data.get("label", "")
                parts.append(
                    f"✅ Agendamento confirmado pra *{service_name}* em {label}! Te esperamos lá."
                )

        if asking_name_this_turn and not any(
            p.get("tool") in ("check_available_slots", "create_booking") for p in payloads
        ):
            parts.append("Antes de seguirmos, como posso te chamar?")
        elif closing_question:
            parts.append(closing_question)
        elif not parts:
            parts.append("Como posso te ajudar hoje?")
        elif len(parts) == 1 and greeting:
            parts.append("Como posso te ajudar hoje?")
        elif presented_featured_highlights:
            if "segmento: `psychology`" in sys_text:
                parts.append(
                    "O atendimento seria para adulto ou criança, e você busca psicoterapia ou avaliação neuropsicológica?"
                )
            elif "segmento: `pools`" in sys_text:
                parts.append(
                    "De qual cidade você fala e qual o espaço aproximado disponível no terreno?"
                )
            elif "segmento: `generic`" in sys_text:
                parts.append(
                    "Qual é o segmento da sua empresa e o principal objetivo comercial hoje?"
                )
            else:
                has_known_size = any(
                    s in norm or f"tamanho={s}" in sys_text
                    for s in ("solteiro", "casal", "queen", "king")
                )
                if has_known_size and not is_featured_fallback:
                    parts.append(
                        "Qual desses faz mais sentido pra você: o de molas ensacadas ou o ortopédico mais firme? "
                        "Se quiser, pode passar na loja da Av. Tavares Bastos, 1246F (Marambaia) pra testar."
                    )
                else:
                    parts.append(
                        "Qual medida você precisa (solteiro, casal, queen ou king) e prefere ele mais firme pra coluna "
                        "ou mais macio de molas ensacadas?"
                    )
        elif not any(p.get("tool") in ("check_available_slots", "create_booking") for p in payloads):
            any_out_of_stock = any(
                p.get("tool") == "search_catalog"
                and p.get("data", {}).get("results")
                and all(not r.get("in_stock", True) for r in p["data"]["results"])
                for p in payloads
            )
            only_location_info = (
                len(payloads) == 1
                and payloads[0].get("tool") == "get_business_info"
                and (payloads[0].get("data") or {}).get("info_type") == "location"
            )
            if any_out_of_stock:
                parts.append(
                    "Quer que eu veja a previsão de reposição com a fábrica ou prefere conhecer as opções a pronta-entrega no casal?"
                )
            elif only_location_info:
                parts.append("Quer dar uma passada lá pra conhecer de perto ou prefere que eu veja a entrega pro seu bairro?")
            elif "segmento: `psychology`" in sys_text:
                parts.append("Quer que eu veja os horários disponíveis pra gente agendar ou ficou alguma dúvida?")
            elif "segmento: `generic`" in sys_text:
                parts.append("Quer agendar uma reunião rápida de diagnóstico pra montarmos o plano ideal?")
            elif "segmento: `mattress`" in sys_text:
                has_location = ("cidade=" in sys_text or "bairro=" in sys_text or has_delivery_in_turn)
                if not has_location:
                    parts.append(
                        "Você mora em qual bairro? Aqui pra Belém e Região Metropolitana a entrega é grátis em 1 a 2 dias úteis, "
                        "ou se preferir pode dar um pulo na loja da Av. Tavares Bastos, 1246F (Marambaia) pra testar."
                    )
                else:
                    parts.append("Quer fechar esse com entrega grátis ou prefere passar na loja da Tavares Bastos pra testar?")
            else:
                parts.append("Quer agendar uma visita à loja pra conhecer de perto ou prefere já garantir o seu?")

        return AIMessage(content=sanitize_whatsapp_formatting("\n\n".join(parts)))


def is_openai_model(model_name: str) -> bool:
    """Retorna True para modelos servidos pela OpenAI API (GPT-6+, GPT-5, GPT-4, o1/o3/o4)."""
    return (model_name or "").strip().lower().startswith(("gpt-", "o1", "o3", "o4"))


def openai_supports_custom_temperature(model_name: str) -> bool:
    """Modelos GPT-5+, GPT-6+ e família o1/o3/o4 aceitam apenas a temperatura padrão (1) na API OpenAI."""
    low = (model_name or "").strip().lower()
    return not low.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


def is_gemini_thinking_model(model_name: str) -> bool:
    """Modelos Gemini 3+ e 4 suportam controle explícito de `thinking_level`."""
    low = (model_name or "").strip().lower().removeprefix("models/")
    return low.startswith(("gemini-3", "gemini-4"))


def _resolve_openai_reasoning_effort(model_name: str, level: str | None) -> str | None:
    """Mapeia `minimal`/`low`/`medium`/`high` para o valor aceito pela API OpenAI em modelos GPT-6+."""
    low_model = (model_name or "").strip().lower()
    if not low_model.startswith("gpt-6"):
        return None
    norm = (level or "low").strip().lower()
    if norm in ("minimal", "none"):
        return "none"
    if norm in ("low", "medium", "high", "xhigh"):
        return norm
    return "low"


def create_openai_chat_model(
    settings: Settings | None,
    model_name: str,
    *,
    reasoning_effort_override: str | None = None,
    max_output_tokens_override: int | None = None,
) -> BaseChatModel:
    """Instancia `ChatOpenAI` com controle de reasoning_effort e max_completion_tokens seguro."""
    try:
        from langchain_openai import ChatOpenAI  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ValueError(
            f"O modelo OpenAI '{model_name}' requer o pacote 'langchain-openai' instalado."
        ) from exc
    api_key = (
        settings.openai_api_key.get_secret_value()
        if settings is not None and settings.openai_api_key is not None
        else None
    )
    if not api_key:
        raise ValueError(f"OPENAI_API_KEY não configurada para usar o modelo '{model_name}'.")

    max_out = max_output_tokens_override or (settings.llm_max_output_tokens if settings is not None else 1024)
    base_kwargs: dict[str, Any] = {"model": model_name, "api_key": api_key}
    if openai_supports_custom_temperature(model_name):
        base_kwargs["temperature"] = 0.2

    opt_kwargs: dict[str, Any] = dict(base_kwargs)
    model_fields = getattr(ChatOpenAI, "model_fields", {}) or {}
    # Em GPT-5+/6+ e o-series, usar max_completion_tokens (alias suportado pelo langchain-openai moderno)
    if not openai_supports_custom_temperature(model_name):
        opt_kwargs["max_completion_tokens"] = max_out
    else:
        opt_kwargs["max_tokens"] = max_out

    raw_effort = reasoning_effort_override or (settings.llm_thinking_level if settings is not None else "low")
    effort = _resolve_openai_reasoning_effort(model_name, raw_effort)
    if effort is not None and "reasoning_effort" in model_fields:
        opt_kwargs["reasoning_effort"] = effort

    try:
        return ChatOpenAI(**opt_kwargs)
    except (TypeError, ValueError) as exc:
        logger.warning(
            "Fallback seguro ao instanciar ChatOpenAI(%s) sem parâmetros avançados (%s)",
            model_name,
            type(exc).__name__,
        )
        fallback_kwargs = dict(base_kwargs)
        if "max_tokens" in model_fields:
            fallback_kwargs["max_tokens"] = max_out
        try:
            return ChatOpenAI(**fallback_kwargs)
        except (TypeError, ValueError):
            return ChatOpenAI(**base_kwargs)


def _instantiate_gemini_chat(
    *,
    model_name: str,
    api_key: Any,
    temperature: float | None,
    max_output_tokens: int,
    thinking_level: str | None,
) -> BaseChatModel:
    """Instancia `ChatGoogleGenerativeAI` aplicando `max_output_tokens` e `thinking_level` com fallback seguro."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    low_model = model_name.strip().lower().removeprefix("models/")
    base_kwargs: dict[str, Any] = {
        "model": model_name,
        "google_api_key": api_key,
        "max_output_tokens": max_output_tokens,
    }
    # gemini-3.5-flash-lite usa sampling fixo; omitir temperature evita UserWarning no SDK
    if temperature is not None and low_model != "gemini-3.5-flash-lite":
        base_kwargs["temperature"] = temperature

    if not thinking_level or not is_gemini_thinking_model(model_name):
        return ChatGoogleGenerativeAI(**base_kwargs)

    fields = getattr(ChatGoogleGenerativeAI, "model_fields", {}) or {}
    candidates: list[dict[str, Any]] = []
    if "thinking_level" in fields:
        candidates.append({**base_kwargs, "thinking_level": thinking_level})
    if "thinking_config" in fields:
        candidates.append({**base_kwargs, "thinking_config": {"thinking_level": thinking_level}})
    if not candidates:
        candidates.append({**base_kwargs, "model_kwargs": {"thinking_config": {"thinking_level": thinking_level}}})

    for kw in candidates:
        try:
            return ChatGoogleGenerativeAI(**kw)
        except (TypeError, ValueError) as exc:
            logger.warning(
                "Parâmetro thinking_level='%s' rejeitado pelo SDK Gemini em '%s' (%s); tentando fallback.",
                thinking_level,
                model_name,
                type(exc).__name__,
            )
    return ChatGoogleGenerativeAI(**base_kwargs)


def create_gemini_chat_model(
    settings: Settings,
    model_name: str | None = None,
    *,
    thinking_level_override: str | None = None,
    max_output_tokens_override: int | None = None,
) -> BaseChatModel:
    """Instancia o LLM configurado (`ChatOpenAI` para modelos GPT/o-series ou `ChatGoogleGenerativeAI` para Gemini);
    caso não haja chave configurada, retorna `DeterministicSalesChatModel` com o `model_name` selecionado."""
    candidate = (model_name or "").strip()
    if not candidate or candidate == "default":
        candidate = (settings.gemini_model or "gemini-3.8-flash").strip()
    selected_model = candidate.removeprefix("models/")
    if is_openai_model(selected_model):
        if settings.openai_enabled:
            return create_openai_chat_model(
                settings,
                selected_model,
                reasoning_effort_override=thinking_level_override,
                max_output_tokens_override=max_output_tokens_override,
            )
        return DeterministicSalesChatModel(model_name=selected_model)
    if settings.gemini_enabled and settings.google_api_key is not None:
        max_out = max_output_tokens_override or settings.llm_max_output_tokens
        if thinking_level_override:
            eff_thinking = thinking_level_override
        elif selected_model.lower() == "gemini-3.5-flash-lite" and settings.llm_thinking_level in ("minimal", "low"):
            eff_thinking = "minimal"
        else:
            eff_thinking = settings.llm_thinking_level
        return _instantiate_gemini_chat(
            model_name=selected_model,
            api_key=settings.google_api_key.get_secret_value(),
            temperature=0.2,
            max_output_tokens=max_out,
            thinking_level=eff_thinking,
        )
    return DeterministicSalesChatModel(model_name=selected_model)


# --------------------------------------------------------------------------- #
# Implementação dos Nós do LangGraph
# --------------------------------------------------------------------------- #
def _extract_ai_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, str):
                chunks.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                chunks.append(str(part.get("text", "")))
        return "\n".join(chunks).strip()
    return str(content or "").strip()


def _trim_history_window(messages: list[BaseMessage], max_messages: int) -> list[BaseMessage]:
    """Recorta o histórico enviado ao LLM às últimas `max_messages` mensagens sem deixar `ToolMessage` órfão."""
    non_system = [m for m in messages if not isinstance(m, SystemMessage)]
    limit = max(1, int(max_messages or 14))
    if len(non_system) <= limit:
        trimmed = non_system
    else:
        trimmed = non_system[-limit:]
    # Remove ToolMessages órfãos no início (cujo AIMessage com tool_calls ficou fora da janela)
    while trimmed and isinstance(trimmed[0], ToolMessage):
        trimmed = trimmed[1:]
    # Se o primeiro item restante for um AIMessage só de tool_calls sem ToolMessage logo após, remove-o
    while (
        trimmed
        and isinstance(trimmed[0], AIMessage)
        and getattr(trimmed[0], "tool_calls", None)
        and (len(trimmed) < 2 or not isinstance(trimmed[1], ToolMessage))
    ):
        trimmed = trimmed[1:]
    return trimmed


def _compact_tool_payload(payload: Any) -> Any:
    """Remove chaves com valor `None`, strings vazias `""` ou listas/dicts vazios antes de serializar ToolMessage."""
    if isinstance(payload, dict):
        compacted: dict[str, Any] = {}
        for k, v in payload.items():
            if v is None or v == "" or v == []:
                continue
            cleaned = _compact_tool_payload(v)
            if cleaned is None or cleaned == "" or cleaned == [] or cleaned == {}:
                continue
            compacted[k] = cleaned
        return compacted
    if isinstance(payload, list):
        items = []
        for entry in payload:
            cleaned = _compact_tool_payload(entry)
            if cleaned is None or cleaned == "" or cleaned == [] or cleaned == {}:
                continue
            items.append(cleaned)
        return items
    return payload


_SCHEDULING_SIGNAL_KEYWORDS: tuple[str, ...] = (
    "agendar",
    "agendamento",
    "marcar",
    "horario",
    "horarios",
    "agenda",
    "visita",
    "visitar",
    "ir na loja",
    "passar na loja",
    "conhecer a loja",
    "consulta",
    "sessao",
    "avaliacao",
    "amanha",
    "hoje",
    "segunda",
    "terca",
    "quarta",
    "quinta",
    "sexta",
    "sabado",
    "reservar",
    "confirmo",
)


_SHORT_TIME_SIGNAL_RE = re.compile(
    r"\b(?:[01]?\d|2[0-3])\s*h(?:\s*[0-5]\d)?\b|\b(?:[01]?\d|2[0-3]):[0-5]\d\b",
    re.IGNORECASE,
)


def _has_scheduling_signal(user_text: str) -> bool:
    """Retorna True apenas se a mensagem do cliente contiver intenção ou referência a agendamento/visita/datas/horários."""
    if not user_text:
        return False
    if _ISO_SLOT_RE.search(user_text) or _ISO_DATE_RE.search(user_text) or _SHORT_TIME_SIGNAL_RE.search(user_text):
        return True
    norm = f" {normalize_text(user_text)} "
    return any(k in norm for k in _SCHEDULING_SIGNAL_KEYWORDS)


def _last_ai_offered_slots(messages: list[BaseMessage]) -> bool:
    """Detecta se a última mensagem da IA ofereceu opções de horários livres (para manter `create_booking` habilitado)."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            txt = normalize_text(_extract_ai_text(msg.content))
            if not txt:
                continue
            return any(
                k in txt
                for k in (
                    "horarios livres",
                    "horarios disponiveis",
                    "horario livre",
                    "qual fica melhor",
                    "qual horario",
                    "opcoes de horario",
                    "te receber com calma",
                )
            ) or bool(_SHORT_TIME_SIGNAL_RE.search(txt))
    return False


def _extract_last_user_text(state: AgentState) -> str:
    batch: MessageBatch | None = state.get("batch")
    if batch is not None:
        return batch.combined_text
    messages = state.get("messages") or []
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return _extract_ai_text(msg.content)
    return ""


def _text_asks_for_name(text: str | None) -> bool:
    if not text:
        return False
    txt = normalize_text(text)
    return any(
        k in txt
        for k in (
            "como posso te chamar",
            "qual e o seu nome",
            "qual o seu nome",
            "seu nome",
            "com quem eu falo",
        )
    )


def _last_ai_asked_for_name(messages: list[BaseMessage]) -> bool:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            return _text_asks_for_name(_extract_ai_text(msg.content))
    return False


class AgentNodes:
    """Agrupa os nós executáveis do `StateGraph` com suas dependências injetadas."""

    def __init__(
        self,
        *,
        store: TenantDataStore,
        catalog: CatalogService,
        calendar: CalendarService,
        handoff: HandoffService,
        pause_registry: AIPauseRegistry | None = None,
        crm_resolver: Callable[[TenantData], CRMConnector | None] | None = None,
        llm: BaseChatModel | None = None,
        settings: Settings | None = None,
        jev_guard: JEVGuard | None = None,
        check_crm_human_active: bool = False,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._store = store
        self._catalog = catalog
        self._calendar = calendar
        self._handoff = handoff
        self._pause = pause_registry
        self._crm_resolver = crm_resolver or (lambda _t: None)
        self._llm = llm or DeterministicSalesChatModel()
        self._settings = settings
        self._llm_cache: dict[str, BaseChatModel] = {}
        self._jev = jev_guard or JEVGuard()
        self._check_crm_human = check_crm_human_active
        self._clock = clock

    def _resolve_target_model_name(self, tenant: TenantData) -> str:
        """Resolve o modelo efetivo do turno: override do cliente ou padrão global em memória."""
        chosen = (tenant.tenant.llm_model or "").strip()
        if chosen and chosen != "default":
            return chosen
        if self._settings is not None and (self._settings.gemini_model or "").strip():
            global_model = self._settings.gemini_model.strip()
            if global_model and global_model != "default":
                return global_model
        return str(
            getattr(self._llm, "model_name", None)
            or getattr(self._llm, "model", None)
            or "gemini-3.8-flash"
        )

    def _build_runtime_model(self, model_name: str, base: BaseChatModel) -> BaseChatModel:
        """Instancia um LLM real já validado para `model_name` (sem depender de `model_copy` raso)."""
        if is_openai_model(model_name):
            return create_openai_chat_model(self._settings, model_name)

        if self._settings is not None and self._settings.gemini_enabled and self._settings.google_api_key is not None:
            return create_gemini_chat_model(self._settings, model_name=model_name)

        temp = getattr(base, "temperature", None)
        max_out = self._settings.llm_max_output_tokens if self._settings is not None else 1024
        thinking = self._settings.llm_thinking_level if self._settings is not None else "low"
        if model_name.strip().lower() == "gemini-3.5-flash-lite" and thinking in ("minimal", "low"):
            thinking = "minimal"
        return _instantiate_gemini_chat(
            model_name=model_name,
            api_key=getattr(base, "google_api_key", None),
            temperature=0.2 if temp is None else temp,
            max_output_tokens=max_out,
            thinking_level=thinking,
        )

    def _resolve_effective_llm(self, tenant: TenantData) -> tuple[BaseChatModel, str]:
        """Seleciona (e cacheia) a instância exata de LLM para atender o cliente no turno atual."""
        target_model = self._resolve_target_model_name(tenant)
        base = self._llm

        if isinstance(base, DeterministicSalesChatModel):
            return base.model_copy(update={"model_name": target_model}), target_model

        if getattr(base, "_llm_type", None) in ("chat-google-generative-ai", "openai-chat"):
            current = str(getattr(base, "model", None) or getattr(base, "model_name", None) or "").removeprefix("models/")
            target_norm = target_model.removeprefix("models/")
            if current == target_norm:
                return base, target_model
            cached = self._llm_cache.get(target_norm)
            if cached is not None:
                return cached, target_model
            created = self._build_runtime_model(target_norm, base)
            self._llm_cache[target_norm] = created
            return created, target_model

        return base, target_model

    # -------------------------------------------------------------- Nó 1: Triagem & Validação de Handoff
    async def node_triage(self, state: AgentState) -> dict[str, Any]:
        """Nó 1: Verifica se um atendente humano já assumiu (silêncio imediato) e classifica a intenção."""
        lead = state["lead"]
        tenant_id = state["tenant_id"]
        batch: MessageBatch | None = state.get("batch")

        tenant = self._store.get(tenant_id)
        if (
            (batch is not None and batch.is_sandbox)
            or lead.is_sandbox
            or str(lead.attributes.get("is_sandbox") or "").lower() in ("true", "1", "sim")
        ):
            lead.is_sandbox = True
            lead.attributes["is_sandbox"] = "true"

        paused_by_crm_assignee = lead.attributes.get("_paused_by_crm_assignee") == "true"

        # 1. Verifica pausa local no LeadProfile (exceto se pausado apenas por atribuição no CRM, que revalida abaixo)
        if (lead.ai_paused or lead.has_tag(StandardTag.HUMAN_HANDOFF)) and not paused_by_crm_assignee:
            logger.info("IA silenciada (lead.ai_paused) %s", lead.log_context())
            return {
                "silenced": True,
                "silence_reason": "lead_human_active",
                "current_stage": ConversationStage.SILENCED,
                "reply_text": None,
                "outgoing_message": None,
            }

        # 2. Verifica pausa distribuída no Redis (AIPauseRegistry)
        if self._pause is not None:
            try:
                if await self._pause.is_paused(tenant_id, lead.phone):
                    lead.mark_human_handoff()
                    lead.attributes.pop("_paused_by_crm_assignee", None)
                    logger.info("IA silenciada (AIPauseRegistry) %s", lead.log_context())
                    return {
                        "silenced": True,
                        "silence_reason": "redis_pause_active",
                        "current_stage": ConversationStage.SILENCED,
                        "reply_text": None,
                        "outgoing_message": None,
                    }
            except LoboError as exc:
                logger.warning("Falha ao consultar AIPauseRegistry (%s), prosseguindo com cautela", exc.message)

        # 3. Verifica no CRM (Chatwoot / GHL) se há atendente humano atribuído ou tag de handoff
        #    Funciona também em Sandbox quando `allow_crm_in_sandbox=True` está habilitado na conta de teste.
        try:
            crm = self._crm_resolver(tenant)
        except Exception:  # noqa: BLE001
            crm = None
        should_check_crm = bool(
            crm is not None
            and (self._check_crm_human or getattr(crm, "assignee_means_human", False) or paused_by_crm_assignee)
            and (not lead.is_sandbox or getattr(crm, "allow_crm_in_sandbox", False))
        )
        if should_check_crm:
            try:
                if await crm.is_human_active(lead):
                    lead.human_active = True
                    lead.attributes["_paused_by_crm_assignee"] = "true"
                    logger.info("IA silenciada (CRM human_active / assignee) %s", lead.log_context())
                    return {
                        "silenced": True,
                        "silence_reason": "crm_human_active",
                        "current_stage": ConversationStage.SILENCED,
                        "reply_text": None,
                        "outgoing_message": None,
                    }
                if paused_by_crm_assignee:
                    # Atendente desatribuiu a conversa no CRM -> IA retoma automaticamente
                    lead.human_active = False
                    lead.attributes.pop("_paused_by_crm_assignee", None)
                    logger.info("Atendente removido no CRM — IA retomada %s", lead.log_context())
            except Exception as exc:  # noqa: BLE001
                logger.warning("Não foi possível consultar is_human_active no CRM: %s", type(exc).__name__)
                if paused_by_crm_assignee:
                    return {
                        "silenced": True,
                        "silence_reason": "crm_human_active",
                        "current_stage": ConversationStage.SILENCED,
                        "reply_text": None,
                        "outgoing_message": None,
                    }
        elif paused_by_crm_assignee:
            lead.human_active = False
            lead.attributes.pop("_paused_by_crm_assignee", None)

        # 4. Atualiza metadados do lead a partir do lote e identifica Lead Novo vs. Lead Recorrente
        if lead.status is LeadStatus.NURTURING:
            lead.status = LeadStatus.IN_PROGRESS
            lead.tags = [t for t in lead.tags if t != StandardTag.NURTURING.value]
            for fu_k in ("followup_count", "last_followup_at", "last_followup_strategy", "followup_cancelled"):
                lead.attributes.pop(fu_k, None)

        was_returning = (
            lead.status is not LeadStatus.NEW
            or bool(lead.tags)
            or any(isinstance(m, AIMessage) for m in (state.get("messages") or []))
        )
        lead.attributes["returning_contact"] = "sim" if was_returning else "nao"
        lead.attributes.setdefault("name_ask_count", "0")
        lead.touch()
        if lead.status is LeadStatus.NEW:
            lead.status = LeadStatus.IN_PROGRESS

        # Garante que nomes previamente salvos não sejam abreviações/emojis/frases do WhatsApp
        if lead.name and lead.attributes.get("name_confirmed") != "sim":
            lead.name = validate_human_name(lead.name)

        if batch is not None:
            if batch.contact_name:
                lead.attributes["whatsapp_push_name"] = batch.contact_name
                if not lead.name:
                    clean_contact_name = validate_human_name(batch.contact_name)
                    if clean_contact_name:
                        lead.name = clean_contact_name
            for m in batch.messages:
                ad_meta = m.ad_metadata or m.ad_referral
                if ad_meta:
                    if not lead.source:
                        lead.source = "meta_ads"
                    lead.attributes["origem_anuncio"] = "meta_ads"
                    lead.attributes.setdefault(
                        "ctwa_source",
                        str(ad_meta.get("ad_id") or ad_meta.get("sourceId") or "meta_ads"),
                    )
                    if ad_meta.get("ad_title") and "_ad_title" not in lead.attributes:
                        lead.attributes["_ad_title"] = str(ad_meta["ad_title"])[:160]

        user_text = _extract_last_user_text(state)
        all_msgs = list(state.get("messages") or [])
        prior_messages = (
            all_msgs[:-1]
            if all_msgs and isinstance(all_msgs[-1], HumanMessage) and _extract_ai_text(all_msgs[-1].content) == user_text
            else all_msgs
        )
        neighborhoods = tenant.delivery.neighborhoods
        known_cities = [c for z in tenant.delivery.zones for c in z.cities]
        try:
            name_ask_count = int(lead.attributes.get("name_ask_count") or 0)
        except (TypeError, ValueError):
            name_ask_count = 0

        asked_recently = _last_ai_asked_for_name(prior_messages)
        asked_for_name_flag = asked_recently
        if not asked_for_name_flag and not lead.name and name_ask_count >= 1:
            preview_attrs = extract_lead_attributes(
                user_text,
                segment=tenant.tenant.segment,
                neighborhoods=neighborhoods,
                known_cities=known_cities,
            )
            if (
                not preview_attrs
                and "?" not in user_text
                and 1 <= len(user_text.split()) <= 3
                and not _has_scheduling_signal(user_text)
            ):
                asked_for_name_flag = True

        spoken_name = extract_spoken_name(user_text, asked_for_name=asked_for_name_flag)
        if spoken_name:
            lead.name = spoken_name
            lead.attributes["name_confirmed"] = "sim"

        recent_conversation: list[dict[str, str]] = []
        for m in prior_messages[-8:]:
            content_str = _extract_ai_text(getattr(m, "content", ""))
            if not content_str:
                continue
            if isinstance(m, HumanMessage):
                recent_conversation.append({"from": "lead", "text": content_str[:400]})
            elif isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
                recent_conversation.append({"from": "agent", "text": content_str[:400]})

        decision = await self._jev.analyze_async(
            user_text,
            segment=tenant.tenant.segment,
            neighborhoods=neighborhoods,
            known_cities=known_cities,
            lead_name_known=bool(lead.name),
            name_ask_count=name_ask_count,
            sales_intensity=effective_sales_intensity(tenant.tenant),
            recent_conversation=recent_conversation,
            known_attributes=lead.attributes,
            has_prior_ai_turns=any(isinstance(m, AIMessage) for m in prior_messages),
        )
        lead.attributes["_jev_temperature"] = f"{decision.temperature:.1f}"
        lead.attributes["_jev_sentiment"] = decision.sentiment
        lead.attributes["_jev_conduct"] = decision.conduct_mode
        lead.attributes["_jev_source"] = decision.source

        if decision.extracted_attributes:
            lead.attributes.update(decision.extracted_attributes)
            if decision.extracted_attributes.get("origem_anuncio") == "meta_ads" and not lead.source:
                lead.source = "meta_ads"

        updates: dict[str, Any] = {
            "lead": lead,
            "silenced": False,
            "intent": decision.intent,
            "jev_decision": decision.model_dump(mode="json"),
        }

        if decision.immediate_handoff and decision.handoff_reason is not None:
            if decision.handoff_reason is HandoffReason.CLINICAL_EMERGENCY:
                suggested_act = "Contato imediato de crise."
            elif decision.handoff_reason is HandoffReason.QUALIFIED_CLOSER_READY:
                suggested_act = "Assumir fechamento comercial imediato (confirmar pagamento e concluir pedido)."
            else:
                suggested_act = "Assumir atendimento no WhatsApp."
            updates.update(
                {
                    "current_stage": ConversationStage.HANDOFF,
                    "human_handoff_requested": True,
                    "handoff_reason": decision.handoff_reason.value,
                    "handoff_summary": f"{decision.summary} Mensagem do cliente: {user_text[:400]}",
                    "handoff_suggested_action": suggested_act,
                }
            )
        else:
            updates["current_stage"] = decision.stage

        return updates

    # -------------------------------------------------------------- Nós 2a/2b/2c: Raciocínio Comercial & Tool Calling
    async def node_discovery(self, state: AgentState) -> dict[str, Any]:
        """Nó de Descoberta & Necessidade (ARCHITECTURE.md §4.2)."""
        return await self._run_commercial_stage(state, stage=ConversationStage.DISCOVERY)

    async def node_offer_catalog(self, state: AgentState) -> dict[str, Any]:
        """Nó de Apresentação de Catálogo, Preço & Entrega (ARCHITECTURE.md §4.3)."""
        return await self._run_commercial_stage(state, stage=ConversationStage.OFFER_CATALOG)

    async def node_booking_conversion(self, state: AgentState) -> dict[str, Any]:
        """Nó de Agendamento & Conversão (ARCHITECTURE.md §4.4)."""
        return await self._run_commercial_stage(state, stage=ConversationStage.BOOKING)

    async def _run_commercial_stage(
        self,
        state: AgentState,
        *,
        stage: ConversationStage,
    ) -> dict[str, Any]:
        tenant_id = state["tenant_id"]
        lead = state["lead"]
        tenant = self._store.get(tenant_id)
        user_text = _extract_last_user_text(state)

        recorded_results: list[ToolResult] = []
        history = list(state.get("messages") or [])
        prior_history = history[:-1] if history and isinstance(history[-1], HumanMessage) else history
        allow_calendar_tools = (
            stage == ConversationStage.BOOKING
            or _has_scheduling_signal(user_text)
            or _last_ai_offered_slots(prior_history)
        )
        bound_tools = build_tenant_tools(
            tenant_id=tenant_id,
            lead=lead,
            catalog=self._catalog,
            calendar=self._calendar,
            handoff=self._handoff,
            recorded_results=recorded_results,
            include_calendar_tools=allow_calendar_tools,
            user_text=user_text,
        )
        tools_by_name = {t.name: t for t in bound_tools}

        effective_llm, active_model_name = self._resolve_effective_llm(tenant)
        lead.attributes["llm_model"] = str(active_model_name)

        system_prompt = build_system_prompt(
            tenant,
            lead,
            stage=stage,
            now=self._clock(),
            history=prior_history,
            effective_model=active_model_name,
            jev_decision=state.get("jev_decision"),
        )
        if not history or not isinstance(history[-1], HumanMessage):
            if user_text:
                history.append(HumanMessage(content=user_text))

        history_window = self._settings.llm_history_window if self._settings is not None else 14
        working_messages: list[BaseMessage] = [
            SystemMessage(content=system_prompt),
            *_trim_history_window(history, history_window),
        ]
        new_messages: list[BaseMessage] = []

        from src.core.usage import build_turn_usage_summary, extract_llm_usage

        usd_to_brl = self._settings.usd_to_brl_rate if self._settings is not None else 5.80
        usage_acc = {
            "llm_calls": 0,
            "input_tokens": 0,
            "cached_tokens": 0,
            "output_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
        }

        def _record_ai_usage(resp_msg: Any) -> None:
            usage_acc["llm_calls"] += 1
            delta = extract_llm_usage(resp_msg)
            for k in ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens", "total_tokens"):
                usage_acc[k] += delta[k]

        def _build_usage() -> dict[str, Any]:
            model_key = "deterministic" if isinstance(effective_llm, DeterministicSalesChatModel) else active_model_name
            return build_turn_usage_summary(
                model=model_key,
                llm_calls=usage_acc["llm_calls"],
                input_tokens=usage_acc["input_tokens"],
                cached_tokens=usage_acc["cached_tokens"],
                output_tokens=usage_acc["output_tokens"],
                reasoning_tokens=usage_acc["reasoning_tokens"],
                total_tokens=usage_acc["total_tokens"],
                usd_to_brl_rate=usd_to_brl,
            )

        logger.info("Turno comercial tenant=%s stage=%s model=%s", tenant_id, stage.value, active_model_name)
        model_with_tools = effective_llm.bind_tools(bound_tools)
        iterations = 0
        final_ai_text = ""

        try:
            while iterations < MAX_TOOL_ITERATIONS:
                iterations += 1
                ai_response = await model_with_tools.ainvoke(working_messages)
                _record_ai_usage(ai_response)
                if not isinstance(ai_response, AIMessage):
                    ai_response = AIMessage(content=_extract_ai_text( getattr(ai_response, "content", ai_response) ))

                working_messages.append(ai_response)
                new_messages.append(ai_response)

                tool_calls = getattr(ai_response, "tool_calls", None) or []
                if not tool_calls:
                    final_ai_text = sanitize_whatsapp_formatting(_extract_ai_text(ai_response.content))
                    break

                for tc in tool_calls:
                    tc_name = tc.get("name", "")
                    tc_args = tc.get("args") or {}
                    tc_id = tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"
                    tool_obj = tools_by_name.get(tc_name)
                    if tool_obj is None:
                        err_result = ToolResult.invalid(tc_name or "unknown", tenant_id, "ferramenta desconhecida")
                        recorded_results.append(err_result)
                        payload = err_result.to_llm_payload()
                    else:
                        try:
                            payload = await tool_obj.ainvoke(tc_args)
                        except Exception as exc:  # noqa: BLE001
                            logger.warning("Erro ao invocar tool %s: %s", tc_name, type(exc).__name__)
                            err_result = ToolResult.invalid(tc_name, tenant_id, f"argumentos inválidos: {exc}")
                            recorded_results.append(err_result)
                            payload = err_result.to_llm_payload()

                    compact_payload = _compact_tool_payload(payload)
                    tool_msg = ToolMessage(
                        content=json.dumps(compact_payload, ensure_ascii=False),
                        tool_call_id=tc_id,
                        name=tc_name,
                    )
                    working_messages.append(tool_msg)
                    new_messages.append(tool_msg)

        except Exception as exc:  # noqa: BLE001 - REGRA INVIOLÁVEL 4 (FALLBACK SEGURO)
            logger.error(
                "Falha no modelo de IA (%s) %s — acionando fallback seguro para humano",
                type(exc).__name__,
                lead.log_context(),
            )
            return {
                "lead": lead,
                "current_stage": ConversationStage.HANDOFF,
                "executed_tools": recorded_results,
                "tool_iterations": iterations,
                "human_handoff_requested": True,
                "handoff_reason": HandoffReason.TECHNICAL_FAILURE.value,
                "handoff_summary": f"Falha técnica ao consultar LLM ({type(exc).__name__}). Última mensagem: {user_text[:300]}",
                "handoff_suggested_action": "Retomar atendimento humano imediatamente.",
                "reply_text": None,
                "token_usage": _build_usage(),
            }

        # Qualificação automática do lead quando catálogo/preço foi consultado com sucesso
        if any(r.ok and r.tool in ("search_catalog", "get_realtime_price") for r in recorded_results):
            if lead.status is LeadStatus.IN_PROGRESS:
                lead.status = LeadStatus.QUALIFIED
            lead.add_tag(StandardTag.QUALIFIED)

        # Se houve tentativa de handoff prematuro bloqueada e o modelo insistiu em texto de escalação/vazio,
        # sintetiza resposta consultiva a partir dos resultados reais do catálogo.
        if lead.attributes.pop("_premature_handoff_blocked", None) == "sim":
            lower_reply = (final_ai_text or "").lower()
            if not final_ai_text or any(
                esc in lower_reply
                for esc in ("coordenação clínica", "coordenacao clinica", "gerente comercial", "já te retorno", "ja te retorno")
            ):
                synth_tool_msgs = [
                    ToolMessage(
                        content=json.dumps(r.to_llm_payload(), ensure_ascii=False),
                        tool_call_id=f"synth_{i}",
                        name=r.tool,
                    )
                    for i, r in enumerate(recorded_results)
                    if r.tool in ("search_catalog", "get_realtime_price") and r.ok
                ]
                if synth_tool_msgs:
                    synth_ai = DeterministicSalesChatModel()._synthesize_from_tools(
                        user_text,
                        system_prompt,
                        synth_tool_msgs,
                    )
                    final_ai_text = sanitize_whatsapp_formatting(_extract_ai_text(synth_ai.content))

        # Verifica se `trigger_human_handoff` já foi executada pelo modelo (e não bloqueada/inválida)
        handoff_tool_result = next(
            (r for r in recorded_results if r.tool == "trigger_human_handoff" and r.ok and r.requires_human),
            None,
        )
        if handoff_tool_result is not None:
            cust_msg = (handoff_tool_result.data or {}).get("customer_message")
            return {
                "lead": lead,
                "messages": new_messages,
                "current_stage": ConversationStage.HANDOFF,
                "executed_tools": recorded_results,
                "tool_iterations": iterations,
                "human_handoff_requested": True,
                "handoff_reason": handoff_tool_result.reason or HandoffReason.OTHER.value,
                "handoff_completed": True,
                "reply_text": final_ai_text or cust_msg,
                "token_usage": _build_usage(),
            }

        # Verifica se alguma ferramenta exigiu humano (`requires_human=True`) e o LLM não transferiu
        unresolved_human = self._find_unresolved_human_requirement(recorded_results)
        if unresolved_human is not None:
            reason_code = self._map_tool_reason_to_handoff(unresolved_human)
            return {
                "lead": lead,
                "messages": new_messages,
                "current_stage": ConversationStage.HANDOFF,
                "executed_tools": recorded_results,
                "tool_iterations": iterations,
                "human_handoff_requested": True,
                "handoff_reason": reason_code.value,
                "handoff_summary": (
                    f"Ferramenta `{unresolved_human.tool}` sinalizou necessidade de validação humana "
                    f"(motivo: {unresolved_human.reason}). Mensagem do lead: {user_text[:300]}"
                ),
                "handoff_suggested_action": "Confirmar informação/preço e responder ao cliente.",
                "reply_text": None,
                "token_usage": _build_usage(),
            }

        # Guardrail Pós-LLM: bloqueia qualquer preço (`R$ ...`) que não tenha saído das tools!
        # Inclui preços já autorizados em turnos anteriores da mesma conversa para nunca punir escolha pós-oferta.
        all_tools = [*(state.get("executed_tools") or []), *recorded_results]
        session_prices = record_session_authorized_prices(
            lead,
            all_tools,
            now_iso=self._clock().isoformat(),
        )
        prices_ok, unbacked = verify_no_unbacked_prices(
            final_ai_text,
            all_tools,
            session_authorized_prices=session_prices,
        )
        if not prices_ok:
            # Auto-recuperação: se o modelo esqueceu de chamar get_delivery_info / search_catalog
            # ou alucinou uma taxa (ex.: frete R$ 40,00 quando o frete oficial é Grátis),
            # executa a tool determinística faltante com o contexto completo do lead e dá 1 chance de autocorreção.
            loc_target = lead.attributes.get("bairro") or lead.attributes.get("cidade")
            if (
                loc_target
                and not any(r.tool == "get_delivery_info" for r in recorded_results)
                and "get_delivery_info" in tools_by_name
            ):
                try:
                    await tools_by_name["get_delivery_info"].ainvoke({"city": str(loc_target)})
                except Exception:  # noqa: BLE001
                    pass
            if (
                not any(r.tool in ("search_catalog", "get_realtime_price") for r in recorded_results)
                and "search_catalog" in tools_by_name
            ):
                try:
                    ctx_kw = _build_context_keywords_from_lead(lead)
                    recovery_query = " ".join(filter(None, [*ctx_kw, user_text])).strip() or user_text
                    await tools_by_name["search_catalog"].ainvoke(
                        {"query": recovery_query, "keywords": ctx_kw}
                    )
                except Exception:  # noqa: BLE001
                    pass

            all_tools = [*(state.get("executed_tools") or []), *recorded_results]
            session_prices = record_session_authorized_prices(
                lead,
                all_tools,
                now_iso=self._clock().isoformat(),
            )
            prices_ok, unbacked = verify_no_unbacked_prices(
                final_ai_text,
                all_tools,
                session_authorized_prices=session_prices,
            )

            if not prices_ok and new_messages and isinstance(new_messages[-1], AIMessage):
                # Remove o rascunho com preço não validado e solicita reescrita estrita ao modelo
                new_messages.pop()
                if working_messages and isinstance(working_messages[-1], AIMessage):
                    working_messages.pop()
                verified_payloads = [r.to_llm_payload() for r in all_tools if r.ok]
                correction_instruction = (
                    f"[CORREÇÃO OBRIGATÓRIA DO SISTEMA]: Sua resposta anterior citou valor(es) monetário(s) "
                    f"não validado(s) pelas ferramentas ({', '.join(unbacked)}). Isso é proibido. "
                    f"Dados oficiais validados pelas ferramentas: {json.dumps(verified_payloads, ensure_ascii=False)}. "
                    f"Reescreva a resposta para o cliente usando EXCLUSIVAMENTE valores literais presentes nas "
                    f"ferramentas (se o frete for Grátis / fee=0, diga que o frete é Grátis, sem citar valores em R$)."
                )
                try:
                    retry_resp = await effective_llm.ainvoke(
                        [*working_messages, HumanMessage(content=correction_instruction)]
                    )
                    _record_ai_usage(retry_resp)
                    retry_text = sanitize_whatsapp_formatting(
                        _extract_ai_text(getattr(retry_resp, "content", retry_resp))
                    )
                    retry_ok, retry_unbacked = verify_no_unbacked_prices(
                        retry_text,
                        all_tools,
                        session_authorized_prices=session_prices,
                    )
                    if retry_ok and retry_text:
                        final_ai_text = retry_text
                        prices_ok = True
                        unbacked = []
                        new_messages.append(AIMessage(content=final_ai_text))
                    else:
                        unbacked = retry_unbacked or unbacked
                except Exception:  # noqa: BLE001
                    pass

        if not prices_ok:
            logger.error(
                "Guardrail anti-alucinação bloqueou preços não validados %s %s",
                unbacked,
                lead.log_context(),
            )
            return {
                "lead": lead,
                "messages": new_messages,
                "current_stage": ConversationStage.HANDOFF,
                "executed_tools": recorded_results,
                "tool_iterations": iterations,
                "human_handoff_requested": True,
                "handoff_reason": HandoffReason.PRICE_UNAVAILABLE.value,
                "handoff_summary": (
                    f"Guardrail bloqueou valor monetário não validado pela ferramenta ({', '.join(unbacked)}). "
                    f"Pedido do cliente: {user_text[:300]}"
                ),
                "handoff_suggested_action": "Informar o orçamento oficial validado ao cliente.",
                "reply_text": None,
                "token_usage": _build_usage(),
            }

        # Contabiliza pergunta pelo nome (Fluxo Nome Primeiro / Anti-Perseguição)
        if not lead.name and final_ai_text and _text_asks_for_name(final_ai_text):
            try:
                prev_asks = int(lead.attributes.get("name_ask_count") or 0)
            except (TypeError, ValueError):
                prev_asks = 0
            lead.attributes["name_ask_count"] = str(prev_asks + 1)

        # Detecta encerramento/desqualificação ou rejeição explícita (Perdido) e cancela o Follow-up
        jev_conduct = (state.get("jev_decision") or {}).get("conduct_mode")
        closure_status = self._detect_conversation_closure(user_text, final_ai_text)
        is_closing = jev_conduct == "graceful_discard_lost" or closure_status is not None
        if is_closing:
            target_status = closure_status or LeadStatus.CLOSED_LOST
            lead.status = target_status
            lead.add_tag(StandardTag.LOST)
            lead.add_tag(StandardTag.NO_FOLLOWUP)
            lead.attributes["followup_cancelled"] = "true"
            lead.attributes["followup_cancelled_reason"] = target_status.value
            lead.attributes["followup_cancelled_at"] = self._clock().isoformat()
            for fu_k in ("followup_count", "last_followup_at", "last_followup_strategy"):
                lead.attributes.pop(fu_k, None)
        else:
            stop_reason, stop_status = self._detect_followup_stop_reason(user_text, final_ai_text, lead)
            if stop_reason:
                if stop_status is LeadStatus.VISIT_SCHEDULED:
                    lead.status = LeadStatus.VISIT_SCHEDULED
                    lead.add_tag(StandardTag.VISIT_SCHEDULED)
                lead.add_tag(StandardTag.NO_FOLLOWUP)
                lead.attributes["followup_cancelled"] = "true"
                lead.attributes["followup_cancelled_reason"] = stop_reason
                lead.attributes["followup_cancelled_at"] = self._clock().isoformat()
                for fu_k in ("followup_count", "last_followup_at", "last_followup_strategy"):
                    lead.attributes.pop(fu_k, None)

        if final_ai_text and recorded_results:
            final_ai_text = _enforce_formatted_cards(final_ai_text, recorded_results)

        media_plan = None if is_closing else _build_turn_media_plan(lead, recorded_results, final_ai_text)

        return {
            "lead": lead,
            "messages": new_messages,
            "current_stage": stage,
            "executed_tools": recorded_results,
            "tool_iterations": iterations,
            "human_handoff_requested": False,
            "reply_text": final_ai_text,
            "outgoing_media_plan": media_plan,
            "token_usage": _build_usage(),
        }

    # -------------------------------------------------------------- Nó 3: Handoff Humano
    async def node_handoff(self, state: AgentState) -> dict[str, Any]:
        """Nó de Transferência Humana: garante nota privada no CRM, pausa no Redis e mensagem segura."""
        lead = state["lead"]
        reason_raw = state.get("handoff_reason") or HandoffReason.OTHER.value
        try:
            reason = HandoffReason(reason_raw)
        except ValueError:
            reason = HandoffReason.OTHER

        new_tools: list[ToolResult] = []
        customer_msg: str | None = None

        if not state.get("handoff_completed"):
            user_text = _extract_last_user_text(state)
            summary = state.get("handoff_summary") or f"Atendimento transferido para humano. Última mensagem: {user_text[:400]}"
            suggested = state.get("handoff_suggested_action") or "Assumir conversa com o cliente."
            res = await self._handoff.trigger_human_handoff(
                lead,
                reason=reason,
                conversation_summary=summary,
                suggested_action=suggested,
            )
            new_tools.append(res)
            customer_msg = (res.data or {}).get("customer_message")
        else:
            existing_handoff = next(
                (r for r in reversed(state.get("executed_tools") or []) if r.tool == "trigger_human_handoff"),
                None,
            )
            if existing_handoff and isinstance(existing_handoff.data, dict):
                customer_msg = existing_handoff.data.get("customer_message")

        # Em emergência clínica ou falha técnica, a mensagem determinística homologada é obrigatória
        segment = Segment.GENERIC
        try:
            segment = self._store.get(state["tenant_id"]).tenant.segment
        except Exception:  # noqa: BLE001
            pass

        if reason is HandoffReason.CLINICAL_EMERGENCY:
            final_text = EMERGENCY_MESSAGE
        elif reason in (HandoffReason.TECHNICAL_FAILURE, HandoffReason.PRICE_UNAVAILABLE):
            final_text = customer_msg or self._handoff.customer_message(reason, segment)
        else:
            final_text = state.get("reply_text") or customer_msg or self._handoff.customer_message(reason, segment)

        existing_msgs = state.get("messages") or []
        handoff_msgs: list[BaseMessage] = []
        if final_text and (not existing_msgs or not isinstance(existing_msgs[-1], AIMessage)):
            handoff_msgs.append(AIMessage(content=final_text))

        return {
            "lead": lead,
            "messages": handoff_msgs,
            "current_stage": ConversationStage.HANDOFF,
            "executed_tools": new_tools,
            "human_handoff_requested": True,
            "handoff_reason": reason.value,
            "handoff_completed": True,
            "reply_text": final_text,
        }

    # -------------------------------------------------------------- Nó 4: Despacho da Resposta
    async def node_dispatch(self, state: AgentState) -> dict[str, Any]:
        """Nó de Despacho: empacota `reply_text` em um `OutgoingMessage` tipado."""
        if state.get("silenced") or not (state.get("reply_text") or "").strip():
            return {"outgoing_message": None}

        reply_text = sanitize_whatsapp_formatting(str(state["reply_text"]).strip())
        turn_id = state.get("turn_id")
        batch: MessageBatch | None = state.get("batch")
        lead = state["lead"]

        if batch is not None:
            outgoing = OutgoingMessage.text_reply(batch, reply_text, turn_id=turn_id)
        else:
            tenant = self._store.get(state["tenant_id"])
            outgoing = OutgoingMessage(
                tenant_id=state["tenant_id"],
                provider=tenant.tenant.whatsapp_provider or Provider.SIMULATOR,
                session_id=state.get("session_id") or "default",
                contact_phone=lead.phone,
                text=reply_text,
                turn_id=turn_id,
            )

        return {"outgoing_message": outgoing, "outgoing_media_plan": state.get("outgoing_media_plan")}

    # -------------------------------------------------------------- Helpers
    @staticmethod
    def _detect_conversation_closure(user_text: str, ai_text: str | None) -> LeadStatus | None:
        norm_u = f" {normalize_text(user_text or '')} "
        norm_a = f" {normalize_text(ai_text or '')} "
        if any(
            p in norm_a
            for p in (
                "torco para que consiga",
                "torco muito para que",
                "torco para que voce encontre",
                "um abraco carinhoso",
                "nao contamos com essa outra especialidade",
                "estaremos de portas abertas",
            )
        ) or any(
            p in norm_u
            for p in (
                "so atendo pela unimed",
                "so posso pela unimed",
                "so pela unimed",
                "so pelo plano",
                "so pelo convenio",
                "queria direto pela unimed",
                "vou procurar pela unimed",
                "vou ver pela unimed",
                "vou procurar pelo plano",
                "vou ver pelo convenio",
                "preciso pela unimed",
                "nao posso particular",
            )
        ):
            return LeadStatus.CLOSED_NOT_FIT
        if any(
            p in norm_u
            for p in (
                "nao tenho mais interesse",
                "nao quero mais",
                "ja fechei com outro",
                "pode encerrar",
            )
        ) or "vou encerrar nosso atendimento por aqui" in norm_a:
            return LeadStatus.CLOSED_LOST
        return None

    @staticmethod
    def _detect_followup_stop_reason(
        user_text: str,
        ai_text: str | None,
        lead: LeadProfile,
    ) -> tuple[str | None, LeadStatus | None]:
        """Detecta desfecho conclusivo (visita confirmada, despedida cordial ou retorno futuro) para cessar follow-up."""
        norm_u = f" {normalize_text(user_text or '')} "
        norm_a = f" {normalize_text(ai_text or '')} "

        if lead.status is LeadStatus.VISIT_SCHEDULED or lead.has_tag(StandardTag.VISIT_SCHEDULED):
            return "visit_scheduled", LeadStatus.VISIT_SCHEDULED

        if any(
            p in norm_a
            for p in (
                "deixei seu nome e o horario",
                "horario anotado",
                "anotados aqui pra confirmar",
                "visita confirmada",
                "visita agendada",
                "horario confirmado",
                "horario reservado",
                "ta marcado",
                "esta marcado",
                "agendamento confirmado",
                "te espero amanha",
                "te esperamos amanha",
            )
        ):
            return "visit_scheduled", LeadStatus.VISIT_SCHEDULED

        # Cliente informou retorno futuro / adiamento explícito
        if any(
            p in norm_u
            for p in (
                "mes que vem",
                "proximo mes",
                "retornar mes que vem",
                "volto mes que vem",
                "so no final do mes",
                "depois eu te chamo",
                "depois eu chamo",
                "quando decidir eu chamo",
                "quando decidir te chamo",
                "mais pra frente eu chamo",
                "vou deixar pra depois",
                "deixar mais pra frente",
                "ano que vem",
                "semana que vem eu te chamo",
            )
        ):
            return "deferred_by_lead", None

        # Encerramento cordial positivo (lead agradeceu / encerrou e IA se despediu sem deixar pergunta aberta)
        user_wrapped_up = any(
            p in norm_u
            for p in (
                "so isso",
                "era so isso",
                "nao nao",
                "nao obrigado",
                "nao obrigada",
                "obrigado ate",
                "obrigada ate",
                "valeu ate",
                "ate amanha",
                "tudo certo obrigado",
                "tudo certo obrigada",
                "ta otimo obrigado",
                "ta otimo obrigada",
            )
        )
        ai_farewell = any(
            p in norm_a
            for p in (
                "por nada",
                "disponha",
                "ate amanha",
                "ate la",
                "e so chamar",
                "pode chamar aqui",
                "te espero",
                "estamos por aqui",
            )
        )
        if user_wrapped_up and ai_farewell and "?" not in (ai_text or ""):
            return "conversation_concluded", None

        return None, None

    @staticmethod
    def _find_unresolved_human_requirement(results: list[ToolResult]) -> ToolResult | None:
        for res in results:
            if not res.requires_human:
                continue
            if res.tool == "search_catalog":
                # Se uma busca falhou mas outra busca no mesmo turno encontrou itens com preço, não precisa handoff
                if any(r.tool == "search_catalog" and r.ok for r in results):
                    continue
            return res
        for res in results:
            if res.tool == "search_catalog" and res.ok and isinstance(res.data, dict):
                items = res.data.get("results") or []
                if items and all(not item.get("price_available", True) for item in items):
                    return ToolResult.needs_human(
                        "search_catalog",
                        res.tenant_id,
                        ToolStatus.UNAVAILABLE,
                        "price_on_request",
                    )
        return None

    @staticmethod
    def _map_tool_reason_to_handoff(res: ToolResult) -> HandoffReason:
        reason = (res.reason or "").lower()
        if "price" in reason or res.tool == "get_realtime_price":
            return HandoffReason.PRICE_UNAVAILABLE
        if "unexpected" in reason or "tool_failure" in reason or res.status is ToolStatus.ERROR:
            return HandoffReason.TECHNICAL_FAILURE
        return HandoffReason.UNKNOWN_ANSWER


def _enforce_formatted_cards(
    final_ai_text: str | None,
    executed_tools: list[ToolResult],
) -> str | None:
    """Preserva o padrão visual de card (`formatted_card`) caso o LLM degrade itens em estoque para prosa simples."""
    if not final_ai_text or not executed_tools or "r$" not in final_ai_text.lower():
        return final_ai_text

    candidates_by_norm: dict[str, dict[str, Any]] = {}
    for res in executed_tools:
        if not res.ok or not isinstance(res.data, dict):
            continue
        if res.tool == "get_realtime_price":
            if (
                res.data.get("in_stock", True)
                and res.data.get("price_available", True)
                and res.data.get("formatted_card")
                and res.data.get("card_style") in ("retail_showcase", "service_clean")
            ):
                norm_name = normalize_text(str(res.data.get("name") or ""))
                if norm_name:
                    candidates_by_norm[norm_name] = res.data
        elif res.tool == "search_catalog":
            if (
                res.data.get("disambiguation_needed")
                or res.data.get("requested_size_unavailable")
                or res.data.get("featured_fallback")
            ):
                continue
            for item in res.data.get("results") or []:
                if (
                    isinstance(item, dict)
                    and item.get("in_stock", True)
                    and item.get("price_available", True)
                    and item.get("formatted_card")
                    and item.get("card_style") in ("retail_showcase", "service_clean")
                ):
                    norm_name = normalize_text(str(item.get("name") or ""))
                    if norm_name and norm_name not in candidates_by_norm:
                        candidates_by_norm[norm_name] = item

    if not candidates_by_norm:
        return final_ai_text

    from src.core.schemas import _coalesce_formatted_cards, _is_formatted_card_block

    raw_paras = _coalesce_formatted_cards(
        [p.strip() for p in re.split(r"\n\s*\n+", final_ai_text.strip()) if p.strip()]
    )
    if not raw_paras:
        return final_ai_text

    ordered_candidates = sorted(candidates_by_norm.items(), key=lambda kv: -len(kv[0]))
    used_cards: set[str] = set()
    rebuilt: list[str] = []
    replaced_any = False

    def _matches_item_price(text_block: str, item: dict[str, Any]) -> bool:
        for key in ("price_formatted", "cash_price_formatted"):
            val = str(item.get(key) or "").strip()
            if val and val in text_block:
                return True
        return False

    for para in raw_paras:
        if _is_formatted_card_block(para):
            norm_para = normalize_text(para)
            for norm_name, _ in ordered_candidates:
                if norm_name in norm_para:
                    used_cards.add(norm_name)
                    break
            rebuilt.append(para)
            continue

        lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
        first_clean = re.sub(r"^[\s*•\-–—\d.)✅☑️✔️❄️👉💵💳🛏️✨]+", "", lines[0]).strip().rstrip("*:").strip()
        norm_first = normalize_text(first_clean)

        # Caso 1: bloco estruturado iniciado pelo título do item (`*Nome do Produto*\n...R$ ...`)
        matched_item: tuple[str, dict[str, Any]] | None = None
        if norm_first and ("r$" in para.lower() or len(lines) >= 2):
            for norm_name, item in ordered_candidates:
                if norm_name in used_cards:
                    continue
                if norm_first == norm_name or (
                    len(norm_first) >= 6 and (norm_name in norm_first or norm_first in norm_name)
                ):
                    if _matches_item_price(para, item):
                        matched_item = (norm_name, item)
                        break

        if matched_item is not None:
            norm_name, item = matched_item
            used_cards.add(norm_name)
            replaced_any = True
            trailing_q = [lines[-1]] if (len(lines) >= 2 and lines[-1].endswith("?")) else []
            rebuilt.append(str(item["formatted_card"]).strip())
            rebuilt.extend(trailing_q)
            continue

        # Caso 2 (varejo `retail_showcase`): prosa citando 1 item específico + preço oficial sem card formatado
        if "r$" in para.lower():
            norm_para = normalize_text(para)
            retail_hits = [
                (norm_name, item)
                for norm_name, item in ordered_candidates
                if norm_name not in used_cards
                and item.get("card_style") == "retail_showcase"
                and norm_name in norm_para
                and _matches_item_price(para, item)
            ]
            if len(retail_hits) == 1:
                norm_name, item = retail_hits[0]
                used_cards.add(norm_name)
                replaced_any = True
                has_delivery_info = any(
                    tok in norm_para
                    for tok in ("dias uteis", "dia util", "frete", "entrega gratis", "taxa de entrega", "prazo")
                )
                if has_delivery_info:
                    rebuilt.append(str(item["formatted_card"]).strip())
                    rebuilt.append(para)
                else:
                    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para.strip()) if s.strip()]
                    questions = [s for s in sentences if s.endswith("?")]
                    rebuilt.append(str(item["formatted_card"]).strip())
                    if questions:
                        rebuilt.append(" ".join(questions))
                continue

        rebuilt.append(para)

    if not replaced_any:
        return final_ai_text
    return "\n\n".join(rebuilt)


def _build_turn_media_plan(
    lead: LeadProfile,
    executed_tools: list[ToolResult],
    final_ai_text: str | None,
) -> OutgoingMediaPlan | None:
    """Seleciona mídias (imagens/vídeos) apenas quando o turno apresenta EXATAMENTE 1 item específico em estoque."""
    if not final_ai_text or not executed_tools:
        return None
    norm_reply = normalize_text(final_ai_text)
    sent_ids = {s.strip() for s in (lead.attributes.get("_sent_media_item_ids") or "").split(",") if s.strip()}

    has_direct_price_tool = False
    candidates: list[dict[str, Any]] = []
    for res in executed_tools:
        if not res.ok or not isinstance(res.data, dict):
            continue
        if res.tool == "get_realtime_price":
            if res.data.get("in_stock", True):
                has_direct_price_tool = True
                candidates.append(res.data)
        elif res.tool == "search_catalog":
            if (
                res.data.get("disambiguation_needed")
                or res.data.get("requested_size_unavailable")
                or res.data.get("featured_fallback")
            ):
                continue
            for item in res.data.get("results") or []:
                if isinstance(item, dict) and item.get("in_stock", True):
                    candidates.append(item)

    if not candidates:
        return None

    # Nunca envia mídia em turnos de explicação conceitual sem preço/card apresentado
    if not has_direct_price_tool and "r$" not in final_ai_text.lower():
        return None

    # Deduplica candidatos por item_id e verifica quantos produtos DISTINTOS o texto realmente está apresentando
    distinct_by_id: dict[str, dict[str, Any]] = {}
    for c in candidates:
        cid = str(c.get("item_id") or "").strip()
        if cid and cid not in distinct_by_id:
            distinct_by_id[cid] = c

    mentioned_distinct = [
        c
        for c in distinct_by_id.values()
        if normalize_text(str(c.get("name") or "")) and normalize_text(str(c.get("name") or "")) in norm_reply
    ]
    # Se a resposta está comparando/listando 2 ou mais modelos diferentes, não dispara fotos de apenas 1 deles
    if len(mentioned_distinct) >= 2:
        return None

    with_media = [c for c in distinct_by_id.values() if (c.get("images") or c.get("videos")) and c.get("item_id")]
    if not with_media:
        return None

    matched = [
        c
        for c in with_media
        if normalize_text(str(c.get("name") or "")) and normalize_text(str(c.get("name") or "")) in norm_reply
    ]
    chosen_pool = matched if matched else (with_media if len(distinct_by_id) == 1 else [])
    if len(chosen_pool) != 1:
        return None

    target = chosen_pool[0]
    item_id = str(target.get("item_id") or "").strip()
    if not item_id or item_id in sent_ids:
        return None

    images = [str(u).strip() for u in (target.get("images") or []) if str(u).strip()][:5]
    videos = [str(u).strip() for u in (target.get("videos") or []) if str(u).strip()][:2]
    if not images and not videos:
        return None
    wait_raw = target.get("video_wait_seconds")
    wait_secs = float(wait_raw) if wait_raw is not None else 6.0
    wait_secs = max(0.0, min(20.0, wait_secs))
    return OutgoingMediaPlan(
        item_id=item_id,
        title=str(target.get("name") or ""),
        images=images,
        videos=videos,
        video_wait_seconds=wait_secs,
    )


__all__ = [
    "AgentNodes",
    "DeterministicSalesChatModel",
    "build_tenant_tools",
    "create_gemini_chat_model",
]