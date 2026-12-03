"""Montagem e compilação do Grafo LangGraph + Orquestrador de Turno (`SalesAgentRunner`).

Fluxo completo do grafo (`ARCHITECTURE.md` §1 e §4):
    START
      │
      ▼
  node_triage ──(silenced=True)──────────────────────────────────► END (silêncio)
      │
      ├──(human_handoff_requested=True)──────────┐
      ├──(stage=discovery)─────► node_discovery ─┤
      ├──(stage=offer_catalog)─► node_offer_catalog ─┼─(handoff?)─► node_handoff
      └──(stage=booking)───────► node_booking_conversion ┘              │
                                         │ (ok)                         │
                                         ▼                              ▼
                                    node_dispatch ◄─────────────────────┘
                                         │
                                         ▼
                                        END
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time
import uuid
from collections.abc import Callable
from datetime import datetime
from typing import Any

import redis.asyncio as aioredis
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    messages_from_dict,
    messages_to_dict,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from redis.exceptions import RedisError

from src.agent.jev_guard import JEVGuard
from src.agent.nodes import AgentNodes, create_gemini_chat_model
from src.agent.state import AgentIntent, AgentState, ConversationStage, TurnResult
from src.agent.transcription import AudioTranscriber
from src.buffer.message_queue import MessageBuffer
from src.config import Settings, get_settings
from src.core.schemas import (
    LeadProfile,
    LeadStatus,
    MessageBatch,
    MessageType,
    MediaAttachment,
    OutgoingMediaPlan,
    OutgoingMessage,
    Provider,
    StandardTag,
    TERMINAL_LEAD_STATUSES,
    mask_phone,
    normalize_phone,
    split_human_chunks,
    utcnow,
)
from src.core.usage import UsageTracker
from src.crm.base import CRMConnector
from src.gateways.base import WhatsAppGateway
from src.tools.calendar import CalendarService
from src.tools.catalog import CatalogService
from src.tools.handoff import (
    CUSTOMER_MESSAGES,
    AIPauseRegistry,
    HandoffReason,
    HandoffService,
)
from src.tools.results import ToolResult, normalize_text
from src.tools.tenant_data import TenantData, TenantDataStore

logger = logging.getLogger("lobo.agent.graph")

MAX_STORED_MESSAGES = 40


# --------------------------------------------------------------------------- #
# Roteadores condicionais do StateGraph
# --------------------------------------------------------------------------- #
def route_after_triage(state: AgentState) -> str:
    """Decide o destino após `node_triage`."""
    if state.get("silenced"):
        return END
    if state.get("human_handoff_requested"):
        return "node_handoff"
    stage = state.get("current_stage")
    if stage == ConversationStage.OFFER_CATALOG:
        return "node_offer_catalog"
    if stage == ConversationStage.BOOKING:
        return "node_booking_conversion"
    return "node_discovery"


def route_after_commercial(state: AgentState) -> str:
    """Decide se vai para `node_handoff` ou direto para `node_dispatch`."""
    if state.get("human_handoff_requested"):
        return "node_handoff"
    return "node_dispatch"


def build_sales_graph(nodes: AgentNodes) -> CompiledStateGraph:
    """Constrói e compila o `StateGraph` determinístico do Lobo AI Sales Agent."""
    workflow = StateGraph(AgentState)

    workflow.add_node("node_triage", nodes.node_triage)
    workflow.add_node("node_discovery", nodes.node_discovery)
    workflow.add_node("node_offer_catalog", nodes.node_offer_catalog)
    workflow.add_node("node_booking_conversion", nodes.node_booking_conversion)
    workflow.add_node("node_handoff", nodes.node_handoff)
    workflow.add_node("node_dispatch", nodes.node_dispatch)

    workflow.add_edge(START, "node_triage")
    workflow.add_conditional_edges(
        "node_triage",
        route_after_triage,
        {
            "node_discovery": "node_discovery",
            "node_offer_catalog": "node_offer_catalog",
            "node_booking_conversion": "node_booking_conversion",
            "node_handoff": "node_handoff",
            END: END,
        },
    )

    for stage_node in ("node_discovery", "node_offer_catalog", "node_booking_conversion"):
        workflow.add_conditional_edges(
            stage_node,
            route_after_commercial,
            {
                "node_handoff": "node_handoff",
                "node_dispatch": "node_dispatch",
            },
        )

    workflow.add_edge("node_handoff", "node_dispatch")
    workflow.add_edge("node_dispatch", END)

    return workflow.compile()


# --------------------------------------------------------------------------- #
# Persistência de contexto de conversa por tenant + telefone (Redis + Memória)
# --------------------------------------------------------------------------- #
class LeadConversationStore:
    """Guarda `LeadProfile` e histórico recente de mensagens isolados por `(tenant_id, phone)`."""

    def __init__(
        self,
        redis: aioredis.Redis | None = None,
        *,
        prefix: str = "lobo:conv",
        ttl_seconds: int = 7 * 24 * 3600,
    ) -> None:
        self._redis = redis
        self._prefix = prefix
        self._ttl = ttl_seconds
        self._memory: dict[str, str] = {}
        self._inbound_at: dict[str, datetime] = {}

    def _key(self, tenant_id: str, phone: str) -> str:
        return f"{self._prefix}:{tenant_id}:{normalize_phone(phone)}"

    def _inbound_key(self, tenant_id: str, phone: str) -> str:
        return f"{self._prefix}:inbound_at:{tenant_id}:{normalize_phone(phone)}"

    async def mark_inbound_received(
        self,
        tenant_id: str,
        phone: str,
        at: datetime | None = None,
    ) -> datetime:
        """Registra o instante de recebimento no webhook (antes mesmo de o debounce fechar)."""
        ts = at or utcnow()
        norm_phone = normalize_phone(phone)
        key = self._key(tenant_id, norm_phone)
        self._inbound_at[key] = ts
        if self._redis is not None:
            try:
                await self._redis.set(self._inbound_key(tenant_id, norm_phone), ts.isoformat(), ex=self._ttl)
            except (RedisError, OSError):
                logger.debug("Não foi possível gravar inbound_at no Redis para %s", mask_phone(norm_phone))
        return ts

    async def get_last_inbound_at(self, tenant_id: str, phone: str) -> datetime | None:
        """Retorna o timestamp UTC do último inbound registrado no webhook ou no perfil do lead."""
        norm_phone = normalize_phone(phone)
        key = self._key(tenant_id, norm_phone)
        if self._redis is not None:
            try:
                raw = await self._redis.get(self._inbound_key(tenant_id, norm_phone))
                if raw:
                    val = raw.decode() if isinstance(raw, bytes) else str(raw)
                    return datetime.fromisoformat(val)
            except (RedisError, OSError, ValueError):
                pass
        return self._inbound_at.get(key)

    async def load(self, tenant_id: str, phone: str) -> tuple[LeadProfile, list[BaseMessage]]:
        norm_phone = normalize_phone(phone)
        key = self._key(tenant_id, norm_phone)
        raw: str | bytes | None = None
        if self._redis is not None:
            try:
                raw = await self._redis.get(key)
            except (RedisError, OSError):
                raw = self._memory.get(key)
        else:
            raw = self._memory.get(key)

        if not raw:
            return LeadProfile(tenant_id=tenant_id, phone=norm_phone), []

        try:
            payload = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
            lead = LeadProfile.model_validate(payload["lead"])
            if lead.tenant_id != tenant_id:
                return LeadProfile(tenant_id=tenant_id, phone=norm_phone), []
            msgs = messages_from_dict(payload.get("messages") or [])
            return lead, msgs
        except Exception:  # noqa: BLE001
            return LeadProfile(tenant_id=tenant_id, phone=norm_phone), []

    async def save(self, lead: LeadProfile, messages: list[BaseMessage]) -> None:
        key = self._key(lead.tenant_id, lead.phone)
        # Mantém apenas HumanMessage e AIMessage de texto final para histórico enxuto
        compact_msgs = [
            m
            for m in messages
            if isinstance(m, HumanMessage)
            or (isinstance(m, AIMessage) and not getattr(m, "tool_calls", None) and m.content)
        ][-MAX_STORED_MESSAGES:]
        serialized = json.dumps(
            {
                "lead": lead.model_dump(mode="json"),
                "messages": messages_to_dict(compact_msgs),
            },
            ensure_ascii=False,
        )
        self._memory[key] = serialized
        if self._redis is not None:
            try:
                await self._redis.set(key, serialized, ex=self._ttl)
            except (RedisError, OSError):
                logger.warning("Não foi possível persistir sessão no Redis; mantida em memória %s", lead.log_context())

    async def update_lead(self, lead: LeadProfile) -> None:
        """Regrava apenas o perfil do lead, preservando o histórico."""
        _, history = await self.load(lead.tenant_id, lead.phone)
        await self.save(lead, history)

    async def delete(self, tenant_id: str, phone: str) -> bool:
        """Apaga perfil + histórico do contato (reset de conversa)."""
        key = self._key(tenant_id, phone)
        existed = self._memory.pop(key, None) is not None
        if self._redis is not None:
            try:
                existed = bool(await self._redis.delete(key)) or existed
            except (RedisError, OSError):
                logger.warning("Não foi possível apagar a conversa no Redis")
        return existed

    async def list_conversations(self, *, tenant_id: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        """Lista conversas (lead + resumo do histórico), mais recentes primeiro."""
        keys: set[str] = set(self._memory)
        if self._redis is not None:
            try:
                async for raw_key in self._redis.scan_iter(match=f"{self._prefix}:*", count=200):
                    keys.add(raw_key.decode() if isinstance(raw_key, bytes) else raw_key)
                    if len(keys) >= limit * 2:
                        break
            except (RedisError, OSError):
                logger.warning("Redis indisponível ao listar conversas; usando memória local")

        items: list[dict[str, Any]] = []
        prefix_len = len(self._prefix) + 1
        for key in keys:
            rest = key[prefix_len:]
            if ":" not in rest or rest.startswith("inbound_at:"):
                continue
            key_tenant, phone = rest.rsplit(":", 1)
            if tenant_id and key_tenant != tenant_id:
                continue
            try:
                lead, history = await self.load(key_tenant, phone)
            except (ValueError, TypeError):
                continue
            last = history[-1] if history else None
            items.append(
                {
                    "lead": lead,
                    "message_count": len(history),
                    "last_message": _message_text(last)[:160] if last is not None else None,
                    "last_role": ("lead" if isinstance(last, HumanMessage) else "ia") if last is not None else None,
                }
            )
        items.sort(key=lambda i: i["lead"].last_interaction_at, reverse=True)
        return items[:limit]


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)
    return str(content)


def _extract_turn_tool_calls(messages: list[BaseMessage]) -> list[dict[str, Any]]:
    """Chamadas de ferramenta feitas pelo LLM DEPOIS da última mensagem do lead (turno atual)."""
    last_human = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    calls: list[dict[str, Any]] = []
    for msg in messages[last_human + 1 :]:
        if isinstance(msg, AIMessage):
            for tc in getattr(msg, "tool_calls", None) or []:
                calls.append({"name": tc.get("name"), "args": tc.get("args") or {}, "id": tc.get("id")})
    return calls


_GRATITUDE_REACTION_TOKENS: tuple[str, ...] = (
    "obrigado",
    "obrigada",
    "muito obrigado",
    "muito obrigada",
    "valeu",
    "agradeco",
    "grato",
    "grata",
)
_PRAISE_REACTION_TOKENS: tuple[str, ...] = (
    "show",
    "perfeito",
    "maravilha",
    "excelente",
    "amei",
    "top demais",
    "sensacional",
)
_CONFIRMATION_REACTION_TOKENS: tuple[str, ...] = (
    "combinado",
    "fechado",
    "confirmo",
    "confirmado",
    "pode marcar",
    "pode agendar",
)


def pick_reaction_emoji(
    user_text: str,
    *,
    executed_tools: list[ToolResult] | None = None,
) -> str | None:
    """Seleciona um emoji de reação com parcimônia (apenas em confirmações, elogios ou agradecimentos).

    Nunca reage a todas as mensagens: perguntas normais de preço, frete ou catálogo retornam `None`.
    """
    if executed_tools and any(r.ok and r.tool == "create_booking" for r in executed_tools):
        return "👍"

    norm = f" {normalize_text(user_text or '')} "
    if not norm.strip():
        return None

    if any(f" {token} " in norm for token in _GRATITUDE_REACTION_TOKENS):
        return "🙏"
    if any(f" {token} " in norm for token in _PRAISE_REACTION_TOKENS):
        return "❤️"
    if any(f" {token} " in norm for token in _CONFIRMATION_REACTION_TOKENS):
        return "👍"
    return None


# --------------------------------------------------------------------------- #
# Orquestrador de Turno (conecta Buffer -> Transcrição -> LangGraph -> Gateway)
# --------------------------------------------------------------------------- #
GatewayResolver = Callable[[Provider], WhatsAppGateway | None]
CRMResolver = Callable[[TenantData], CRMConnector | None]


class SalesAgentRunner:
    """Executa um turno completo a partir de um `MessageBatch` (ou chamada direta)."""

    def __init__(
        self,
        *,
        store: TenantDataStore,
        catalog: CatalogService,
        calendar: CalendarService,
        handoff: HandoffService,
        pause_registry: AIPauseRegistry | None = None,
        conversation_store: LeadConversationStore | None = None,
        transcriber: AudioTranscriber | None = None,
        gateway_resolver: GatewayResolver | None = None,
        crm_resolver: CRMResolver | None = None,
        buffer: MessageBuffer | None = None,
        llm: BaseChatModel | None = None,
        jev_guard: JEVGuard | None = None,
        settings: Settings | None = None,
        check_crm_human_active: bool = False,
        sandbox: Any | None = None,
        http_client: Any | None = None,
        usage_tracker: UsageTracker | None = None,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._settings = settings or get_settings()
        self._store = store
        self._catalog = catalog
        self._calendar = calendar
        self._handoff = handoff
        self._pause = pause_registry
        self._conv_store = conversation_store or LeadConversationStore()
        self._transcriber = transcriber or AudioTranscriber(self._settings)
        self._gateway_resolver = gateway_resolver or (lambda _p: None)
        self._crm_resolver = crm_resolver or (lambda _t: None)
        self._buffer = buffer
        self._sandbox = sandbox
        self._usage_tracker = usage_tracker or UsageTracker(getattr(self._conv_store, "_redis", None))
        self._clock = clock

        effective_jev = jev_guard
        if effective_jev is None:
            effective_jev = JEVGuard(
                enabled=self._settings.jev_live_enabled or True,
                api_key=(
                    self._settings.typesafe_api_key.get_secret_value()
                    if (self._settings.jev_live_enabled and self._settings.typesafe_api_key is not None)
                    else None
                ),
                http_client=http_client,
            )

        effective_llm = llm or create_gemini_chat_model(self._settings)
        self.nodes = AgentNodes(
            store=store,
            catalog=catalog,
            calendar=calendar,
            handoff=handoff,
            pause_registry=pause_registry,
            crm_resolver=self._crm_resolver,
            llm=effective_llm,
            settings=self._settings,
            jev_guard=effective_jev,
            check_crm_human_active=check_crm_human_active,
            clock=clock,
        )
        self.graph = build_sales_graph(self.nodes)

    async def handle_batch(self, batch: MessageBatch, *, acquire_lock: bool = False) -> TurnResult:
        """Processa um lote agrupado pelo debounce de ponta a ponta (FALLBACK SEGURO).

        Nota: quando chamado via `MessageBuffer.on_flush`, o worker do buffer já detém
        a trava distribuída do contato (`_held_lock`), portanto `acquire_lock=False`.
        """
        if acquire_lock and self._buffer is not None:
            async with self._buffer.processing_lock(
                batch.tenant_id, batch.session_id, batch.contact_phone
            ):
                return await self._process_batch_unlocked(batch)
        return await self._process_batch_unlocked(batch)

    async def _process_batch_unlocked(self, batch: MessageBatch) -> TurnResult:
        t0 = time.perf_counter()
        turn_id = f"turn_{uuid.uuid4().hex[:12]}"
        lead, history = await self._conv_store.load(batch.tenant_id, batch.contact_phone)
        is_sandbox = bool(
            batch.is_sandbox
            or lead.is_sandbox
            or str(lead.attributes.get("is_sandbox") or "").lower() in ("true", "1", "sim")
        )
        if not is_sandbox and self._sandbox is not None:
            try:
                is_sandbox = await self._sandbox.is_sandbox_session(batch.tenant_id, batch.contact_phone)
            except Exception:  # noqa: BLE001
                is_sandbox = False
        if is_sandbox:
            lead.is_sandbox = True
            lead.attributes["is_sandbox"] = "true"
        # O lead respondeu: a régua de follow-up recomeça do 1º toque quando ele silenciar de novo
        for fu_key in ("followup_count", "last_followup_at", "last_followup_strategy"):
            lead.attributes.pop(fu_key, None)
        lead.attributes["_last_inbound_at"] = batch.flushed_at.isoformat()
        # Canal real do lead (provedor/sessão/chat): o follow-up deve sair pelo MESMO número/sessão
        if batch.provider is not Provider.SIMULATOR:
            lead.attributes["_wa_provider"] = batch.provider.value
            lead.attributes["_wa_session"] = batch.session_id
            if batch.last_message.chat_id:
                lead.attributes["_wa_chat_id"] = batch.last_message.chat_id
        gateway = self._safe_resolve_gateway(batch.provider)

        try:
            # Se o contato ainda não estiver pausado, confirma leitura (blue ticks),
            # aguarda breve pausa de leitura humana (500ms-1000ms), envia "digitando..." e transcreve áudios
            is_paused = lead.ai_paused or (
                self._pause is not None and await self._pause.is_paused(batch.tenant_id, batch.contact_phone)
            )
            if not is_paused:
                if gateway is not None:
                    await self._safe_mark_seen_and_typing(gateway, batch)
                if batch.needs_transcription:
                    batch = await self._transcriber.transcribe_batch(batch, gateway=gateway)

            batch = self._enrich_batch_quoted_context(batch, lead)
            user_message = HumanMessage(content=batch.combined_text)
            initial_state: AgentState = {
                "turn_id": turn_id,
                "tenant_id": batch.tenant_id,
                "session_id": batch.session_id,
                "batch": batch,
                "lead": lead,
                "messages": [*history, user_message],
                "executed_tools": [],
                "human_handoff_requested": False,
                "handoff_completed": False,
                "silenced": False,
            }

            final_state = await self.graph.ainvoke(initial_state)
            updated_lead: LeadProfile = final_state.get("lead", lead)
            outgoing: OutgoingMessage | None = final_state.get("outgoing_message")
            media_plan: OutgoingMediaPlan | None = final_state.get("outgoing_media_plan")
            if updated_lead.status in TERMINAL_LEAD_STATUSES:
                for fu_key in ("followup_count", "last_followup_at", "last_followup_strategy"):
                    updated_lead.attributes.pop(fu_key, None)
                if updated_lead.status in (LeadStatus.CLOSED_NOT_FIT, LeadStatus.CLOSED_LOST):
                    updated_lead.attributes["followup_cancelled"] = "true"
            if outgoing is not None and not final_state.get("silenced"):
                outbound_ts = max(self._clock(), batch.flushed_at)
                updated_lead.attributes["_last_outbound_at"] = outbound_ts.isoformat()
                if updated_lead.last_interaction_at < outbound_ts:
                    updated_lead.last_interaction_at = outbound_ts
            updated_messages: list[BaseMessage] = final_state.get("messages") or [*history, user_message]

            executed_tools: list[ToolResult] = list(final_state.get("executed_tools") or [])
            if outgoing is not None and not final_state.get("silenced"):
                reaction_emoji = pick_reaction_emoji(batch.combined_text, executed_tools=executed_tools)
                if reaction_emoji and gateway is not None:
                    await self._safe_react(gateway, batch, reaction_emoji)
                await self._dispatch_outgoing(
                    gateway, outgoing, media_plan=media_plan, lead=updated_lead
                )
            if not final_state.get("silenced"):
                await self._sync_turn_crm_kanban(
                    batch.tenant_id,
                    updated_lead,
                    executed_tools=executed_tools,
                    handoff_requested=bool(final_state.get("human_handoff_requested")),
                    user_text=batch.combined_text,
                    reply_text=str(final_state.get("reply_text") or ""),
                )
            await self._conv_store.save(updated_lead, updated_messages)

            token_usage = final_state.get("token_usage")
            if not final_state.get("silenced") and self._usage_tracker is not None:
                u = token_usage if isinstance(token_usage, dict) else {}
                await self._usage_tracker.record(
                    batch.tenant_id,
                    model=u.get("model") or updated_lead.attributes.get("llm_model"),
                    input_tokens=int(u.get("input_tokens") or 0),
                    cached_tokens=int(u.get("cached_tokens") or 0),
                    output_tokens=int(u.get("output_tokens") or 0),
                    reasoning_tokens=int(u.get("reasoning_tokens") or 0),
                    total_tokens=int(u.get("total_tokens") or 0),
                    turns=1,
                    llm_calls=int(u.get("llm_calls") or 0),
                    followup_calls=0,
                    at=self._clock(),
                )

            latency_ms = (time.perf_counter() - t0) * 1000
            result = TurnResult(
                turn_id=turn_id,
                tenant_id=batch.tenant_id,
                session_id=batch.session_id,
                contact_phone=batch.contact_phone,
                silenced=bool(final_state.get("silenced")),
                silence_reason=final_state.get("silence_reason"),
                intent=str(final_state.get("intent") or AgentIntent.GENERAL.value),
                stage=str(final_state.get("current_stage") or ConversationStage.DISPATCH.value),
                human_handoff_requested=bool(final_state.get("human_handoff_requested")),
                handoff_reason=final_state.get("handoff_reason"),
                executed_tools=list(final_state.get("executed_tools") or []),
                tool_calls=_extract_turn_tool_calls(updated_messages),
                jev_decision=final_state.get("jev_decision"),
                reply_text=final_state.get("reply_text"),
                outgoing_message=outgoing,
                outgoing_media_plan=media_plan,
                token_usage=token_usage,
                lead=updated_lead,
                latency_ms=latency_ms,
            )
            logger.info("Turno concluído %s", result.log_context())
            return result

        except Exception as exc:  # noqa: BLE001 - REGRA INVIOLÁVEL 4 (FALLBACK SEGURO)
            logger.exception(
                "Erro inesperado ao processar turno tenant=%s contact=%s: %s",
                batch.tenant_id,
                mask_phone(batch.contact_phone),
                type(exc).__name__,
            )
            handoff_res = await self._handoff.trigger_human_handoff(
                lead,
                reason=HandoffReason.TECHNICAL_FAILURE,
                conversation_summary=f"Exceção inesperada no orquestrador ({type(exc).__name__}).",
                suggested_action="Assumir atendimento humano.",
            )
            fallback_text = (handoff_res.data or {}).get(
                "customer_message",
                CUSTOMER_MESSAGES[HandoffReason.TECHNICAL_FAILURE],
            )
            outgoing = OutgoingMessage.text_reply(batch, fallback_text, turn_id=turn_id)
            await self._conv_store.save(lead, history)
            await self._dispatch_outgoing(gateway, outgoing)
            latency_ms = (time.perf_counter() - t0) * 1000
            return TurnResult(
                turn_id=turn_id,
                tenant_id=batch.tenant_id,
                session_id=batch.session_id,
                contact_phone=batch.contact_phone,
                silenced=False,
                intent=AgentIntent.GENERAL.value,
                stage=ConversationStage.HANDOFF.value,
                human_handoff_requested=True,
                handoff_reason=HandoffReason.TECHNICAL_FAILURE.value,
                executed_tools=[handoff_res],
                reply_text=fallback_text,
                outgoing_message=outgoing,
                lead=lead,
                latency_ms=latency_ms,
            )

    @staticmethod
    def _extract_active_presented_item(
        tenant: Any,
        executed_tools: list[ToolResult],
        user_text: str,
        reply_text: str,
    ) -> tuple[str, int] | None:
        """Identifica o produto/serviço específico (+ valor em centavos) apresentado ou escolhido no turno (multi-nicho)."""
        from decimal import Decimal

        from src.tools.results import format_brl, normalize_text

        norm_reply = normalize_text(reply_text or "")
        norm_user = normalize_text(user_text or "")
        has_price_in_reply = "r$" in (reply_text or "").lower()

        raw_candidates: list[dict[str, Any]] = []
        seen_norms: set[str] = set()

        def _add_candidate(
            title: str,
            amount: Any,
            *,
            price_fmt: str | None = None,
            cash_fmt: str | None = None,
            priority: int = 2,
        ) -> None:
            clean = (title or "").strip()
            if not clean or amount is None:
                return
            try:
                cents = int(round(float(amount) * 100))
            except (TypeError, ValueError):
                return
            if cents <= 0:
                return
            nrm = normalize_text(clean)
            if not nrm or nrm in seen_norms:
                return
            seen_norms.add(nrm)
            p_fmt = (price_fmt or "").strip() or format_brl(Decimal(cents) / Decimal(100))
            raw_candidates.append(
                {
                    "title": clean,
                    "cents": cents,
                    "price_fmt": p_fmt,
                    "cash_fmt": (cash_fmt or "").strip() or None,
                    "norm": nrm,
                    "priority": priority,
                }
            )

        for res in executed_tools:
            if res.ok and res.tool == "get_realtime_price" and isinstance(res.data, dict):
                d = res.data
                if d.get("in_stock", True) and d.get("price_available", True) and d.get("price") is not None:
                    vname = str(d.get("variant") or "").strip()
                    base_name = str(d.get("name") or "").strip()
                    title = f"{base_name} ({vname})" if vname and vname.lower() not in base_name.lower() else base_name
                    _add_candidate(
                        title,
                        d.get("price"),
                        price_fmt=d.get("price_formatted"),
                        cash_fmt=d.get("cash_price_formatted"),
                        priority=3,
                    )

        for res in executed_tools:
            if res.ok and res.tool == "search_catalog" and isinstance(res.data, dict):
                for it in res.data.get("results") or []:
                    if not isinstance(it, dict):
                        continue
                    if it.get("in_stock", True) and it.get("price_available", True) and it.get("price") is not None:
                        _add_candidate(
                            str(it.get("name") or ""),
                            it.get("price"),
                            price_fmt=it.get("price_formatted"),
                            cash_fmt=it.get("cash_price_formatted"),
                            priority=2,
                        )

        for item in tenant.catalog.items:
            if not item.active or not item.in_stock:
                continue
            if item.price.amount is not None:
                _add_candidate(
                    item.name,
                    item.price.amount,
                    cash_fmt=format_brl(item.price.cash_amount) if item.price.cash_amount is not None else None,
                    priority=1,
                )
            for v in item.variants:
                if v.in_stock and v.price.amount is not None:
                    _add_candidate(
                        f"{item.name} - {v.name}",
                        v.price.amount,
                        cash_fmt=format_brl(v.price.cash_amount) if v.price.cash_amount is not None else None,
                        priority=1,
                    )

        if not raw_candidates:
            return None

        def _price_hit(c: dict[str, Any], text: str) -> bool:
            if not text:
                return False
            if c["price_fmt"] in text:
                return True
            if c["cash_fmt"] and c["cash_fmt"] in text:
                return True
            compact = text.replace("R$ ", "R$")
            return c["price_fmt"].replace("R$ ", "R$") in compact

        def _name_hit(c: dict[str, Any], norm_txt: str) -> bool:
            if not norm_txt:
                return False
            if c["norm"] in norm_txt:
                return True
            tokens = [
                tok
                for tok in c["norm"].split()
                if (len(tok) >= 4 or any(ch.isdigit() for ch in tok))
                and tok not in ("combo", "para", "anos", "com", "sessoes", "sessao", "colchao")
            ]
            return len(tokens) >= 2 and sum(1 for tok in tokens if tok in norm_txt) >= min(3, len(tokens))

        def _exact_narrow(cands: list[dict[str, Any]], norm_txt: str) -> list[dict[str, Any]]:
            exacts = [c for c in cands if c["norm"] in norm_txt]
            if not exacts:
                return cands
            maximal = [
                c
                for c in exacts
                if not any(
                    other is not c and c["norm"] in other["norm"] and len(other["norm"]) > len(c["norm"])
                    for other in exacts
                )
            ]
            return maximal or exacts

        if has_price_in_reply:
            strong_hits = [c for c in raw_candidates if _price_hit(c, reply_text) and _name_hit(c, norm_reply)]
            if len(strong_hits) > 1:
                strong_hits = _exact_narrow(strong_hits, norm_reply)
            if len(strong_hits) == 1:
                return strong_hits[0]["title"], strong_hits[0]["cents"]
            if len(strong_hits) > 1:
                user_narrowed = _exact_narrow([c for c in strong_hits if _name_hit(c, norm_user)], norm_user)
                if len(user_narrowed) == 1:
                    return user_narrowed[0]["title"], user_narrowed[0]["cents"]
                top_prio = max(c["priority"] for c in strong_hits)
                prio_hits = [c for c in strong_hits if c["priority"] == top_prio]
                if len(prio_hits) == 1:
                    return prio_hits[0]["title"], prio_hits[0]["cents"]
                return None

            tool_price_hits = [c for c in raw_candidates if c["priority"] >= 2 and _price_hit(c, reply_text)]
            if len(tool_price_hits) == 1:
                return tool_price_hits[0]["title"], tool_price_hits[0]["cents"]

            cat_price_hits = [c for c in raw_candidates if _price_hit(c, reply_text)]
            if len(cat_price_hits) == 1:
                return cat_price_hits[0]["title"], cat_price_hits[0]["cents"]

        direct_hits = [c for c in raw_candidates if c["priority"] == 3]
        if len(direct_hits) == 1:
            return direct_hits[0]["title"], direct_hits[0]["cents"]

        confirm_signal = any(
            k in f" {norm_user} "
            for k in (
                " quero ",
                " prefiro ",
                " escolho ",
                " fico com ",
                " vou querer ",
                " pode ser ",
                " fechar ",
                " gostei d",
                " melhor o ",
                " melhor a ",
                " trocar ",
                " mudar para ",
                " mudar pro ",
            )
        )
        if confirm_signal:
            user_matches = _exact_narrow([c for c in raw_candidates if _name_hit(c, norm_user)], norm_user)
            if len(user_matches) == 1:
                return user_matches[0]["title"], user_matches[0]["cents"]
            reply_matches = _exact_narrow([c for c in raw_candidates if _name_hit(c, norm_reply)], norm_reply)
            if len(reply_matches) == 1:
                return reply_matches[0]["title"], reply_matches[0]["cents"]

        return None

    @staticmethod
    async def _sync_turn_crm_notes(
        crm: Any,
        lead: LeadProfile,
        *,
        executed_tools: list[ToolResult],
        user_text: str,
        reply_text: str,
        active_item: tuple[str, int] | None,
        prev_active_title: str | None,
    ) -> None:
        """Grava notas privadas objetivas no CRM (Chatwoot/GHL) apenas quando surgem marcos ou fatos novos."""
        if not hasattr(crm, "add_private_note"):
            return
        from decimal import Decimal

        from src.tools.results import format_brl, normalize_text

        try:
            raw_noted = lead.attributes.get("_crm_noted_facts")
            noted: dict[str, str] = json.loads(raw_noted) if raw_noted else {}
            if not isinstance(noted, dict):
                noted = {}
        except Exception:  # noqa: BLE001
            noted = {}

        norm_u = f" {normalize_text(user_text or '')} "
        attrs = lead.attributes or {}
        facts: dict[str, str] = {}

        # 1) Dor / necessidade clínica ou pessoal explícita
        pain_bits: list[str] = []
        if any(k in norm_u for k in ("dor na coluna", "dor nas costas", "problema na coluna", "lombar", "hernia")):
            pain_bits.append("Cliente relatou problema/dor na coluna")
        m_rel = re.search(
            r"\b(?:para\s+(?:minha|meu|o|a)?\s*)?(filha|filho|crianca|criança|neta|neto|esposa|marido|mae|mãe|pai)\s+(?:de\s+)?(\d{1,2})\s*anos?\b",
            user_text or "",
            re.IGNORECASE,
        )
        if m_rel:
            pain_bits.append(f"Atendimento para {m_rel.group(1).lower()} de {m_rel.group(2)} anos")
        elif attrs.get("idade_paciente"):
            pain_bits.append(f"Idade do paciente: {attrs['idade_paciente']}")
        clinical_terms = [
            lbl
            for kw, lbl in (
                ("tdah", "TDAH"),
                ("autismo", "TEA/Autismo"),
                (" tea ", "TEA"),
                ("ansiedade", "ansiedade"),
                ("depressao", "depressão"),
                ("dificuldade escolar", "dificuldade escolar"),
            )
            if kw in norm_u
        ]
        if clinical_terms:
            pain_bits.append(f"Demanda mencionada: {', '.join(clinical_terms)}")
        if pain_bits:
            facts["dor_necessidade"] = " | ".join(pain_bits)

        # 2) Preferências e perfil comercial
        pref_parts = [
            f"{lbl}: {attrs[k]}"
            for k, lbl in (
                ("tamanho", "Medida"),
                ("firmeza", "Firmeza"),
                ("tecnologia", "Tecnologia"),
                ("formato_cama", "Formato"),
                ("publico", "Público"),
                ("modalidade_interesse", "Modalidade"),
                ("especialidade", "Especialidade"),
            )
            if attrs.get(k)
        ]
        if pref_parts:
            facts["preferencias"] = ", ".join(pref_parts)

        # 3) Bairro / localização e entrega
        delivery_res = next(
            (r for r in executed_tools if r.ok and r.tool == "get_delivery_info" and isinstance(r.data, dict)),
            None,
        )
        if delivery_res is not None:
            dd = delivery_res.data
            place = dd.get("neighborhood") or dd.get("city") or attrs.get("bairro") or attrs.get("cidade")
            fee = dd.get("fee_formatted") or ""
            prazo = dd.get("lead_time_formatted") or ""
            if place:
                detail = " · ".join(x for x in (fee, prazo) if x)
                facts["localizacao"] = f"Bairro/Local: {place}" + (f" ({detail})" if detail else "")
        elif attrs.get("bairro") or attrs.get("cidade"):
            place = ", ".join(x for x in (attrs.get("bairro"), attrs.get("cidade")) if x)
            facts["localizacao"] = f"Mora em: {place}"

        # 4) Interesse em produto/serviço (incluindo troca de opção!)
        if active_item is not None:
            title, cents = active_item
            val_fmt = format_brl(Decimal(cents) / Decimal(100))
            if prev_active_title and normalize_text(prev_active_title) != normalize_text(title):
                facts["interesse_item"] = f"Trocou interesse de '{prev_active_title}' para '{title}' ({val_fmt})"
            else:
                facts["interesse_item"] = f"Interesse atual: {title} ({val_fmt})"

        # 5) Agendamento confirmado
        booking_res = next(
            (r for r in executed_tools if r.ok and r.tool == "create_booking" and isinstance(r.data, dict)),
            None,
        )
        if booking_res is not None:
            bd = booking_res.data
            slot_lbl = bd.get("label") or bd.get("slot_datetime") or bd.get("starts_at") or "confirmado"
            svc_lbl = bd.get("service_name") or bd.get("service_id") or "Visita/Atendimento"
            facts["agendamento"] = f"Agendamento confirmado ({svc_lbl}): {slot_lbl}"
        elif lead.status is LeadStatus.VISIT_SCHEDULED and "agendamento" not in noted:
            facts["agendamento"] = "Visita/horário confirmado na conversa"

        # 6) Objeção ou desfecho
        if attrs.get("_jev_conduct") == "break_objection":
            facts["objecao"] = "Cliente mencionou objeção de valor/preço"
        if attrs.get("followup_cancelled_reason") == "deferred_by_lead":
            facts["desfecho"] = "Cliente informou que pretende retornar mais pra frente (follow-up desativado)"
        elif lead.status in (LeadStatus.CLOSED_LOST, LeadStatus.CLOSED_NOT_FIT, LeadStatus.LOST):
            reason = attrs.get("followup_cancelled_reason") or lead.status.value
            facts["desfecho"] = f"Encerramento/Desqualificação: {reason}"

        new_bullets: list[str] = []
        for k, v in facts.items():
            if noted.get(k) != v:
                new_bullets.append(v)
                noted[k] = v

        if not new_bullets:
            return

        note_text = "📝 Resumo do Lead (Lobo AI):\n" + "\n".join(f"• {b}" for b in new_bullets)
        await crm.add_private_note(lead, note_text)
        lead.attributes["_crm_noted_facts"] = json.dumps(noted, ensure_ascii=False)

    async def _sync_turn_crm_kanban(
        self,
        tenant_id: str,
        lead: LeadProfile,
        *,
        executed_tools: list[ToolResult],
        handoff_requested: bool = False,
        user_text: str = "",
        reply_text: str = "",
    ) -> None:
        """Sincroniza estágio, tags, itens (com troca automática) e notas executivas no CRM (Chatwoot ou GHL)."""
        is_sandbox = bool(
            lead.is_sandbox or str(lead.attributes.get("is_sandbox") or "").lower() in ("true", "1", "sim")
        )
        try:
            tenant = self._store.get(tenant_id)
            crm = self._crm_resolver(tenant)
        except Exception:  # noqa: BLE001
            return
        if crm is None or not getattr(crm, "kanban_enabled", False):
            return
        if is_sandbox and not getattr(crm, "allow_crm_in_sandbox", False):
            return

        try:
            prev_active_title: str | None = None
            try:
                raw_act = lead.attributes.get("_crm_kanban_active_item")
                if raw_act:
                    parsed_act = json.loads(raw_act)
                    if isinstance(parsed_act, dict) and parsed_act.get("title"):
                        prev_active_title = str(parsed_act["title"])
            except Exception:  # noqa: BLE001
                prev_active_title = None

            active_item = self._extract_active_presented_item(tenant, executed_tools, user_text, reply_text)

            if lead.status in (LeadStatus.CLOSED_LOST, LeadStatus.CLOSED_NOT_FIT, LeadStatus.LOST):
                close_reason = lead.attributes.get("followup_cancelled_reason") or lead.status.value
                if hasattr(crm, "add_tags"):
                    await crm.add_tags(lead, [StandardTag.LOST, StandardTag.NO_FOLLOWUP])
                if hasattr(crm, "sync_lead_kanban_stage"):
                    await crm.sync_lead_kanban_stage(
                        lead,
                        "lost",
                        lead_status="lost",
                        close_reason=close_reason,
                    )
                await self._sync_turn_crm_notes(
                    crm,
                    lead,
                    executed_tools=executed_tools,
                    user_text=user_text,
                    reply_text=reply_text,
                    active_item=active_item,
                    prev_active_title=prev_active_title,
                )
                return

            if lead.status is LeadStatus.VISIT_SCHEDULED:
                if hasattr(crm, "add_tags"):
                    await crm.add_tags(lead, [StandardTag.VISIT_SCHEDULED, StandardTag.NO_FOLLOWUP])
                if hasattr(crm, "sync_lead_kanban_stage"):
                    await crm.sync_lead_kanban_stage(lead, "visit_scheduled")
                if active_item is not None and getattr(crm, "sync_items_to_card", True) and hasattr(crm, "add_card_item"):
                    await crm.add_card_item(lead, title=active_item[0], value_cents=active_item[1], quantity=1)
                await self._sync_turn_crm_notes(
                    crm,
                    lead,
                    executed_tools=executed_tools,
                    user_text=user_text,
                    reply_text=reply_text,
                    active_item=active_item,
                    prev_active_title=prev_active_title,
                )
                return

            if handoff_requested or lead.status is LeadStatus.HUMAN_HANDOFF:
                if hasattr(crm, "sync_lead_kanban_stage"):
                    await crm.sync_lead_kanban_stage(lead, "hot_closer")
                if active_item is not None and getattr(crm, "sync_items_to_card", True) and hasattr(crm, "add_card_item"):
                    await crm.add_card_item(lead, title=active_item[0], value_cents=active_item[1], quantity=1)
                return

            if lead.attributes.get("followup_cancelled") == "true" and hasattr(crm, "add_tags"):
                await crm.add_tags(lead, [StandardTag.NO_FOLLOWUP])

            if lead.status is LeadStatus.QUALIFIED:
                if hasattr(crm, "sync_lead_kanban_stage"):
                    await crm.sync_lead_kanban_stage(lead, "qualifying")
                if active_item is not None and getattr(crm, "sync_items_to_card", True) and hasattr(crm, "add_card_item"):
                    await crm.add_card_item(lead, title=active_item[0], value_cents=active_item[1], quantity=1)
                await self._sync_turn_crm_notes(
                    crm,
                    lead,
                    executed_tools=executed_tools,
                    user_text=user_text,
                    reply_text=reply_text,
                    active_item=active_item,
                    prev_active_title=prev_active_title,
                )
                return

            if lead.status is LeadStatus.IN_PROGRESS:
                if hasattr(crm, "sync_lead_kanban_stage"):
                    attrs = lead.attributes or {}
                    has_need = any(
                        attrs.get(k)
                        for k in ("tamanho", "tecnologia", "firmeza", "especialidade", "modalidade_interesse", "publico")
                    )
                    stage_key = "qualifying" if (lead.name and has_need) else "new_lead"
                    await crm.sync_lead_kanban_stage(lead, stage_key)
                if active_item is not None and getattr(crm, "sync_items_to_card", True) and hasattr(crm, "add_card_item"):
                    await crm.add_card_item(lead, title=active_item[0], value_cents=active_item[1], quantity=1)
                await self._sync_turn_crm_notes(
                    crm,
                    lead,
                    executed_tools=executed_tools,
                    user_text=user_text,
                    reply_text=reply_text,
                    active_item=active_item,
                    prev_active_title=prev_active_title,
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Falha não-crítica ao sincronizar CRM Kanban no turno tenant=%s (%s)",
                tenant_id,
                type(exc).__name__,
            )

    def _safe_resolve_gateway(self, provider: Provider) -> WhatsAppGateway | None:
        if provider is Provider.SIMULATOR:
            return None
        try:
            return self._gateway_resolver(provider)
        except Exception as exc:  # noqa: BLE001
            logger.debug("Gateway %s indisponível para despacho direto: %s", provider.value, type(exc).__name__)
            return None

    @staticmethod
    def _reading_delay_seconds(batch: MessageBatch) -> float:
        """Delay de leitura humana proporcional ao tamanho das mensagens (500ms a 1000ms)."""
        chars = len(batch.combined_text or "")
        return round(min(max(0.5 + chars * 0.003, 0.5), 1.0), 3)

    async def _safe_mark_seen(self, gateway: WhatsAppGateway, batch: MessageBatch) -> None:
        try:
            target = batch.last_message.chat_id or batch.contact_phone
            await gateway.mark_seen(batch.session_id, target, batch.message_ids)
        except Exception:  # noqa: BLE001
            logger.debug("Falha não-crítica ao enviar mark_seen para %s", mask_phone(batch.contact_phone))

    @staticmethod
    def _audio_message_ids(batch: MessageBatch) -> list[str]:
        return [m.message_id for m in batch.messages if m.type is MessageType.AUDIO]

    @staticmethod
    def _listening_delay_seconds(batch: MessageBatch) -> float:
        """Pausa de "escuta" após o recibo de áudio ouvido: metade da duração somada, entre 1s e 4s."""
        total = sum(
            (m.media.duration_seconds or 0.0)
            for m in batch.messages
            if m.type is MessageType.AUDIO and m.media is not None
        )
        if total <= 0:
            return 1.5
        return round(min(max(total * 0.5, 1.0), 4.0), 2)

    async def _safe_mark_played(self, gateway: WhatsAppGateway, batch: MessageBatch, audio_ids: list[str]) -> None:
        try:
            target = batch.last_message.chat_id or batch.contact_phone
            await gateway.mark_played(batch.session_id, target, audio_ids)
        except Exception:  # noqa: BLE001
            logger.debug("Falha não-crítica ao enviar recibo de áudio ouvido para %s", mask_phone(batch.contact_phone))

    async def _safe_set_typing(self, gateway: WhatsAppGateway, batch: MessageBatch) -> None:
        try:
            target = batch.last_message.chat_id or batch.contact_phone
            await gateway.set_typing(batch.session_id, target, True)
        except Exception:  # noqa: BLE001
            logger.debug("Falha não-crítica ao enviar status composing para %s", mask_phone(batch.contact_phone))

    async def _safe_react(self, gateway: WhatsAppGateway, batch: MessageBatch, emoji: str) -> None:
        try:
            target = batch.last_message.chat_id or batch.contact_phone
            msg_id = batch.last_message.message_id
            if msg_id:
                await gateway.react(batch.session_id, target, msg_id, emoji)
        except Exception:  # noqa: BLE001
            logger.debug("Falha não-crítica ao enviar reação (%s) para %s", emoji, mask_phone(batch.contact_phone))

    async def _safe_mark_seen_and_typing(self, gateway: WhatsAppGateway, batch: MessageBatch) -> None:
        """Fluxo humanizado pré-turno.

        Texto:  1) Blue ticks (mark_seen) -> 2) Pausa de leitura 500-1000ms -> 3) Digitando...
        Áudio:  1) Blue ticks dos textos do lote (se houver) -> 2) Recibo "played" (microfone azul)
                -> 3) Pausa de escuta proporcional ao áudio -> 4) Digitando...
        """
        audio_ids = self._audio_message_ids(batch)
        if not audio_ids:
            await self._safe_mark_seen(gateway, batch)
            delay = self._reading_delay_seconds(batch)
            if delay > 0:
                await asyncio.sleep(delay)
            await self._safe_set_typing(gateway, batch)
            return

        text_ids = [mid for mid in batch.message_ids if mid not in set(audio_ids)]
        if text_ids:
            try:
                target = batch.last_message.chat_id or batch.contact_phone
                await gateway.mark_seen(batch.session_id, target, text_ids)
            except Exception:  # noqa: BLE001
                logger.debug("Falha não-crítica ao enviar mark_seen para %s", mask_phone(batch.contact_phone))
        await self._safe_mark_played(gateway, batch, audio_ids)
        delay = self._listening_delay_seconds(batch)
        if delay > 0:
            await asyncio.sleep(delay)
        await self._safe_set_typing(gateway, batch)

    def _should_split_messages(self, tenant_id: str) -> bool:
        try:
            return bool(self._store.get(tenant_id).tenant.split_messages)
        except Exception:  # noqa: BLE001
            return bool(self._settings.split_messages)

    @staticmethod
    def _chunk_typing_seconds(chunk_text: str) -> float:
        """Duração de digitação proporcional entre partes (1.5s a 2.5s)."""
        return round(min(max(len(chunk_text) * 0.012, 1.5), 2.5), 2)

    _CATALOG_MEDIA_MIMES: dict[str, str] = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".webm": "video/webm",
    }

    def _build_catalog_media_attachment(
        self,
        raw_url: str,
        *,
        media_type: MessageType,
    ) -> MediaAttachment:
        """Constrói `MediaAttachment` seguro: usa URL pública se configurada ou base64 para arquivos locais."""
        clean_url = (raw_url or "").strip()
        path_part = clean_url.split("?", 1)[0].split("#", 1)[0]
        filename = os.path.basename(path_part) or None
        ext = os.path.splitext(path_part.lower())[1]
        mimetype = self._CATALOG_MEDIA_MIMES.get(ext) or (
            "image/jpeg" if media_type is MessageType.IMAGE else "video/mp4"
        )

        prefix = "/media/catalog/"
        if clean_url.startswith(prefix):
            base_url = (getattr(self._settings, "public_base_url", None) or "").strip().rstrip("/")
            if base_url:
                return MediaAttachment(url=f"{base_url}{clean_url}", mimetype=mimetype, filename=filename)

            rel = path_part[len(prefix) :]
            parts = [p for p in rel.split("/") if p]
            if len(parts) == 2 and ".." not in parts and hasattr(self._settings, "media_dir"):
                catalog_root = (self._settings.media_dir / "catalog").resolve()
                target = (catalog_root / parts[0] / parts[1]).resolve()
                if target.is_relative_to(catalog_root) and target.is_file():
                    b64 = base64.b64encode(target.read_bytes()).decode("ascii")
                    return MediaAttachment(data_base64=b64, mimetype=mimetype, filename=filename)

        return MediaAttachment(url=clean_url, mimetype=mimetype, filename=filename)

    @staticmethod
    def _record_outbound_msg(lead: LeadProfile | None, message_id: str | None, entry: dict[str, str]) -> None:
        """Indexa `message_id` enviado pelo bot (imagem/vídeo/texto) para resolver respostas citadas futuras."""
        if lead is None or not message_id:
            return
        full_id = message_id.strip()
        if not full_id:
            return
        try:
            raw = lead.attributes.get("_outbound_msg_map")
            mapping: dict[str, dict[str, str]] = json.loads(raw) if raw else {}
            if not isinstance(mapping, dict):
                mapping = {}
        except Exception:  # noqa: BLE001
            mapping = {}
        mapping[full_id] = entry
        if "_" in full_id:
            short_id = full_id.rsplit("_", 1)[-1].strip()
            if short_id and len(short_id) >= 4:
                mapping[short_id] = entry
        if len(mapping) > 60:
            # Mantém as entradas mais recentes
            keys_to_keep = list(mapping.keys())[-60:]
            mapping = {k: mapping[k] for k in keys_to_keep}
        lead.attributes["_outbound_msg_map"] = json.dumps(mapping, ensure_ascii=False)

    @staticmethod
    def _enrich_batch_quoted_context(batch: MessageBatch, lead: LeadProfile) -> MessageBatch:
        """Resolve `quoted_message_id` / `quoted_type` (foto, vídeo ou texto) usando o índice de saídas do bot."""
        if not any(m.quoted_message_id or m.quoted_type for m in batch.messages):
            return batch
        try:
            raw = lead.attributes.get("_outbound_msg_map")
            mapping: dict[str, Any] = json.loads(raw) if raw else {}
            if not isinstance(mapping, dict):
                mapping = {}
        except Exception:  # noqa: BLE001
            mapping = {}

        last_media_title = (lead.attributes.get("_last_sent_media_title") or "").strip()
        changed = False
        enriched_msgs = []
        for m in batch.messages:
            entry: dict[str, Any] | None = None
            if m.quoted_message_id:
                qid = m.quoted_message_id.strip()
                cand = mapping.get(qid)
                if cand is None and "_" in qid:
                    cand = mapping.get(qid.rsplit("_", 1)[-1].strip())
                if isinstance(cand, dict):
                    entry = cand

            new_qtext = m.quoted_text
            new_qtype = m.quoted_type
            if entry is not None:
                etype = str(entry.get("type") or "")
                item_name = str(entry.get("item_name") or "").strip()
                preview = str(entry.get("preview") or "").strip()
                if etype in ("image", "video") and item_name:
                    new_qtype = etype
                    media_label = "vídeo" if etype == "video" else "foto"
                    new_qtext = (
                        f"{media_label} enviada por você do produto {item_name}"
                        if not new_qtext
                        else f"{media_label} do produto {item_name}: {new_qtext}"
                    )
                elif etype == "text" and preview and not new_qtext:
                    new_qtype = "text"
                    new_qtext = preview
            elif not new_qtext and new_qtype in ("image", "video") and last_media_title:
                media_label = "vídeo" if new_qtype == "video" else "foto"
                new_qtext = f"{media_label} enviada por você do produto {last_media_title}"

            if new_qtext != m.quoted_text or new_qtype != m.quoted_type:
                m = m.model_copy(update={"quoted_text": new_qtext, "quoted_type": new_qtype})
                changed = True
            enriched_msgs.append(m)

        return batch.model_copy(update={"messages": enriched_msgs}) if changed else batch

    async def _dispatch_outgoing(
        self,
        gateway: WhatsAppGateway | None,
        outgoing: OutgoingMessage,
        *,
        media_plan: OutgoingMediaPlan | None = None,
        lead: LeadProfile | None = None,
    ) -> None:
        if self._pause is not None and outgoing.text:
            await self._pause.register_bot_outbound(
                outgoing.tenant_id,
                outgoing.contact_phone,
                text=outgoing.text,
            )

        if outgoing.type is MessageType.TEXT and outgoing.text and self._should_split_messages(outgoing.tenant_id):
            chunks = split_human_chunks(outgoing.text)
        else:
            chunks = [outgoing.text] if outgoing.text else []

        if self._pause is not None and len(chunks) > 1:
            for chunk_text in chunks:
                await self._pause.register_bot_outbound(
                    outgoing.tenant_id,
                    outgoing.contact_phone,
                    text=chunk_text,
                )

        if gateway is None:
            return

        # Envio ordenado Fase 2: Imagens -> Vídeos -> Pausa de processamento -> Texto/Card
        if media_plan is not None and (media_plan.images or media_plan.videos):
            sent_any_media = False
            images = list(media_plan.images[:5])
            for idx, img_url in enumerate(images):
                img_msg = OutgoingMessage(
                    tenant_id=outgoing.tenant_id,
                    provider=outgoing.provider,
                    session_id=outgoing.session_id,
                    contact_phone=outgoing.contact_phone,
                    chat_id=outgoing.chat_id,
                    type=MessageType.IMAGE,
                    text="",
                    media=self._build_catalog_media_attachment(img_url, media_type=MessageType.IMAGE),
                    simulate_typing=False,
                    turn_id=outgoing.turn_id,
                )
                try:
                    img_res = await gateway.deliver(img_msg)
                    sent_any_media = True
                    if img_res.message_id:
                        self._record_outbound_msg(
                            lead,
                            img_res.message_id,
                            {"type": "image", "item_id": media_plan.item_id, "item_name": media_plan.title},
                        )
                        if self._pause is not None:
                            await self._pause.register_bot_outbound(
                                outgoing.tenant_id,
                                outgoing.contact_phone,
                                message_id=img_res.message_id,
                            )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Falha não-crítica ao enviar imagem do card (%s) item=%s",
                        type(exc).__name__,
                        media_plan.item_id,
                    )
                if idx < len(images) - 1:
                    await asyncio.sleep(0.6)

            sent_videos = 0
            for vid_url in media_plan.videos[:2]:
                vid_msg = OutgoingMessage(
                    tenant_id=outgoing.tenant_id,
                    provider=outgoing.provider,
                    session_id=outgoing.session_id,
                    contact_phone=outgoing.contact_phone,
                    chat_id=outgoing.chat_id,
                    type=MessageType.VIDEO,
                    text="",
                    media=self._build_catalog_media_attachment(vid_url, media_type=MessageType.VIDEO),
                    simulate_typing=False,
                    turn_id=outgoing.turn_id,
                )
                try:
                    vid_res = await gateway.deliver(vid_msg)
                    sent_any_media = True
                    sent_videos += 1
                    if vid_res.message_id:
                        self._record_outbound_msg(
                            lead,
                            vid_res.message_id,
                            {"type": "video", "item_id": media_plan.item_id, "item_name": media_plan.title},
                        )
                        if self._pause is not None:
                            await self._pause.register_bot_outbound(
                                outgoing.tenant_id,
                                outgoing.contact_phone,
                                message_id=vid_res.message_id,
                            )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Falha não-crítica ao enviar vídeo do card (%s) item=%s",
                        type(exc).__name__,
                        media_plan.item_id,
                    )

            if sent_videos > 0 and media_plan.video_wait_seconds > 0:
                await asyncio.sleep(media_plan.video_wait_seconds)

            if sent_any_media and lead is not None:
                prev_ids = [
                    x.strip()
                    for x in (lead.attributes.get("_sent_media_item_ids") or "").split(",")
                    if x.strip()
                ]
                if media_plan.item_id not in prev_ids:
                    prev_ids.append(media_plan.item_id)
                lead.attributes["_sent_media_item_ids"] = ",".join(prev_ids[-30:])
                if media_plan.title:
                    lead.attributes["_last_sent_media_title"] = media_plan.title

        if len(chunks) <= 1:
            try:
                send_res = await gateway.deliver(outgoing)
                if send_res.message_id:
                    self._record_outbound_msg(
                        lead,
                        send_res.message_id,
                        {"type": "text", "preview": (outgoing.text or "")[:180]},
                    )
                    if self._pause is not None:
                        await self._pause.register_bot_outbound(
                            outgoing.tenant_id,
                            outgoing.contact_phone,
                            message_id=send_res.message_id,
                        )
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Falha ao enviar OutgoingMessage no gateway (%s) %s",
                    type(exc).__name__,
                    outgoing.log_context(),
                )
            return

        for idx, chunk_text in enumerate(chunks):
            typing_secs: float | None
            if not outgoing.simulate_typing:
                typing_secs = 0.0
            elif outgoing.typing_seconds is not None:
                typing_secs = outgoing.typing_seconds
            elif idx == 0:
                typing_secs = min(outgoing.effective_typing_seconds, 1.5)
            else:
                typing_secs = self._chunk_typing_seconds(chunk_text)

            part_msg = outgoing.model_copy(
                update={
                    "text": chunk_text,
                    "reply_to_message_id": outgoing.reply_to_message_id if idx == 0 else None,
                    "typing_seconds": typing_secs,
                }
            )
            try:
                send_res = await gateway.deliver(part_msg)
                if send_res.message_id:
                    self._record_outbound_msg(
                        lead,
                        send_res.message_id,
                        {"type": "text", "preview": chunk_text[:180]},
                    )
                    if self._pause is not None:
                        await self._pause.register_bot_outbound(
                            outgoing.tenant_id,
                            outgoing.contact_phone,
                            message_id=send_res.message_id,
                        )
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Falha ao enviar parte %d/%d de OutgoingMessage no gateway (%s) %s",
                    idx + 1,
                    len(chunks),
                    type(exc).__name__,
                    part_msg.log_context(),
                )
                break


__all__ = [
    "LeadConversationStore",
    "SalesAgentRunner",
    "build_sales_graph",
    "pick_reaction_emoji",
    "route_after_commercial",
    "route_after_triage",
    "split_human_chunks",
]
