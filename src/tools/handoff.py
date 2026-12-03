"""Ferramenta de transferência para atendimento humano (handoff).

Quando acionada (pedido do lead, dúvida fora da base, desconto fora da tabela,
emergência clínica, preço indisponível ou falha técnica):

1. Pausa a IA para o contato IMEDIATAMENTE (Redis, com TTL) — vale para todas as réplicas.
2. Registra nota privada com resumo executivo no CRM do tenant (Chatwoot/GHL),
   aplica a tag `atendimento_humano` e atribui time/agente quando configurado.
3. Devolve a mensagem cordial (determinística) a ser enviada ao lead.

FALLBACK SEGURO: nada aqui levanta exceção. Se o CRM ou o Redis falharem, o lead
ainda recebe a mensagem, a pausa local é aplicada e as falhas vão em `errors`.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Callable
from datetime import datetime, timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import redis.asyncio as aioredis
from pydantic import BaseModel, Field
from redis.exceptions import RedisError

from src.core.exceptions import LoboError, StateStoreError
from src.core.schemas import LeadProfile, Segment, StandardTag, TenantId, mask_phone, normalize_phone, utcnow
from src.crm.base import CRMConnector
from src.tools.results import ToolResult, ToolStatus
from src.tools.tenant_data import TenantData, TenantDataStore

if TYPE_CHECKING:
    from src.core.sandbox import SandboxGuard

logger = logging.getLogger("lobo.handoff")


class HandoffReason(StrEnum):
    CUSTOMER_REQUEST = "customer_request"
    UNKNOWN_ANSWER = "unknown_answer"
    DISCOUNT_NEGOTIATION = "discount_negotiation"
    CLINICAL_EMERGENCY = "clinical_emergency"
    PRICE_UNAVAILABLE = "price_unavailable"
    TECHNICAL_FAILURE = "technical_failure"
    QUALIFIED_CLOSER_READY = "qualified_closer_ready"
    OTHER = "other"


REASON_LABELS: dict[HandoffReason, str] = {
    HandoffReason.CUSTOMER_REQUEST: "Cliente pediu para falar com uma pessoa",
    HandoffReason.UNKNOWN_ANSWER: "Dúvida fora da base de conhecimento",
    HandoffReason.DISCOUNT_NEGOTIATION: "Negociação de desconto/condição fora da tabela",
    HandoffReason.CLINICAL_EMERGENCY: "POSSÍVEL EMERGÊNCIA CLÍNICA",
    HandoffReason.PRICE_UNAVAILABLE: "Preço/condição indisponível no sistema",
    HandoffReason.TECHNICAL_FAILURE: "Falha técnica no atendimento automático",
    HandoffReason.QUALIFIED_CLOSER_READY: "Lead qualificado pronto para fechamento (Closer)",
    HandoffReason.OTHER: "Outro motivo",
}

CUSTOMER_MESSAGES: dict[HandoffReason, str] = {
    HandoffReason.CUSTOMER_REQUEST: (
        "Já chamei uma pessoa da nossa supervisão pra seguir seu atendimento por aqui. Só um instante! 😊"
    ),
    HandoffReason.UNKNOWN_ANSWER: (
        "Vou confirmar esse detalhe agora com o meu gerente comercial pra te passar tudo certo e já te retorno por aqui!"
    ),
    HandoffReason.DISCOUNT_NEGOTIATION: (
        "Essa condição foge do que consigo liberar direto por aqui. Vou falar agora com o meu gerente comercial "
        "aqui da nossa equipe comercial pra ver se ele autoriza pra você, tá bom? Só um instante!"
    ),
    HandoffReason.PRICE_UNAVAILABLE: (
        "Esse item depende de cotação sob medida. Vou ver o valor exato agora com o meu gerente comercial "
        "e já te chamo por aqui!"
    ),
    HandoffReason.TECHNICAL_FAILURE: (
        "Tivemos uma rápida instabilidade por aqui, mas já acionei nossa supervisão pra continuar seu atendimento "
        "agora mesmo. Só um instante!"
    ),
    HandoffReason.QUALIFIED_CLOSER_READY: (
        "Perfeito! Já deixei tudo separado com o resumo certinho pro nosso especialista finalizar o pagamento "
        "e combinar os detalhes finais com você agora mesmo por aqui."
    ),
    HandoffReason.OTHER: (
        "Vou alinhar isso rapidinho com o meu gerente comercial e já te retorno por aqui!"
    ),
}

PSYCHOLOGY_ESCALATION_MESSAGES: dict[HandoffReason, str] = {
    HandoffReason.UNKNOWN_ANSWER: (
        "Pra te direcionar pro profissional mais indicado pro seu caso, vou alinhar esse detalhe com a nossa "
        "coordenação clínica e já te retorno!"
    ),
    HandoffReason.PRICE_UNAVAILABLE: (
        "Pra confirmar esse protocolo certinho com você, vou alinhar os detalhes com a nossa coordenação clínica "
        "e já te retorno por aqui!"
    ),
    HandoffReason.DISCOUNT_NEGOTIATION: (
        "Essa condição foge do que consigo liberar por aqui. Vou conversar com a nossa coordenação clínica agora "
        "pra ver se conseguimos aprovar pra você, tá bem? Só um instante!"
    ),
    HandoffReason.QUALIFIED_CLOSER_READY: (
        "Perfeito! Já deixei suas informações organizadas para a nossa coordenação de atendimento "
        "finalizar os detalhes com você agora mesmo por aqui."
    ),
}

# Emergência: o encaminhamento a serviços de crise vai SEMPRE, independente do CRM.
EMERGENCY_MESSAGE = (
    "Sinto muito que você esteja passando por isso, e obrigado por compartilhar. Já acionei nossa equipe agora. "
    "Se você estiver em risco ou pensando em se machucar, por favor ligue imediatamente para o CVV no 188 "
    "(24 horas, gratuito) ou para o SAMU no 192. Você não está sozinho(a)."
)


class HandoffInput(BaseModel):
    """Contrato (ARCHITECTURE.md §5). `tenant_id`/`lead_phone` vêm do contexto, não do LLM."""

    tenant_id: TenantId
    lead_phone: str
    reason: HandoffReason
    conversation_summary: str = Field(min_length=1, max_length=2000)
    suggested_action: str = Field(default="", max_length=500)


def format_phone_br(phone: str) -> str:
    """`5591988887777` → `+55 (91) 98888-7777` (outros países: `+<dígitos>`)."""
    if phone.startswith("55") and len(phone) in (12, 13):
        ddd, number = phone[2:4], phone[4:]
        return f"+55 ({ddd}) {number[:-4]}-{number[-4:]}"
    return f"+{phone}"


# --------------------------------------------------------------------------- #
# Pausa da IA (estado compartilhado entre réplicas)
# --------------------------------------------------------------------------- #
class AIPauseRegistry:
    """Marca contatos sob atendimento humano. A IA consulta antes de responder."""

    def __init__(self, redis: aioredis.Redis, *, prefix: str = "lobo:pause") -> None:
        self._redis = redis
        self._prefix = prefix

    def _key(self, tenant_id: str, phone: str) -> str:
        return f"{self._prefix}:{tenant_id}:{normalize_phone(phone)}"

    async def pause(self, tenant_id: str, phone: str, *, reason: str, hours: float, now: datetime | None = None) -> datetime:
        now = now or utcnow()
        until = now + timedelta(hours=hours)
        value = json.dumps({"reason": reason, "paused_at": now.isoformat(), "until": until.isoformat()})
        try:
            await self._redis.set(self._key(tenant_id, phone), value, px=int(hours * 3600 * 1000))
        except (RedisError, OSError) as exc:
            raise StateStoreError("falha ao pausar IA", tenant_id=tenant_id, context={"contact": mask_phone(phone)}) from exc
        return until

    async def get(self, tenant_id: str, phone: str) -> dict[str, Any] | None:
        try:
            raw = await self._redis.get(self._key(tenant_id, phone))
        except (RedisError, OSError) as exc:
            raise StateStoreError("falha ao consultar pausa da IA", tenant_id=tenant_id) from exc
        if raw is None:
            return None
        return json.loads(raw.decode() if isinstance(raw, bytes) else raw)

    async def is_paused(self, tenant_id: str, phone: str) -> bool:
        return await self.get(tenant_id, phone) is not None

    async def resume(self, tenant_id: str, phone: str) -> None:
        try:
            await self._redis.delete(self._key(tenant_id, phone))
        except (RedisError, OSError) as exc:
            raise StateStoreError("falha ao retomar IA", tenant_id=tenant_id) from exc

    async def register_bot_outbound(
        self,
        tenant_id: str,
        phone: str,
        *,
        message_id: str | None = None,
        text: str | None = None,
        ttl_seconds: int = 120,
    ) -> None:
        """Registra mensagem enviada pela própria IA para ignorar eco `from_me=True` no webhook."""
        norm_phone = normalize_phone(phone)
        try:
            if message_id:
                key = f"{self._prefix}:echo_id:{tenant_id}:{norm_phone}:{message_id.strip()}"
                await self._redis.set(key, "1", ex=ttl_seconds)
            if text:
                digest = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]
                key = f"{self._prefix}:echo_txt:{tenant_id}:{norm_phone}:{digest}"
                await self._redis.set(key, "1", ex=ttl_seconds)
        except (RedisError, OSError):
            logger.debug("Não foi possível registrar eco de saída para %s", mask_phone(norm_phone))

    async def is_bot_outbound(
        self,
        tenant_id: str,
        phone: str,
        *,
        message_id: str | None = None,
        text: str | None = None,
    ) -> bool:
        """Retorna True se o evento `from_me` corresponde a uma resposta recém-enviada pela IA."""
        norm_phone = normalize_phone(phone)
        try:
            if message_id:
                key = f"{self._prefix}:echo_id:{tenant_id}:{norm_phone}:{message_id.strip()}"
                if await self._redis.get(key) is not None:
                    return True
            if text:
                digest = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]
                key = f"{self._prefix}:echo_txt:{tenant_id}:{norm_phone}:{digest}"
                if await self._redis.get(key) is not None:
                    return True
        except (RedisError, OSError):
            return False
        return False


# --------------------------------------------------------------------------- #
# Serviço de handoff
# --------------------------------------------------------------------------- #
CRMResolver = Callable[[TenantData], CRMConnector | None]


class HandoffService:
    def __init__(
        self,
        store: TenantDataStore,
        pause_registry: AIPauseRegistry | None,
        crm_resolver: CRMResolver,
        *,
        pause_hours: float = 24.0,
        clock: Callable[[], datetime] = utcnow,
        sandbox: SandboxGuard | None = None,
    ) -> None:
        self._store = store
        self._pause = pause_registry
        self._crm_resolver = crm_resolver
        self._pause_hours = pause_hours
        self._clock = clock
        self._sandbox = sandbox
        self._confirmations: list[dict[str, Any]] = []

    async def request_internal_confirmation(
        self,
        lead: LeadProfile,
        *,
        topic: str,
        question: str,
        customer_context: str = "",
    ) -> ToolResult:
        """Registra uma pendência/consulta interna para a equipe SEM pausar a IA e SEM transferir o atendimento."""
        tool = "request_internal_confirmation"
        clean_topic = (topic or "geral").strip()[:120]
        clean_question = (question or "").strip()[:1000]
        clean_context = (customer_context or "").strip()[:500]
        now = self._clock()
        entry: dict[str, Any] = {
            "tenant_id": lead.tenant_id,
            "phone_masked": mask_phone(lead.phone),
            "lead_name": lead.name or "não informado",
            "topic": clean_topic,
            "question": clean_question,
            "customer_context": clean_context,
            "created_at": now.isoformat(),
            "status": "pending",
        }
        self._confirmations.append(entry)
        if len(self._confirmations) > 200:
            self._confirmations = self._confirmations[-200:]
        lead.attributes["last_internal_confirmation"] = f"{clean_topic}: {clean_question}"[:200]
        logger.info(
            "Confirmação interna registrada (sem pausa da IA) topic=%s %s",
            clean_topic,
            lead.log_context(),
        )
        return ToolResult.success(
            tool,
            lead.tenant_id,
            {
                "registered": True,
                "ai_paused": False,
                "topic": clean_topic,
                "question": clean_question,
                "created_at": now.isoformat(),
            },
            instruction=(
                "Pendência interna registrada para verificação da equipe SEM pausar o atendimento. "
                "Informe ao cliente com naturalidade que você deixou esse detalhe específico anotado "
                "para confirmar com a equipe, mas CONTINUE conduzindo o atendimento normalmente no que "
                "já puder ajudar agora."
            ),
        )

    def list_internal_confirmations(self, tenant_id: str | None = None) -> list[dict[str, Any]]:
        items = (
            [c for c in self._confirmations if c.get("tenant_id") == tenant_id]
            if tenant_id
            else list(self._confirmations)
        )
        return list(reversed(items))

    async def trigger_human_handoff(
        self,
        lead: LeadProfile,
        *,
        reason: HandoffReason | str,
        conversation_summary: str,
        suggested_action: str = "",
    ) -> ToolResult:
        tool = "trigger_human_handoff"
        try:
            reason = HandoffReason(reason)
        except ValueError:
            reason = HandoffReason.OTHER
        summary = (conversation_summary or "").strip()[:2000] or "(sem resumo)"
        suggested = (suggested_action or "").strip()[:500]
        errors: list[str] = []

        tenant_data: TenantData | None = None
        try:
            tenant_data = self._store.get(lead.tenant_id)
        except LoboError:
            errors.append("tenant_data")

        # 1) pausa local + compartilhada (antes de qualquer chamada externa)
        lead.mark_human_handoff()
        if reason is HandoffReason.QUALIFIED_CLOSER_READY:
            lead.add_tag(StandardTag.HOT_CLOSER)
        paused_until: datetime | None = None
        if self._pause is not None:
            try:
                paused_until = await self._pause.pause(
                    lead.tenant_id, lead.phone, reason=reason.value, hours=self._pause_hours, now=self._clock()
                )
            except StateStoreError:
                errors.append("pause_store")

        # 2) CRM: nota privada + tag + atribuição (bloqueado em modo Sandbox)
        crm_synced = False
        crm_skipped_reason: str | None = None
        is_sandbox = bool(
            lead.is_sandbox
            or str(lead.attributes.get("is_sandbox") or "").lower() in ("true", "1", "sim")
        )
        if not is_sandbox and self._sandbox is not None:
            try:
                is_sandbox = await self._sandbox.is_sandbox_session(lead.tenant_id, lead.phone)
            except Exception:  # noqa: BLE001
                is_sandbox = False

        allow_sandbox_crm = bool(
            tenant_data is not None
            and (
                (tenant_data.crm.chatwoot is not None and tenant_data.crm.chatwoot.allow_crm_in_sandbox)
                or (tenant_data.crm.ghl is not None and tenant_data.crm.ghl.allow_crm_in_sandbox)
            )
        )

        if is_sandbox and not allow_sandbox_crm:
            lead.is_sandbox = True
            crm_skipped_reason = "sandbox"
            logger.info(
                "Handoff em modo Sandbox: chamada ao CRM suprimida reason=%s %s",
                reason.value,
                lead.log_context(),
            )
        elif tenant_data is not None:
            if is_sandbox and allow_sandbox_crm:
                lead.is_sandbox = True
                logger.info(
                    "Handoff em modo Sandbox autorizado explicitamente (allow_crm_in_sandbox=True) reason=%s %s",
                    reason.value,
                    lead.log_context(),
                )
            try:
                crm = self._crm_resolver(tenant_data)
                if crm is None:
                    errors.append("crm_not_configured")
                else:
                    note = self.build_note(lead, tenant_data, reason, summary, suggested, paused_until)
                    await crm.escalate_to_human(lead, note)
                    crm_synced = True
                    # Onda 3: sincronização opcional no AstraChat Kanban (100% opt-in e não-bloqueante)
                    if getattr(crm, "kanban_enabled", False) and hasattr(crm, "sync_lead_kanban_stage"):
                        try:
                            await crm.sync_lead_kanban_stage(lead, "hot_closer")
                            if getattr(crm, "create_closer_task_on_handoff", True) and hasattr(crm, "create_card_task"):
                                task_title = (
                                    f"Fechamento quente — {lead.name or format_phone_br(lead.phone)}"
                                    if reason is HandoffReason.QUALIFIED_CLOSER_READY
                                    else f"Assumir atendimento ({REASON_LABELS[reason]}) — {lead.name or format_phone_br(lead.phone)}"
                                )
                                await crm.create_card_task(
                                    lead,
                                    title=task_title,
                                    description=suggested or summary,
                                )
                        except Exception as kb_exc:  # noqa: BLE001
                            logger.warning(
                                "Falha não-crítica ao sincronizar Kanban no handoff (%s) %s",
                                type(kb_exc).__name__,
                                lead.log_context(),
                            )
            except LoboError as exc:
                errors.append(f"crm:{type(exc).__name__}")
            except Exception as exc:  # noqa: BLE001 - handoff nunca pode falhar
                logger.exception("Erro inesperado no CRM durante handoff")
                errors.append(f"crm:{type(exc).__name__}")

        # 3) mensagem ao lead
        segment = tenant_data.tenant.segment if tenant_data else Segment.GENERIC
        customer_message = self.customer_message(reason, segment)

        log = logger.warning if errors else logger.info
        log(
            "Handoff humano reason=%s crm_synced=%s crm_skipped=%s errors=%s %s",
            reason.value, crm_synced, crm_skipped_reason, errors, lead.log_context(),
        )
        result_data: dict[str, Any] = {
            "customer_message": customer_message,
            "crm_synced": crm_synced,
            "ai_paused_until": paused_until.isoformat() if paused_until else None,
            "errors": errors,
        }
        if crm_skipped_reason:
            result_data["crm_skipped_reason"] = crm_skipped_reason
        return ToolResult(
            tool=tool,
            tenant_id=lead.tenant_id,
            status=ToolStatus.OK,
            requires_human=True,
            reason=reason.value,
            data=result_data,
            agent_instruction=(
                "Envie ao cliente EXATAMENTE o texto de 'customer_message' e encerre o turno. "
                "A IA está pausada para este contato."
            ),
        )

    @staticmethod
    def customer_message(reason: HandoffReason, segment: Segment) -> str:
        if reason is HandoffReason.CLINICAL_EMERGENCY:
            return EMERGENCY_MESSAGE
        if segment is Segment.PSYCHOLOGY and reason in PSYCHOLOGY_ESCALATION_MESSAGES:
            return PSYCHOLOGY_ESCALATION_MESSAGES[reason]
        return CUSTOMER_MESSAGES.get(reason, CUSTOMER_MESSAGES[HandoffReason.OTHER])

    def build_note(
        self,
        lead: LeadProfile,
        tenant: TenantData,
        reason: HandoffReason,
        summary: str,
        suggested: str,
        paused_until: datetime | None,
    ) -> str:
        """Resumo executivo para o atendente (nota PRIVADA no CRM — telefone completo é permitido aqui)."""
        tz = tenant.tenant.tz
        now = self._clock().astimezone(tz)
        if reason is HandoffReason.QUALIFIED_CLOSER_READY:
            attrs = lead.attributes or {}
            interest_parts = [
                f"{k}={v}"
                for k, v in (
                    ("tamanho", attrs.get("tamanho")),
                    ("tecnologia", attrs.get("tecnologia")),
                    ("firmeza", attrs.get("firmeza")),
                    ("formato", attrs.get("formato_cama")),
                    ("modalidade", attrs.get("modalidade_interesse")),
                    ("publico", attrs.get("publico")),
                    ("idade", attrs.get("idade_paciente")),
                    ("medidas", attrs.get("medidas_interesse")),
                )
                if v
            ]
            loc_parts = [v for v in (attrs.get("bairro"), attrs.get("cidade")) if v]
            temp = attrs.get("_jev_temperature") or "2.8"
            sent = attrs.get("_jev_sentiment") or "enthusiastic_engaged"
            dossier = [
                f"🔥 DOSSIÊ SDR MASTER — LEAD PRONTO PARA CLOSER ({tenant.tenant.display_name})",
                f"• Cliente: {lead.name or 'nome não informado'} | WhatsApp: {format_phone_br(lead.phone)}",
                f"• Interesse / Produto qualificado: {', '.join(interest_parts) if interest_parts else 'ver resumo abaixo'}",
                f"• Localização / Entrega: {', '.join(loc_parts) if loc_parts else 'não informada'}",
                f"• Termômetro JEV: temperatura={temp}/3.0 | sentimento={sent}",
                f"• Resumo da negociação: {summary}",
                f"• Próximo passo recomendado ao Closer: {suggested or 'Confirmar forma de pagamento (Pix/cartão) e concluir o pedido imediatamente.'}",
            ]
            if lead.source:
                dossier.append(f"• Origem: {lead.source}")
            if lead.tags:
                dossier.append(f"• Tags: {', '.join(lead.tags)}")
            dossier.append(f"• Registrado em: {now:%d/%m/%Y %H:%M} ({tenant.tenant.timezone})")
            if paused_until:
                dossier.append(f"⏸️ IA pausada para este contato até {paused_until.astimezone(tz):%d/%m %H:%M}.")
            else:
                dossier.append("⏸️ IA pausada para este contato.")
            return "\n".join(dossier)

        header = (
            "🚨 URGENTE — POSSÍVEL EMERGÊNCIA CLÍNICA. Contato imediato recomendado."
            if reason is HandoffReason.CLINICAL_EMERGENCY
            else "🤖➡️👤 Transferência para atendimento humano"
        )
        lines = [
            header,
            f"Motivo: {REASON_LABELS[reason]}",
            f"Lead: {lead.name or 'nome não informado'} — {format_phone_br(lead.phone)}",
            f"Resumo: {summary}",
        ]
        if suggested:
            lines.append(f"Ação sugerida: {suggested}")
        if lead.attributes:
            collected = "; ".join(f"{k}: {v}" for k, v in sorted(lead.attributes.items()))
            lines.append(f"Dados coletados: {collected}")
        if lead.source:
            lines.append(f"Origem: {lead.source}")
        if lead.tags:
            lines.append(f"Tags: {', '.join(lead.tags)}")
        lines.append(f"Registrado em: {now:%d/%m/%Y %H:%M} ({tenant.tenant.timezone})")
        if paused_until:
            lines.append(f"⏸️ IA pausada para este contato até {paused_until.astimezone(tz):%d/%m %H:%M}.")
        else:
            lines.append("⏸️ IA pausada para este contato.")
        return "\n".join(lines)

