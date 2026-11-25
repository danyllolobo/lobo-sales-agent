"""Suíte de Regressão — Auditoria Conversa #103 (Companhia dos Sonhos), Follow-up Concorrente e Scanner Anti-IA.

Valida:
1. Reprodução ponta a ponta dos 4 turnos reais da lead Joyce na Companhia dos Sonhos:
   - T1 ('olá'): saudação natural sem 'Sou o consultor aqui da loja' e apenas 1 pergunta.
   - T2 ('Quero um colchão solteirao'): sem 'cadastrado', sem despejar card/preço de Solteiro 88x188 esgotado,
     sem repetir o nome 'Joyce' e fazendo pivô consultivo humano.
   - T3 ('Pode ser o king'): descoberta ativa ANTES de despejar preços (sem 'R$' e sem 'aconchego'), sem repetir 'Joyce'.
   - T4 ('Quero um modelo mais firme'): recomenda Colchão Ortopédico D45 Premium King (R$ 3.699,00 / R$ 3.514,05),
     conduz ao fechamento (bairro/entrega grátis ou visita à loja) e ZERO falso handoff PRICE_UNAVAILABLE.
2. Zero falso handoff quando LLM cita preço já validado na mesma conversa (memória de sessão e auto-recuperação).
3. Blindagem contra colisão do Follow-up quando há mensagem pendente no buffer de debounce ou inbound recente.
4. `get_realtime_price` com item/variante inexistente retorna `requires_human=False`.
5. Scanner Anti-IA determinístico em templates e respostas simuladas.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import fakeredis
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable

from src.agent.followup import FollowUpService, build_followup_message
from src.agent.graph import LeadConversationStore, SalesAgentRunner
from src.agent.nodes import DeterministicSalesChatModel
from src.agent.prompts import CORE_GOVERNANCE_RULES, HUMAN_PERSONA_RULES
from src.buffer.message_queue import MessageBuffer
from src.config import PROJECT_ROOT, Settings
from src.core.schemas import (
    FollowUpStep,
    IncomingMessage,
    LeadProfile,
    LeadStatus,
    MessageBatch,
    Provider,
    Segment,
)
from src.gateways.base import SendResult, WhatsAppGateway
from src.tools.calendar import CalendarService, InMemoryBookingRepository
from src.tools.catalog import CatalogService
from src.tools.handoff import (
    CUSTOMER_MESSAGES,
    PSYCHOLOGY_ESCALATION_MESSAGES,
    AIPauseRegistry,
    HandoffService,
)
from src.tools.tenant_data import JsonTenantDataStore

TENANTS_DIR = PROJECT_ROOT / "data" / "tenants"
NOW = datetime(2026, 11, 25, 13, 47, tzinfo=UTC)
JOYCE_PHONE = "5591988881103"

SKU_CODE_RE = re.compile(r"\b(?:CS|VZ|SP|LB)-[A-Z0-9-]+\b")

BANNED_AI_PATTERNS: tuple[str, ...] = (
    "cadastrado",
    "aconchego",
    "em resumo",
    "não apenas",
    "nao apenas",
    "sou o consultor aqui da loja",
    "orçamento personalizado certinho",
    "orcamento personalizado certinho",
    "showroom incrível",
    "showroom incrivel",
    "compreendo perfeitamente",
    "temporariamente sem unidades",
    "no momento este modelo está temporariamente",
    "**",
    "—",
    "[demo]",
)


class _DummyGw(WhatsAppGateway):
    provider = Provider.WAHA

    def __init__(self) -> None:
        super().__init__("https://waha.example.com", "k", default_session="LoboAds")
        self.sent: list[Any] = []

    def parse_webhook(self, tenant_id, payload):  # pragma: no cover
        raise NotImplementedError

    def verify_signature(self, body, headers):  # pragma: no cover
        return True

    def _auth_headers(self) -> dict[str, str]:
        return {}

    async def set_typing(self, session_id: str, to: str, typing: bool = True) -> None:
        return None

    async def mark_seen(self, session_id: str, to: str, message_ids: list[str]) -> None:
        return None

    async def send_message(self, message) -> SendResult:
        self.sent.append(message)
        return SendResult(provider=self.provider, message_id=f"OUT_{len(self.sent)}")

    async def download_media(self, message: IncomingMessage) -> bytes:  # pragma: no cover
        return b""


@pytest.fixture
def store() -> JsonTenantDataStore:
    return JsonTenantDataStore(TENANTS_DIR, allow_demo=True)


@pytest.fixture
async def fake_redis():
    r = fakeredis.FakeAsyncRedis(decode_responses=True)
    try:
        yield r
    finally:
        await r.aclose()


def _runner(
    store: JsonTenantDataStore,
    redis,
    *,
    llm: BaseChatModel | None = None,
    clock=lambda: NOW,
) -> tuple[SalesAgentRunner, LeadConversationStore, AIPauseRegistry]:
    pause = AIPauseRegistry(redis)
    conv = LeadConversationStore(redis)
    runner = SalesAgentRunner(
        store=store,
        catalog=CatalogService(store, clock=clock),
        calendar=CalendarService(store, InMemoryBookingRepository(), clock=clock),
        handoff=HandoffService(store, pause, lambda _t: None, clock=clock),
        pause_registry=pause,
        conversation_store=conv,
        llm=llm or DeterministicSalesChatModel(),
        settings=Settings(_env_file=None, redis_backend="fake", allow_demo_data=True),
        clock=clock,
    )
    return runner, conv, pause


def _batch(
    tenant_id: str,
    text: str,
    *,
    phone: str = JOYCE_PHONE,
    name: str | None = "Joyce",
    msg_id: str = "m1",
    now: datetime = NOW,
) -> MessageBatch:
    return MessageBatch(
        tenant_id=tenant_id,
        session_id="LoboAds",
        contact_phone=phone,
        messages=[
            IncomingMessage(
                message_id=msg_id,
                tenant_id=tenant_id,
                provider=Provider.WAHA,
                session_id="LoboAds",
                contact_phone=phone,
                contact_name=name,
                text=text,
                timestamp=now,
            )
        ],
        first_received_at=now,
        flushed_at=now,
    )


def _assert_clean_human_ptbr(text: str, *, allow_skus: bool = False) -> None:
    lower = text.lower()
    for pat in BANNED_AI_PATTERNS:
        assert pat not in lower, f"Padrão banido encontrado ({pat!r}) em:\n{text}"
    if not allow_skus:
        skus = SKU_CODE_RE.findall(text)
        assert not skus, f"Código interno SKU vazou para o cliente ({skus}) em:\n{text}"


# =========================================================================== #
# 1. Reprodução E2E dos 4 turnos da Conversa #103 (Joyce — Companhia dos Sonhos)
# =========================================================================== #
async def test_conv103_four_turns_end_to_end_human_closer(store: JsonTenantDataStore, fake_redis):
    runner, _conv, pause = _runner(store, fake_redis)

    # T1: "olá"
    t1 = await runner.handle_batch(_batch("companhia-dos-sonhos", "olá", msg_id="j1"))
    assert t1.human_handoff_requested is False
    assert t1.reply_text is not None
    _assert_clean_human_ptbr(t1.reply_text)
    assert "joyce" in t1.reply_text.lower()
    assert t1.reply_text.count("?") == 1

    # T2: "Quero um colchão solteirao"
    t2 = await runner.handle_batch(_batch("companhia-dos-sonhos", "Quero um colchão solteirao", msg_id="j2"))
    assert t2.human_handoff_requested is False
    assert t2.reply_text is not None
    _assert_clean_human_ptbr(t2.reply_text)
    assert "899,00" not in t2.reply_text  # NÃO despeja card/preço do solteiro 88x188 esgotado como se fosse solteirão
    assert "88x188" not in t2.reply_text
    assert "joyce" not in t2.reply_text.lower()  # não repete o nome em todo turno
    assert "casal" in t2.reply_text.lower() or "fábrica" in t2.reply_text.lower()

    # T3: "Pode ser o king" -> confirma pronta-entrega e faz descoberta ANTES de despejar preços
    t3 = await runner.handle_batch(_batch("companhia-dos-sonhos", "Pode ser o king", msg_id="j3"))
    assert t3.human_handoff_requested is False
    assert t3.reply_text is not None
    _assert_clean_human_ptbr(t3.reply_text)
    assert "R$" not in t3.reply_text
    assert "joyce" not in t3.reply_text.lower()
    assert "king" in t3.reply_text.lower()
    assert "firme" in t3.reply_text.lower()
    assert "molas ensacadas" in t3.reply_text.lower()

    # T4: "Quero um modelo mais firme" -> recomenda D45 King com valores oficiais e puxa fechamento (zero handoff!)
    t4 = await runner.handle_batch(_batch("companhia-dos-sonhos", "Quero um modelo mais firme", msg_id="j4"))
    assert t4.human_handoff_requested is False
    assert t4.handoff_reason is None
    assert await pause.is_paused("companhia-dos-sonhos", JOYCE_PHONE) is False
    assert t4.reply_text is not None
    _assert_clean_human_ptbr(t4.reply_text)
    assert "Colchão Ortopédico D45 Premium King" in t4.reply_text
    assert "R$ 3.699,00" in t4.reply_text
    assert "10x de R$ 369,90 sem juros" in t4.reply_text
    assert "R$ 3.514,05" in t4.reply_text
    assert "bairro" in t4.reply_text.lower() or "tavares bastos" in t4.reply_text.lower()


# =========================================================================== #
# 2. Memória de preços na sessão + Auto-recuperação com contexto do lead
# =========================================================================== #
async def test_conv103_turn4_llm_citing_session_price_without_new_tool_call_never_handoffs(
    store: JsonTenantDataStore,
    fake_redis,
):
    """Mesmo se o LLM responder o Turno 4 citando os valores já vistos na conversa SEM chamar
    `search_catalog` novamente no turno atual, `_authorized_prices_session` deve validar
    `R$ 3.699,00`, `R$ 369,90` e `R$ 3.514,05` e JAMAIS acionar `PRICE_UNAVAILABLE`.
    """

    class _SessionMemoryLLM(BaseChatModel):
        bound_tools: list = []

        @property
        def _llm_type(self) -> str:
            return "session-memory-llm"

        def bind_tools(self, tools, **kwargs) -> Runnable:
            clone = _SessionMemoryLLM()
            clone.bound_tools = list(tools)
            return clone

        def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

        async def _agenerate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
            from langchain_core.messages import ToolMessage

            last_human = next((m for m in reversed(messages) if m.type == "human"), None)
            txt = str(last_human.content) if last_human else ""
            tools_after_human: list[ToolMessage] = []
            for m in reversed(messages):
                if m.type == "human":
                    break
                if isinstance(m, ToolMessage):
                    tools_after_human.append(m)

            if "king" in txt.lower() and not tools_after_human:
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content="",
                                tool_calls=[{"id": "c_king", "name": "search_catalog", "args": {"query": "king"}}],
                            )
                        )
                    ]
                )
            if "king" in txt.lower():
                return ChatResult(
                    generations=[
                        ChatGeneration(
                            message=AIMessage(
                                content=(
                                    "No King temos o Colchão Molas Ensacadas Prime King (R$ 4.299,00) e o "
                                    "Colchão Ortopédico D45 Premium King (R$ 3.699,00). Qual você prefere?"
                                )
                            )
                        )
                    ]
                )
            # No turno seguinte ("Quero um modelo mais firme"), responde direto sem emitir tool_calls!
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content=(
                                "Boa escolha! O Colchão Ortopédico D45 Premium King tem espuma firme D45 pra coluna "
                                "e sai por *R$ 3.699,00* em até 10x de R$ 369,90 sem juros (ou R$ 3.514,05 à vista no Pix). "
                                "Você mora em qual bairro pra eu confirmar a entrega grátis?"
                            )
                        )
                    )
                ]
            )

    runner, _conv, pause = _runner(store, fake_redis, llm=_SessionMemoryLLM())
    phone = "5591987771103"

    r_t3 = await runner.handle_batch(_batch("companhia-dos-sonhos", "Quais modelos king vocês têm?", phone=phone, msg_id="m1"))
    assert r_t3.human_handoff_requested is False
    assert "3699,00" in (r_t3.lead.attributes.get("_authorized_prices_session") or "")

    r_t4 = await runner.handle_batch(_batch("companhia-dos-sonhos", "Quero um modelo mais firme", phone=phone, msg_id="m2"))
    assert r_t4.human_handoff_requested is False
    assert r_t4.handoff_reason is None
    assert await pause.is_paused("companhia-dos-sonhos", phone) is False
    assert "R$ 3.699,00" in (r_t4.reply_text or "")

    # Auto-recuperação com atributos do lead mesmo se `_authorized_prices_session` estiver vazio:
    class _ColdStartFirmLLM(_SessionMemoryLLM):
        async def _agenerate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content=(
                                "O Colchão Ortopédico D45 Premium King sai por *R$ 3.699,00* "
                                "(ou R$ 3.514,05 à vista). Qual o seu bairro?"
                            )
                        )
                    )
                ]
            )

    runner2, conv2, pause2 = _runner(store, fake_redis, llm=_ColdStartFirmLLM())
    phone2 = "5591986661103"
    seed_lead = LeadProfile(
        tenant_id="companhia-dos-sonhos",
        phone=phone2,
        name="Joyce",
        status=LeadStatus.QUALIFIED,
        attributes={"tamanho": "king"},
    )
    await conv2.save(seed_lead, [])
    r_cold = await runner2.handle_batch(
        _batch("companhia-dos-sonhos", "Quero um modelo mais firme", phone=phone2, msg_id="m_cold")
    )
    assert r_cold.human_handoff_requested is False
    assert await pause2.is_paused("companhia-dos-sonhos", phone2) is False
    assert "R$ 3.699,00" in (r_cold.reply_text or "")


# =========================================================================== #
# 3. Blindagem contra colisão do Follow-up com buffer de debounce / inbound recente
# =========================================================================== #
async def test_followup_never_collides_with_pending_debounce_buffer_or_recent_inbound(
    tmp_path: Path,
    fake_redis,
):
    for src_file in TENANTS_DIR.glob("*.json"):
        (tmp_path / src_file.name).write_text(src_file.read_text(encoding="utf-8"), encoding="utf-8")
    store = JsonTenantDataStore(tmp_path, allow_demo=True)
    td = store.get("companhia-dos-sonhos")
    store.save(
        td.model_copy(
            update={
                "tenant": td.tenant.model_copy(
                    update={
                        "followup_enabled": True,
                        "followup_steps": [FollowUpStep(step=1, delay_minutes=1, label="1º", strategy="warm_check")],
                    }
                )
            }
        )
    )

    conv = LeadConversationStore(fake_redis)
    pause = AIPauseRegistry(fake_redis)
    gw = _DummyGw()
    buffer = MessageBuffer(fake_redis, silence_seconds=5.0, max_window_seconds=12.0)

    try:
        # Caso A: última resposta salva da IA foi há 10 min, mas cliente acabou de mandar "Pode ser o king" no buffer!
        phone_buf = "5591985550001"
        lead_a = LeadProfile(
            tenant_id="companhia-dos-sonhos",
            phone=phone_buf,
            name="Joyce",
            status=LeadStatus.IN_PROGRESS,
            last_interaction_at=NOW - timedelta(minutes=10),
            attributes={"_wa_provider": "waha", "_wa_session": "LoboAds"},
        )
        await conv.save(
            lead_a,
            [AIMessage(content="Precisa ser essa medida mesmo ou um casal já caberia?")],
        )
        await buffer.push_message(
            "companhia-dos-sonhos",
            "LoboAds",
            phone_buf,
            IncomingMessage(
                message_id="buf_1",
                tenant_id="companhia-dos-sonhos",
                provider=Provider.WAHA,
                session_id="LoboAds",
                contact_phone=phone_buf,
                contact_name="Joyce",
                text="Pode ser o king",
                timestamp=NOW,
            ),
            schedule=False,
        )

        # Caso B: sem buffer ativo, mas webhook registrou inbound há 2 segundos (_last_inbound_at > _last_outbound_at)
        phone_inb = "5591985550002"
        lead_b = LeadProfile(
            tenant_id="companhia-dos-sonhos",
            phone=phone_inb,
            name="Maria",
            status=LeadStatus.IN_PROGRESS,
            last_interaction_at=NOW - timedelta(minutes=10),
            attributes={"_last_outbound_at": (NOW - timedelta(minutes=10)).isoformat()},
        )
        await conv.save(lead_b, [AIMessage(content="Qual medida você procura?")])
        await conv.mark_inbound_received("companhia-dos-sonhos", phone_inb, NOW - timedelta(seconds=2))

        fu = FollowUpService(
            store=store,
            conversation_store=conv,
            pause_registry=pause,
            gateway_resolver=lambda _p: gw,
            buffer=buffer,
            clock=lambda: NOW,
        )
        sweep = await fu.run_sweep(tenant_id="companhia-dos-sonhos", dry_run=False)
        assert sweep["eligible_count"] == 0
        assert sweep["sent_count"] == 0
        assert gw.sent == []
        reasons = {s["reason"] for s in sweep["skipped"]}
        assert "active_buffer_or_turn_lock" in reasons
        assert "recent_inbound_pending_reply" in reasons
    finally:
        await buffer.aclose()


# =========================================================================== #
# 4. `get_realtime_price` com código/variante inexistente NUNCA força handoff
# =========================================================================== #
async def test_get_realtime_price_missing_item_or_variant_does_not_require_human(store: JsonTenantDataStore):
    cat = CatalogService(store, clock=lambda: NOW)

    miss_item = await cat.get_realtime_price("companhia-dos-sonhos", "CS-NAO-EXISTE")
    assert miss_item.ok is False
    assert miss_item.requires_human is False
    assert miss_item.reason == "item_not_found"

    miss_var = await cat.get_realtime_price("companhia-dos-sonhos", "CS-ORT-KING", variant="com-bau")
    assert miss_var.ok is False
    assert miss_var.requires_human is False
    assert miss_var.reason == "variant_not_found"

    on_req = await cat.get_realtime_price("splash-piscinas", "SP-AQC-SOLAR")
    assert on_req.ok is False
    assert on_req.requires_human is True
    assert on_req.reason == "price_on_request"


# =========================================================================== #
# 5. Scanner Anti-IA determinístico em prompts, templates, JSONs e simulações
# =========================================================================== #
async def test_anti_ai_slop_scanner_across_templates_and_simulated_turns(
    store: JsonTenantDataStore,
    fake_redis,
):
    # 1. Zero negrito markdown duplo em prompts/templates e debounce rápido nos tenants auditados
    assert "**" not in f"{HUMAN_PERSONA_RULES}\n{CORE_GOVERNANCE_RULES}"

    cs_raw = json.loads((TENANTS_DIR / "companhia-dos-sonhos.json").read_text(encoding="utf-8"))
    vz_raw = json.loads((TENANTS_DIR / "vizzu.json").read_text(encoding="utf-8"))
    assert cs_raw["tenant"]["debounce_silence_seconds"] <= 5.0
    assert vz_raw["tenant"]["debounce_silence_seconds"] <= 5.0

    for tid in store.tenant_ids():
        td = store.get(tid)
        for val in td.business_info.values():
            _assert_clean_human_ptbr(val)
        assert "**" not in (td.tenant.custom_instructions or "")

    # 2. Mensagens de handoff e todos os templates de follow-up (todos segmentos e etapas)
    for msg in (*CUSTOMER_MESSAGES.values(), *PSYCHOLOGY_ESCALATION_MESSAGES.values()):
        _assert_clean_human_ptbr(msg)

    steps = [
        FollowUpStep(step=1, delay_minutes=5, label="1º", strategy="warm_check"),
        FollowUpStep(step=2, delay_minutes=1440, label="2º", strategy="value_reinforce"),
        FollowUpStep(step=3, delay_minutes=4320, label="3º", strategy="objection_break"),
        FollowUpStep(step=4, delay_minutes=10080, label="4º", strategy="breakup"),
    ]
    sample_lead = LeadProfile(
        tenant_id="companhia-dos-sonhos",
        phone=JOYCE_PHONE,
        name="Joyce",
        attributes={"tamanho": "king"},
    )
    for seg in (Segment.MATTRESS, Segment.PSYCHOLOGY, Segment.POOLS, Segment.GENERIC):
        for st in steps:
            fu_text = build_followup_message(sample_lead, "Empresa Teste", seg, step=st)
            _assert_clean_human_ptbr(fu_text)
            if seg is Segment.MATTRESS:
                assert "qual medida fica melhor" not in fu_text.lower()

    # 3. Turnos simulados nos clientes reais
    runner, _conv, _pause = _runner(store, fake_redis)
    for tenant_id, prompt_text in (
        ("companhia-dos-sonhos", "olá"),
        ("companhia-dos-sonhos", "Achei caro"),
        ("vizzu", "Olá! Quero saber sobre avaliação neuropsicológica para meu filho"),
        ("splash-piscinas", "Oi, queria orçamento de piscina"),
        ("loboads", "Olá"),
    ):
        res = await runner.handle_batch(
            _batch(tenant_id, prompt_text, phone=f"5591999{len(prompt_text):06d}", msg_id=f"scan_{tenant_id}_{len(prompt_text)}")
        )
        assert res.reply_text
        _assert_clean_human_ptbr(res.reply_text)
