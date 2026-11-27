"""Testes da Onda 3 (AstraChat Kanban REST API) + correções UX da conversa real (mídia, citações, agendamento e encerramento de follow-up)."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import fakeredis.aioredis
import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage

from main import create_app
from src.agent.followup import FollowUpService, build_followup_message
from src.agent.graph import AIPauseRegistry, LeadConversationStore, SalesAgentRunner
from src.agent.nodes import (
    AgentNodes,
    DeterministicSalesChatModel,
    _build_turn_media_plan,
    _has_scheduling_signal,
    _last_ai_offered_slots,
)
from src.config import Settings
from src.core.schemas import (
    FollowUpStep,
    IncomingMessage,
    LeadProfile,
    LeadStatus,
    MessageBatch,
    MessageType,
    OutgoingMessage,
    Provider,
    Segment,
    StandardTag,
)
from src.crm import create_crm
from src.crm.chatwoot import ChatwootConnector
from src.gateways.base import SendResult
from src.gateways.waha import WahaGateway
from src.tools.calendar import CalendarService, InMemoryBookingRepository
from src.tools.catalog import CatalogService
from src.tools.handoff import HandoffReason, HandoffService
from src.tools.results import ToolResult
from src.tools.tenant_data import ChatwootTenantConfig, JsonTenantDataStore

TENANTS_DIR = Path(__file__).resolve().parent.parent / "data" / "tenants"
NOW = datetime(2026, 11, 27, 10, 0, tzinfo=ZoneInfo("America/Belem"))


class _RecordingGateway:
    default_session = "default"

    def __init__(self) -> None:
        self.sent: list[OutgoingMessage] = []
        self._seq = 0

    async def mark_seen(self, *_a: Any, **_kw: Any) -> None:
        pass

    async def mark_played(self, *_a: Any, **_kw: Any) -> None:
        pass

    async def set_typing(self, *_a: Any, **_kw: Any) -> None:
        pass

    async def react(self, *_a: Any, **_kw: Any) -> None:
        pass

    async def deliver(self, message: OutgoingMessage) -> SendResult:
        self._seq += 1
        self.sent.append(message)
        return SendResult(
            provider=message.provider,
            message_id=f"true_{message.contact_phone}@c.us_MSG{self._seq:03d}",
        )


# --------------------------------------------------------------------------- #
# Parte I — Mídia, Citação de Foto/Vídeo/Texto, Agendamento Curto e Follow-up
# --------------------------------------------------------------------------- #
def test_media_plan_blocked_on_two_models_comparison_and_conceptual_question() -> None:
    lead = LeadProfile(tenant_id="companhia-dos-sonhos", phone="5591982054450", name="Danyllo")
    tool_res = ToolResult.success(
        "search_catalog",
        "companhia-dos-sonhos",
        {
            "results": [
                {
                    "item_id": "CS-ENS-CASAL",
                    "name": "Colchão Molas Ensacadas Prime Casal",
                    "in_stock": True,
                    "price_available": True,
                    "images": ["/media/catalog/companhia-dos-sonhos/img1.jpg"],
                    "videos": ["/media/catalog/companhia-dos-sonhos/vid1.mp4"],
                },
                {
                    "item_id": "CS-ESP-CASAL",
                    "name": "Colchão Espuma D33 Casal",
                    "in_stock": True,
                    "price_available": True,
                    "images": [],
                    "videos": [],
                },
            ]
        },
    )

    # 1) Comparação com 2 modelos -> NÃO envia fotos de apenas 1 deles
    reply_two = (
        "*Colchão Molas Ensacadas Prime Casal*\nR$ 2.899,00\n\n"
        "*Colchão Espuma D33 Casal*\nR$ 1.299,00\n\nQual você prefere?"
    )
    assert _build_turn_media_plan(lead, [tool_res], reply_two) is None

    # 2) Explicação conceitual ("Qual a diferença?") sem preço -> NÃO envia fotos
    reply_concept = (
        "O Colchão Molas Ensacadas Prime Casal é mais alto e não balança quando a outra pessoa se mexe. "
        "Qual estilo combina mais com você?"
    )
    assert _build_turn_media_plan(lead, [tool_res], reply_concept) is None

    # 3) Apresentação focada de 1 único produto com preço -> envia fotos + vídeo normalmente
    reply_single = "*Colchão Molas Ensacadas Prime Casal*\n💵 *À vista:* R$ 2.754,05\n💳 *No cartão:* R$ 2.899,00"
    plan = _build_turn_media_plan(lead, [tool_res], reply_single)
    assert plan is not None
    assert plan.item_id == "CS-ENS-CASAL"
    assert len(plan.images) == 1 and len(plan.videos) == 1


def test_quoted_image_video_and_text_resolution_waha_and_runner() -> None:
    gw = WahaGateway("https://waha.example.com", "secret", default_session="default")
    lead = LeadProfile(tenant_id="companhia-dos-sonhos", phone="5591982054450", name="Danyllo")

    # Simula envio anterior de foto, vídeo e texto registrados pelo runner
    SalesAgentRunner._record_outbound_msg(
        lead,
        "true_5591982054450@c.us_IMG999",
        {"type": "image", "item_id": "CS-ENS-CASAL", "item_name": "Colchão Molas Ensacadas Prime Casal"},
    )
    SalesAgentRunner._record_outbound_msg(
        lead,
        "true_5591982054450@c.us_VID777",
        {"type": "video", "item_id": "CS-ENS-CASAL", "item_name": "Colchão Molas Ensacadas Prime Casal"},
    )
    SalesAgentRunner._record_outbound_msg(
        lead,
        "true_5591982054450@c.us_TXT555",
        {"type": "text", "preview": "Temos o Prime Casal montado no showroom da Marambaia."},
    )
    lead.attributes["_last_sent_media_title"] = "Colchão Molas Ensacadas Prime Casal"

    # Webhook WAHA citando a foto pelo stanzaId curto (sem caption)
    payload_img = {
        "event": "message",
        "session": "default",
        "payload": {
            "id": "false_5591982054450@c.us_IN01",
            "from": "5591982054450@c.us",
            "fromMe": False,
            "body": "Qual é esse?",
            "timestamp": int(NOW.timestamp()),
            "_data": {
                "quotedStanzaID": "IMG999",
                "quotedMsg": {"type": "image"},
            },
        },
    }
    parsed = gw.parse_webhook("companhia-dos-sonhos", payload_img)
    assert len(parsed.messages) == 1
    msg = parsed.messages[0]
    assert msg.quoted_message_id == "IMG999"
    assert msg.quoted_type == "image"

    batch = MessageBatch(
        tenant_id="companhia-dos-sonhos",
        contact_phone="5591982054450",
        session_id="default",
        messages=[msg],
        first_received_at=NOW,
        flushed_at=NOW,
    )
    enriched = SalesAgentRunner._enrich_batch_quoted_context(batch, lead)
    assert "Colchão Molas Ensacadas Prime Casal" in enriched.combined_text
    assert "foto" in enriched.combined_text.lower()
    assert "Qual é esse?" in enriched.combined_text

    # Webhook citando vídeo com ID desconhecido -> cai no fallback `_last_sent_media_title`
    payload_vid = {
        "event": "message",
        "session": "default",
        "payload": {
            "id": "false_5591982054450@c.us_IN02",
            "from": "5591982054450@c.us",
            "fromMe": False,
            "body": "Esse tem pronta entrega?",
            "timestamp": int(NOW.timestamp()),
            "_data": {
                "quotedStanzaID": "OUTRO_ID_ENGINE",
                "quotedMsg": {"type": "video"},
            },
        },
    }
    parsed_vid = gw.parse_webhook("companhia-dos-sonhos", payload_vid)
    batch_vid = MessageBatch(
        tenant_id="companhia-dos-sonhos",
        contact_phone="5591982054450",
        session_id="default",
        messages=[parsed_vid.messages[0]],
        first_received_at=NOW,
        flushed_at=NOW,
    )
    enriched_vid = SalesAgentRunner._enrich_batch_quoted_context(batch_vid, lead)
    assert "vídeo" in enriched_vid.combined_text.lower()
    assert "Colchão Molas Ensacadas Prime Casal" in enriched_vid.combined_text


@pytest.mark.asyncio
async def test_short_time_booking_and_followup_stops_after_conclusive_conversation() -> None:
    assert _has_scheduling_signal("Pode ser 9h") is True
    assert _has_scheduling_signal("às 14h30") is True
    assert _last_ai_offered_slots(
        [AIMessage(content="Tenho estes dois horários livres pra te receber: sábado, 28/11 às 09:00 ou às 12:00. Qual fica melhor?")]
    ) is True

    lead = LeadProfile(tenant_id="companhia-dos-sonhos", phone="5591982054450", name="Danyllo")

    # 1) Confirmação de horário no texto -> para follow-up e marca VISIT_SCHEDULED
    reason1, status1 = AgentNodes._detect_followup_stop_reason(
        "Pode ser 9h",
        "Perfeito, Danyllo! Deixei seu nome e o horário de amanhã, sábado (28/11), às 9h anotados aqui pra confirmar com a equipe da loja.",
        lead,
    )
    assert reason1 == "visit_scheduled"
    assert status1 is LeadStatus.VISIT_SCHEDULED

    # 2) Encerramento cordial ("Não não. Só isso. Obrigado" -> "Por nada... Até amanhã!")
    reason2, _ = AgentNodes._detect_followup_stop_reason(
        "Não não. Só isso. Obrigado",
        "Por nada, Danyllo! Qualquer coisa que precisar antes de ir, é só chamar aqui. Até amanhã! 😊",
        lead,
    )
    assert reason2 == "conversation_concluded"

    # 3) Retorno futuro ("Vou retornar mês que vem")
    reason3, _ = AgentNodes._detect_followup_stop_reason(
        "Obrigado, vou retornar mês que vem quando receber",
        "Sem problemas! Quando quiser retomar mês que vem é só chamar por aqui.",
        lead,
    )
    assert reason3 == "deferred_by_lead"

    # 4) FollowUpService bloqueia lead com tag `sem_followup` mesmo com status QUALIFIED
    fake_redis = fakeredis.aioredis.FakeRedis()
    store = JsonTenantDataStore(TENANTS_DIR, allow_demo=True)
    conv = LeadConversationStore(fake_redis)
    pause = AIPauseRegistry(fake_redis)
    gw = _RecordingGateway()

    tagged_lead = LeadProfile(
        tenant_id="companhia-dos-sonhos",
        phone="5591982054450",
        name="Danyllo",
        status=LeadStatus.QUALIFIED,
        tags=[StandardTag.NO_FOLLOWUP.value],
        last_interaction_at=NOW - timedelta(hours=3),
    )
    await conv.save(tagged_lead, [HumanMessage(content="Só isso, obrigado"), AIMessage(content="Por nada! Até amanhã!")])

    fu = FollowUpService(
        store=store,
        conversation_store=conv,
        pause_registry=pause,
        gateway_resolver=lambda _p: gw,
        clock=lambda: NOW,
    )
    res = await fu.run_sweep(tenant_id="companhia-dos-sonhos", force=True)
    assert res["sent_count"] == 0
    assert any(s["reason"] == "followup_cancelled" for s in res["skipped"])
    await fake_redis.aclose()


def test_followup_step1_natural_warm_check_message() -> None:
    lead = LeadProfile(
        tenant_id="companhia-dos-sonhos",
        phone="5591982054450",
        name="Danyllo",
        attributes={"tamanho": "casal"},
    )
    history = [
        AIMessage(content="*Colchão Molas Ensacadas Prime Casal*\n\nCASAL\n\n💵 *À vista:* R$ 2.754,05"),
    ]
    step1 = FollowUpStep(step=1, delay_minutes=30, label="1º Toque", strategy="warm_check")
    msg = build_followup_message(lead, "Companhia dos Sonhos", Segment.MATTRESS, step=step1, history=history)
    assert "última mensagem" in msg.lower()
    assert "dúvida" in msg.lower()
    assert "Colchão Molas Ensacadas Prime Casal" in msg


# --------------------------------------------------------------------------- #
# Parte II — Onda 3: AstraChat Kanban REST API (Opt-in, Sandbox, Ciclo, Admin)
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_kanban_opt_in_disabled_and_sandbox_make_zero_http_calls() -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        return httpx.Response(200, json={"data": {}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    stage_map = {"new_lead": 10, "qualifying": 11, "hot_closer": 12, "nurturing": 13, "lost": 14}

    # 1) kanban_enabled=False -> ZERO requisições
    conn_off = ChatwootConnector(
        "https://chatcrm.loboads.top",
        "tok_test",
        account_id=8,
        kanban_enabled=False,
        kanban_stage_map=stage_map,
        client=client,
    )
    lead_prod = LeadProfile(
        tenant_id="companhia-dos-sonhos",
        phone="5591988887777",
        name="Maria",
        crm_contact_id="100",
        crm_conversation_id="200",
    )
    assert await conn_off.ensure_kanban_card(lead_prod) is None
    assert await conn_off.sync_lead_kanban_stage(lead_prod, "new_lead") is False
    await conn_off.add_card_item(lead_prod, title="Colchão Prime", value_cents=289900)
    await conn_off.create_card_task(lead_prod, title="Ligar pro cliente")
    await conn_off.enroll_in_sequence(lead_prod, 5)
    assert calls == []

    # 2) is_sandbox=True mesmo com kanban_enabled=True -> ZERO requisições
    conn_on = ChatwootConnector(
        "https://chatcrm.loboads.top",
        "tok_test",
        account_id=8,
        kanban_enabled=True,
        kanban_stage_map=stage_map,
        nurturing_sequence_id=5,
        client=client,
    )
    lead_sb = LeadProfile(
        tenant_id="companhia-dos-sonhos",
        phone="5591988887777",
        name="Tester Sandbox",
        crm_contact_id="100",
        crm_conversation_id="200",
        is_sandbox=True,
    )
    assert await conn_on.ensure_kanban_card(lead_sb) is None
    assert await conn_on.sync_lead_kanban_stage(lead_sb, "qualifying") is False
    await conn_on.add_card_item(lead_sb, title="Colchão Prime", value_cents=289900)
    await conn_on.create_card_task(lead_sb, title="Closer task")
    await conn_on.enroll_in_sequence(lead_sb, 5)
    assert calls == []

    # 3) allow_crm_in_sandbox=True (opt-in explícito para conta de teste) libera a escrita mesmo com is_sandbox=True
    conn_sb_ok = ChatwootConnector(
        "https://chatcrm.loboads.top",
        "tok_test",
        account_id=8,
        kanban_enabled=True,
        allow_crm_in_sandbox=True,
        kanban_stage_map=stage_map,
        client=client,
    )
    lead_sb_test = LeadProfile(
        tenant_id="companhia-dos-sonhos",
        phone="5591988887777",
        name="Tester Sandbox",
        crm_contact_id="100",
        crm_conversation_id="200",
        attributes={"crm_kanban_card_id": "543"},
        is_sandbox=True,
    )
    assert await conn_sb_ok.sync_lead_kanban_stage(lead_sb_test, "qualifying") is True
    assert any("/kanban/cards/543/move" in url for _, url in calls)
    await client.aclose()


@pytest.mark.asyncio
async def test_kanban_full_lifecycle_create_move_dedup_task_nurturing_and_lost() -> None:
    recorded: list[tuple[str, str, Any]] = []
    card_created = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal card_created
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        recorded.append((request.method, request.url.path, body))
        p = request.url.path

        if request.method == "GET" and p.endswith("/kanban/funnels"):
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": 1,
                            "name": "Funil Comercial",
                            "stages": [
                                {"id": 10, "name": "Novo Lead"},
                                {"id": 11, "name": "Qualificação"},
                                {"id": 12, "name": "Pronto pro Closer"},
                                {"id": 13, "name": "Follow-up"},
                                {"id": 14, "name": "Nutrição"},
                                {"id": 15, "name": "Perdido"},
                            ],
                        }
                    ]
                },
            )
        if request.method == "GET" and p.endswith("/kanban/sequences"):
            return httpx.Response(200, json={"data": [{"id": 77, "name": "Nutrição Mensal"}]})
        if request.method == "GET" and p.endswith("/kanban/cards/for_conversation"):
            if not card_created:
                return httpx.Response(200, json={"data": None})
            return httpx.Response(200, json={"data": {"id": 501, "stage_id": 10}})
        if request.method == "POST" and p.endswith("/kanban/cards"):
            card_created = True
            return httpx.Response(201, json={"data": {"id": 501, "stage_id": body["stage_id"]}})
        if request.method == "PATCH" and p.endswith("/kanban/cards/501/move"):
            return httpx.Response(200, json={"data": {"id": 501, "stage_id": body["stage_id"]}})
        if request.method == "PATCH" and p.endswith("/kanban/cards/501"):
            return httpx.Response(200, json={"data": {"id": 501, **(body or {})}})
        if request.method == "POST" and p.endswith("/kanban/cards/501/items"):
            return httpx.Response(201, json={"data": {"id": 9001}})
        if request.method == "POST" and p.endswith("/kanban/cards/501/tasks"):
            return httpx.Response(201, json={"data": {"id": 8001}})
        if request.method == "POST" and p.endswith("/kanban/sequences/77/enroll"):
            return httpx.Response(200, json={"data": {"enrolled": True}})
        if request.method == "POST" and p.endswith("/messages"):
            return httpx.Response(200, json={"id": 1})
        if request.method == "GET" and p.endswith("/labels"):
            return httpx.Response(200, json={"payload": []})
        if request.method == "POST" and p.endswith("/labels"):
            return httpx.Response(200, json={"payload": body.get("labels", [])})
        if request.method == "POST" and p.endswith("/toggle_status"):
            return httpx.Response(200, json={"payload": {"current_status": "open"}})
        return httpx.Response(200, json={})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    stage_map = {
        "new_lead": 10,
        "qualifying": 11,
        "hot_closer": 12,
        "followup": 13,
        "nurturing": 14,
        "lost": 15,
    }
    conn = ChatwootConnector(
        "https://chatcrm.loboads.top",
        "tok_live",
        account_id=8,
        kanban_enabled=True,
        kanban_funnel_id=1,
        kanban_stage_map=stage_map,
        nurturing_sequence_id=77,
        sync_items_to_card=True,
        create_closer_task_on_handoff=True,
        client=client,
    )

    funnels = await conn.list_kanban_funnels()
    assert len(funnels) == 1 and funnels[0]["id"] == 1
    seqs = await conn.list_kanban_sequences()
    assert len(seqs) == 1 and seqs[0]["id"] == 77

    lead = LeadProfile(
        tenant_id="companhia-dos-sonhos",
        phone="5591988887777",
        name="Danyllo",
        crm_contact_id="100",
        crm_conversation_id="200",
    )

    # 1) Primeiro estágio cria o card e salva crm_kanban_card_id
    assert await conn.sync_lead_kanban_stage(lead, "new_lead") is True
    assert lead.attributes["crm_kanban_card_id"] == "501"
    # Chamada redundante para mesmo stage_key NÃO envia /move
    moves_before = [r for r in recorded if r[1].endswith("/move")]
    assert await conn.sync_lead_kanban_stage(lead, "new_lead") is True
    assert len([r for r in recorded if r[1].endswith("/move")]) == len(moves_before)

    # 2) Move para qualifying e adiciona item com deduplicação
    assert await conn.sync_lead_kanban_stage(lead, "qualifying") is True
    await conn.add_card_item(lead, title="Colchão Molas Ensacadas Prime Casal", value_cents=289900, quantity=1)
    await conn.add_card_item(lead, title="Colchão Molas Ensacadas Prime Casal", value_cents=289900, quantity=1)
    item_posts = [r for r in recorded if r[1].endswith("/kanban/cards/501/items")]
    assert len(item_posts) == 1
    assert item_posts[0][2] == {"title": "Colchão Molas Ensacadas Prime Casal", "value": 289900, "quantity": 1}

    # 3) Handoff quente move para hot_closer + cria tarefa
    fake_redis = fakeredis.aioredis.FakeRedis()
    store = JsonTenantDataStore(TENANTS_DIR, allow_demo=True)
    pause = AIPauseRegistry(fake_redis)
    handoff = HandoffService(store, pause, lambda _t: conn, clock=lambda: NOW)
    h_res = await handoff.trigger_human_handoff(
        lead,
        reason=HandoffReason.QUALIFIED_CLOSER_READY,
        conversation_summary="Escolheu Prime Casal, quer pagar no Pix",
        suggested_action="Enviar chave Pix e agendar entrega",
    )
    assert h_res.ok
    task_posts = [r for r in recorded if r[1].endswith("/kanban/cards/501/tasks")]
    assert len(task_posts) == 1
    assert any(r[1].endswith("/move") and r[2] == {"stage_id": 12} for r in recorded)

    # 4) Follow-up esgotado -> Nutrição (JAMAIS marca lead_status="lost") + inscreve na sequência 77
    conv = LeadConversationStore(fake_redis)
    gw = _RecordingGateway()
    fu_lead = LeadProfile(
        tenant_id="companhia-dos-sonhos",
        phone="5591977776666",
        name="Carla",
        status=LeadStatus.QUALIFIED,
        crm_contact_id="101",
        crm_conversation_id="201",
        attributes={"crm_kanban_card_id": "501", "followup_count": "3"},
        last_interaction_at=NOW - timedelta(days=10),
    )
    await conv.save(fu_lead, [HumanMessage(content="Quero casal"), AIMessage(content="Temos sim!")])
    fu = FollowUpService(
        store=store,
        conversation_store=conv,
        pause_registry=pause,
        gateway_resolver=lambda _p: gw,
        crm_resolver=lambda _t: conn,
        clock=lambda: NOW,
    )
    fu_res = await fu.run_sweep(tenant_id="companhia-dos-sonhos", force=True)
    assert fu_res["sent_count"] == 1
    reloaded, _ = await conv.load("companhia-dos-sonhos", "5591977776666")
    assert reloaded.status is LeadStatus.NURTURING
    assert StandardTag.NURTURING.value in reloaded.tags
    assert any(r[1].endswith("/move") and r[2] == {"stage_id": 14} for r in recorded)
    assert any(r[1].endswith("/kanban/sequences/77/enroll") and r[2] == {"card_id": 501} for r in recorded)
    # Garante que Nutrição NÃO marcou lead_status="lost"
    lost_patches_so_far = [
        r for r in recorded if r[0] == "PATCH" and r[1].endswith("/kanban/cards/501") and (r[2] or {}).get("lead_status") == "lost"
    ]
    assert lost_patches_so_far == []

    # 5) Rejeição explícita (Perdido) marca lead_status="lost" + close_reason
    assert await conn.sync_lead_kanban_stage(
        lead, "lost", lead_status="lost", close_reason="closed_lost"
    ) is True
    assert any(
        r[0] == "PATCH"
        and r[1].endswith("/kanban/cards/501")
        and (r[2] or {}).get("lead_status") == "lost"
        and (r[2] or {}).get("close_reason") == "closed_lost"
        for r in recorded
    )

    await fake_redis.aclose()
    await client.aclose()


@pytest.mark.asyncio
async def test_kanban_http_500_never_breaks_whatsapp_turn_or_followup() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "internal server error"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(failing_handler))
    conn_500 = ChatwootConnector(
        "https://chatcrm.loboads.top",
        "tok_live",
        account_id=8,
        kanban_enabled=True,
        kanban_stage_map={"new_lead": 10, "qualifying": 11, "followup": 13, "nurturing": 14},
        nurturing_sequence_id=77,
        client=client,
    )

    fake_redis = fakeredis.aioredis.FakeRedis()
    store = JsonTenantDataStore(TENANTS_DIR, allow_demo=True)
    conv = LeadConversationStore(fake_redis)
    pause = AIPauseRegistry(fake_redis)
    gw = _RecordingGateway()
    settings = Settings(_env_file=None, environment="test", redis_backend="fake", allow_demo_data=True)

    runner = SalesAgentRunner(
        store=store,
        catalog=CatalogService(store, clock=lambda: NOW),
        calendar=CalendarService(store, InMemoryBookingRepository(), clock=lambda: NOW),
        handoff=HandoffService(store, pause, lambda _t: conn_500, clock=lambda: NOW),
        pause_registry=pause,
        conversation_store=conv,
        gateway_resolver=lambda _p: gw,
        crm_resolver=lambda _t: conn_500,
        llm=DeterministicSalesChatModel(),
        settings=settings,
        clock=lambda: NOW,
    )
    msg = IncomingMessage(
        message_id="m1",
        tenant_id="companhia-dos-sonhos",
        provider=Provider.WAHA,
        session_id="default",
        contact_phone="5591982054450",
        contact_name="Danyllo",
        type=MessageType.TEXT,
        text="Quanto está o colchão casal de molas ensacadas?",
        timestamp=NOW,
    )
    batch = MessageBatch(
        tenant_id="companhia-dos-sonhos",
        contact_phone="5591982054450",
        session_id="default",
        messages=[msg],
        first_received_at=NOW,
        flushed_at=NOW,
    )
    turn = await runner.handle_batch(batch)
    assert turn.reply_text is not None
    assert any(m.type is MessageType.TEXT for m in gw.sent)

    # Follow-up também sobrevive a HTTP 500 do Kanban sem quebrar
    gw.sent.clear()
    fu = FollowUpService(
        store=store,
        conversation_store=conv,
        pause_registry=pause,
        gateway_resolver=lambda _p: gw,
        crm_resolver=lambda _t: conn_500,
        clock=lambda: NOW + timedelta(hours=4),
    )
    fu_res = await fu.run_sweep(tenant_id="companhia-dos-sonhos", force=True)
    assert fu_res["sent_count"] == 1
    assert len(gw.sent) == 1

    await fake_redis.aclose()
    await client.aclose()


def test_admin_kanban_discover_endpoint_and_platform_token_security(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # 1) Token da plataforma é SecretStr e nunca vaza em safe_summary
    s = Settings(
        _env_file=None,
        environment="test",
        redis_backend="fake",
        chatwoot_base_url="https://chatcrm.loboads.top",
        chatwoot_api_token="cw_secret_tok",
        astrachat_platform_token="plat_super_secret",
        tenant_data_dir=TENANTS_DIR,
        allow_demo_data=True,
    )
    assert s.astrachat_platform_token is not None
    assert s.astrachat_platform_token.get_secret_value() == "plat_super_secret"
    assert "plat_super_secret" not in str(s.safe_summary())

    # 2) Schema ChatwootTenantConfig retrocompatível (defaults kanban_enabled=False e allow_crm_in_sandbox=False)
    default_cfg = ChatwootTenantConfig(account_id=8)
    assert default_cfg.kanban_enabled is False
    assert default_cfg.allow_crm_in_sandbox is False
    cfg = ChatwootTenantConfig(
        account_id=8,
        kanban_enabled=True,
        allow_crm_in_sandbox=True,
        kanban_funnel_id=3,
        kanban_stage_map={"new_lead": "10", "qualifying": 11, "lost": ""},  # type: ignore[arg-type]
        nurturing_sequence_id=9,
    )
    assert cfg.kanban_enabled is True
    assert cfg.allow_crm_in_sandbox is True
    assert cfg.kanban_stage_map == {"new_lead": 10, "qualifying": 11}
    store = JsonTenantDataStore(TENANTS_DIR, allow_demo=True)
    t_data = store.get("splash-piscinas")
    crm = create_crm(t_data, s)
    assert isinstance(crm, ChatwootConnector)
    assert crm.kanban_enabled is False  # padrão opt-in desligado!
    assert crm.allow_crm_in_sandbox is False

    # 3) Endpoint GET /api/admin/tenants/{tenant_id}/crm/kanban/discover
    async def _fake_funnels(self: ChatwootConnector) -> list[dict[str, Any]]:
        return [{"id": 3, "name": "Vendas Colchões", "stages": [{"id": 10, "name": "Novo Lead"}]}]

    async def _fake_seqs(self: ChatwootConnector) -> list[dict[str, Any]]:
        return [{"id": 9, "name": "Nutrição 30d"}]

    monkeypatch.setattr(ChatwootConnector, "list_kanban_funnels", _fake_funnels)
    monkeypatch.setattr(ChatwootConnector, "list_kanban_sequences", _fake_seqs)

    app = create_app(settings=s)
    with TestClient(app) as tc:
        r = tc.get("/api/admin/tenants/companhia-dos-sonhos/crm/kanban/discover")
        assert r.status_code == 200
        body = r.json()
        assert body["tenant_id"] == "companhia-dos-sonhos"
        assert body["funnels"][0]["name"] == "Vendas Colchões"
        assert body["sequences"][0]["id"] == 9
