"""Testes da Onda 4: GHL Pipelines/Kanban + Sandbox opt-in, troca de item no card, Vizzu multi-item, notas executivas, pausa por assignee (Chatwoot/GHL) e Nome/Gênero do Agente."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import fakeredis.aioredis
import httpx
import pytest
from fastapi.testclient import TestClient

from main import create_app
from src.agent.graph import AIPauseRegistry, LeadConversationStore, SalesAgentRunner
from src.agent.nodes import DeterministicSalesChatModel
from src.agent.prompts import build_system_prompt
from src.config import Settings
from src.core.schemas import (
    IncomingMessage,
    LeadProfile,
    LeadStatus,
    MessageBatch,
    MessageType,
    OutgoingMessage,
    Provider,
    Segment,
    TenantConfig,
    effective_greeting_role,
)
from src.crm.chatwoot import ChatwootConnector
from src.crm.ghl import GHLConnector
from src.gateways.base import SendResult
from src.tools.calendar import CalendarService, InMemoryBookingRepository
from src.tools.catalog import CatalogService
from src.tools.handoff import HandoffService
from src.tools.results import ToolResult
from src.tools.tenant_data import GHLTenantConfig, JsonTenantDataStore

TENANTS_DIR = Path(__file__).resolve().parent.parent / "data" / "tenants"
NOW = datetime(2026, 12, 2, 14, 0, tzinfo=ZoneInfo("America/Belem"))


class _RecGW:
    default_session = "default"

    def __init__(self) -> None:
        self.sent: list[OutgoingMessage] = []

    async def mark_seen(self, *_a: Any, **_kw: Any) -> None:
        pass

    async def mark_played(self, *_a: Any, **_kw: Any) -> None:
        pass

    async def set_typing(self, *_a: Any, **_kw: Any) -> None:
        pass

    async def react(self, *_a: Any, **_kw: Any) -> None:
        pass

    async def deliver(self, message: OutgoingMessage) -> SendResult:
        self.sent.append(message)
        return SendResult(provider=message.provider, message_id=f"m_{len(self.sent)}")


# --------------------------------------------------------------------------- #
# 1) Nome e Gênero do Agente (Opcional)
# --------------------------------------------------------------------------- #
def test_optional_agent_name_and_gender_greeting_and_prompt() -> None:
    store = JsonTenantDataStore(TENANTS_DIR, allow_demo=True)

    # Sem agent_name: preserva comportamento padrão atual
    t_default = TenantConfig(tenant_id="loja-x", display_name="Loja X", segment=Segment.MATTRESS)
    assert effective_greeting_role(t_default) == "Sou o consultor de atendimento aqui da loja."

    # Com agent_name = "Marcia" + female em clínica (Vizzu)
    t_vizzu = TenantConfig(
        tenant_id="vizzu",
        display_name="Vizzu Psicologia",
        segment=Segment.PSYCHOLOGY,
        agent_name="Marcia",
        agent_gender="female",
    )
    assert effective_greeting_role(t_vizzu) == "Me chamo Marcia e faço parte da equipe de acolhimento da clínica."

    # Com agent_name = "Marcia" + female em loja de colchões
    t_loja_f = TenantConfig(
        tenant_id="companhia-dos-sonhos",
        display_name="Companhia dos Sonhos",
        segment=Segment.MATTRESS,
        agent_name="Marcia",
        agent_gender="female",
    )
    assert effective_greeting_role(t_loja_f) == "Me chamo Marcia, consultora de atendimento aqui da loja."

    # Com agent_name = "Carlos" + male em loja
    t_loja_m = TenantConfig(
        tenant_id="companhia-dos-sonhos",
        display_name="Companhia dos Sonhos",
        segment=Segment.MATTRESS,
        agent_name="Carlos",
        agent_gender="male",
    )
    assert effective_greeting_role(t_loja_m) == "Me chamo Carlos, consultor de atendimento aqui da loja."

    # Prompt inclui diretriz explícita do nome e concordância de gênero
    vizzu_data = store.get("vizzu").model_copy(deep=True)
    vizzu_data.tenant.agent_name = "Marcia"
    vizzu_data.tenant.agent_gender = "female"
    prompt = build_system_prompt(vizzu_data, LeadProfile(tenant_id="vizzu", phone="5591982054450"), now=NOW)
    assert "Marcia" in prompt
    assert "consultora" in prompt


# --------------------------------------------------------------------------- #
# 2) GHL Pipelines / Opportunities / Item Replacement / Sandbox Opt-in / Discover
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_ghl_pipelines_opportunities_item_replacement_and_sandbox_opt_in(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, Any]] = []
    opp_created = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal opp_created
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, request.url.path, body))
        p = request.url.path
        if request.method == "GET" and p == "/opportunities/pipelines":
            return httpx.Response(
                200,
                json={
                    "pipelines": [
                        {
                            "id": "pipe_1",
                            "name": "Atendimento Clínica Vizzu",
                            "stages": [
                                {"id": "st_new", "name": "Novo Lead"},
                                {"id": "st_qual", "name": "Qualificação"},
                                {"id": "st_closer", "name": "Pronto pro Closer"},
                                {"id": "st_lost", "name": "Perdido"},
                            ],
                        }
                    ]
                },
            )
        if request.method == "GET" and p == "/workflows/":
            return httpx.Response(200, json={"workflows": [{"id": "wf_nutri", "name": "Nutrição Clínica"}]})
        if request.method == "GET" and p == "/opportunities/search":
            return httpx.Response(200, json={"opportunities": [] if not opp_created else [{"id": "opp_99", "status": "open"}]})
        if request.method == "POST" and p == "/opportunities/":
            opp_created = True
            return httpx.Response(201, json={"opportunity": {"id": "opp_99", **(body or {})}})
        if request.method == "PUT" and p == "/opportunities/opp_99":
            return httpx.Response(200, json={"opportunity": {"id": "opp_99", **(body or {})}})
        if request.method == "POST" and p.endswith("/tasks"):
            return httpx.Response(201, json={"task": {"id": "tsk_1"}})
        if request.method == "POST" and "/workflow/" in p:
            return httpx.Response(200, json={"succeeded": True})
        return httpx.Response(200, json={})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    stage_map = {"new_lead": "st_new", "qualifying": "st_qual", "hot_closer": "st_closer", "lost": "st_lost"}

    # Sandbox bloqueado por padrão (allow_crm_in_sandbox=False)
    ghl_strict = GHLConnector(
        "tok_ghl",
        "loc_vizzu",
        kanban_enabled=True,
        kanban_funnel_id="pipe_1",
        kanban_stage_map=stage_map,
        allow_crm_in_sandbox=False,
        client=client,
    )
    sb_lead = LeadProfile(tenant_id="vizzu", phone="5591982054450", name="Danyllo", crm_contact_id="ct_1", is_sandbox=True)
    assert await ghl_strict.sync_lead_kanban_stage(sb_lead, "qualifying") is False
    assert calls == []

    # Com allow_crm_in_sandbox=True -> sincroniza pipeline, item e troca de item!
    ghl_test = GHLConnector(
        "tok_ghl",
        "loc_vizzu",
        kanban_enabled=True,
        kanban_funnel_id="pipe_1",
        kanban_stage_map=stage_map,
        nurturing_sequence_id="wf_nutri",
        allow_crm_in_sandbox=True,
        client=client,
    )
    pipes = await ghl_test.list_kanban_funnels()
    assert len(pipes) == 1 and pipes[0]["id"] == "pipe_1"
    wfs = await ghl_test.list_kanban_sequences()
    assert len(wfs) == 1 and wfs[0]["id"] == "wf_nutri"

    assert await ghl_test.sync_lead_kanban_stage(sb_lead, "qualifying") is True
    assert sb_lead.attributes["crm_kanban_card_id"] == "opp_99"

    # Primeiro serviço (R$ 997,00) -> atualiza monetaryValue=997.0
    await ghl_test.add_card_item(sb_lead, title="Avaliação Psicológica Infantil II", value_cents=99700)
    put_items = [c for c in calls if c[0] == "PUT" and c[1] == "/opportunities/opp_99" and "monetaryValue" in (c[2] or {})]
    assert len(put_items) == 1 and put_items[0][2]["monetaryValue"] == 997.0

    # Troca para outro serviço (R$ 350,00) -> substitui monetaryValue para 350.0 e nome da oportunidade
    await ghl_test.add_card_item(sb_lead, title="Consulta Psiquiátrica", value_cents=35000)
    put_items = [c for c in calls if c[0] == "PUT" and c[1] == "/opportunities/opp_99" and "monetaryValue" in (c[2] or {})]
    assert len(put_items) == 2 and put_items[1][2]["monetaryValue"] == 350.0
    assert "Consulta Psiquiátrica" in put_items[1][2]["name"]

    # Tarefa + workflow de nutrição
    await ghl_test.create_card_task(sb_lead, title="Assumir lead Vizzu", description="Filha de 10 anos")
    await ghl_test.enroll_in_sequence(sb_lead, "wf_nutri")
    assert any(c[1] == "/contacts/ct_1/tasks" for c in calls)
    assert any(c[1] == "/contacts/ct_1/workflow/wf_nutri" for c in calls)

    # Endpoint /api/admin/tenants/vizzu/crm/kanban/discover retorna pipelines GHL
    async def _fake_ghl_pipes(self: GHLConnector) -> list[dict[str, Any]]:
        return [{"id": "pipe_1", "name": "Atendimento Clínica Vizzu", "stages": [{"id": "st_new", "name": "Novo Lead"}]}]

    async def _fake_ghl_wfs(self: GHLConnector) -> list[dict[str, Any]]:
        return [{"id": "wf_nutri", "name": "Nutrição"}]

    monkeypatch.setattr(GHLConnector, "list_kanban_funnels", _fake_ghl_pipes)
    monkeypatch.setattr(GHLConnector, "list_kanban_sequences", _fake_ghl_wfs)

    cfg_ghl = GHLTenantConfig(
        token_setting="ghl_vizzu_api_token",
        location_setting="ghl_vizzu_location_id",
        kanban_enabled=True,
        kanban_funnel_id="pipe_1",
        kanban_stage_map={"new_lead": "st_new", "lost": ""},
        allow_crm_in_sandbox=True,
    )
    assert cfg_ghl.kanban_stage_map == {"new_lead": "st_new"}

    s = Settings(
        _env_file=None,
        environment="test",
        redis_backend="fake",
        ghl_vizzu_api_token="tok_vizzu_test",
        ghl_vizzu_location_id="loc_vizzu_test",
        tenant_data_dir=TENANTS_DIR,
        allow_demo_data=True,
    )
    app = create_app(settings=s)
    with TestClient(app) as tc:
        r = tc.get("/api/admin/tenants/vizzu/crm/kanban/discover?provider=ghl")
        assert r.status_code == 200
        body = r.json()
        assert body["provider"] == "ghl"
        assert body["funnels"][0]["name"] == "Atendimento Clínica Vizzu"

    await client.aclose()


# --------------------------------------------------------------------------- #
# 3) Chatwoot: Troca de item (PATCH ou DELETE+POST) + Vizzu multi-item + Notas
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_chatwoot_item_replacement_vizzu_multi_item_and_auto_notes() -> None:
    calls: list[tuple[str, str, Any]] = []
    notes_posted: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.method, request.url.path, body))
        p = request.url.path
        if request.method == "POST" and p.endswith("/kanban/cards/543/items"):
            return httpx.Response(201, json={"data": {"id": 901 if len([c for c in calls if c[1].endswith("/items")]) == 1 else 902}})
        if request.method == "PATCH" and p.endswith("/kanban/cards/543/items/901"):
            # Simula AstraChat sem PATCH -> deve cair para DELETE 901 + POST novo item!
            return httpx.Response(404, json={"error": "not found"})
        if request.method == "DELETE" and p.endswith("/kanban/cards/543/items/901"):
            return httpx.Response(200, json={"deleted": True})
        if request.method == "POST" and p.endswith("/messages") and (body or {}).get("private"):
            notes_posted.append(str(body.get("content") or ""))
            return httpx.Response(200, json={"id": len(notes_posted)})
        return httpx.Response(200, json={"data": {"id": 543}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cw = ChatwootConnector(
        "https://chatcrm.loboads.top",
        "tok",
        account_id=4,
        kanban_enabled=True,
        allow_crm_in_sandbox=True,
        kanban_stage_map={"new_lead": 39, "qualifying": 40},
        client=client,
    )
    lead = LeadProfile(
        tenant_id="vizzu",
        phone="5591982054450",
        name="Danyllo",
        status=LeadStatus.QUALIFIED,
        crm_contact_id="126",
        crm_conversation_id="7",
        attributes={"crm_kanban_card_id": "543", "bairro": "Marco"},
        is_sandbox=True,
    )

    # 1) Troca de item no Chatwoot: primeiro adiciona 901; depois troca -> tenta PATCH 901, recebe 404, faz DELETE 901 + POST novo
    await cw.add_card_item(lead, title="Colchão Molas Ensacadas Prime Casal", value_cents=289900)
    await cw.add_card_item(lead, title="Colchão Espuma D33 Casal", value_cents=129900)
    assert any(c[0] == "DELETE" and c[1].endswith("/kanban/cards/543/items/901") for c in calls)
    item_posts = [c for c in calls if c[0] == "POST" and c[1].endswith("/kanban/cards/543/items")]
    assert len(item_posts) == 2
    assert item_posts[1][2]["title"] == "Colchão Espuma D33 Casal"
    assert item_posts[1][2]["value"] == 129900

    # 2) Vizzu multi-item search_catalog (4 serviços retornados, IA apresenta 1 serviço com valor) -> extrai item + valor!
    store = JsonTenantDataStore(TENANTS_DIR, allow_demo=True)
    vizzu_tenant = store.get("vizzu")
    multi_search = ToolResult.success(
        "search_catalog",
        "vizzu",
        {
            "results": [
                {
                    "item_id": "VZ-AVAL-PSI-IN-1",
                    "name": "Combo de Avaliação Psicológica Infantil I (0 a 5 anos)",
                    "in_stock": True,
                    "price_available": True,
                    "price": 997.0,
                    "price_formatted": "R$ 997,00",
                },
                {
                    "item_id": "VZ-AVAL-PSI-IN-2",
                    "name": "Combo de Avaliação Psicológica Infantil II (6 a 12 anos)",
                    "in_stock": True,
                    "price_available": True,
                    "price": 997.0,
                    "price_formatted": "R$ 997,00",
                },
                {
                    "item_id": "VZ-MED-PSIQUIATRIA",
                    "name": "Consulta Psiquiátrica",
                    "in_stock": True,
                    "price_available": True,
                    "price": 350.0,
                    "price_formatted": "R$ 350,00",
                },
            ]
        },
    )
    reply_vizzu = (
        "*Combo de Avaliação Psicológica Infantil II (6 a 12 anos)*\n"
        "5 sessões presenciais com laudo e devolutiva.\n"
        "Investimento: R$ 997,00 em até 10x no cartão com juros da operadora."
    )
    extracted = SalesAgentRunner._extract_active_presented_item(
        vizzu_tenant,
        [multi_search],
        "Para minha filha de 10 anos",
        reply_vizzu,
    )
    assert extracted == ("Combo de Avaliação Psicológica Infantil II (6 a 12 anos)", 99700)

    # 3) Notas automáticas gravam marcos (filha de 10 anos, bairro, troca de item) sem duplicar em turnos repetidos
    await SalesAgentRunner._sync_turn_crm_notes(
        cw,
        lead,
        executed_tools=[multi_search],
        user_text="Atendimento para minha filha de 10 anos, tenho problema na coluna também",
        reply_text=reply_vizzu,
        active_item=extracted,
        prev_active_title="Consulta Psiquiátrica",
    )
    assert len(notes_posted) == 1
    assert "filha de 10 anos" in notes_posted[0].lower()
    assert "coluna" in notes_posted[0].lower()
    assert "marco" in notes_posted[0].lower()
    assert "trocou interesse" in notes_posted[0].lower()

    # Mesmo contexto no turno seguinte NÃO gera nota duplicada
    await SalesAgentRunner._sync_turn_crm_notes(
        cw,
        lead,
        executed_tools=[multi_search],
        user_text="Atendimento para minha filha de 10 anos, tenho problema na coluna também",
        reply_text=reply_vizzu,
        active_item=extracted,
        prev_active_title="Consulta Psiquiátrica",
    )
    assert len(notes_posted) == 1
    await client.aclose()


# --------------------------------------------------------------------------- #
# 4) Pausa por Atendente Atribuído (assignee_means_human) em Chatwoot & GHL — inclusive em Sandbox!
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_assignee_means_human_pauses_and_auto_resumes_in_sandbox_for_chatwoot_and_ghl() -> None:
    assigned_state = {"chatwoot_assignee": 99, "ghl_assignee": "user_human_1"}

    def cw_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/conversations/7"):
            meta = {"assignee": {"id": assigned_state["chatwoot_assignee"]}} if assigned_state["chatwoot_assignee"] else {}
            return httpx.Response(200, json={"id": 7, "labels": [], "meta": meta})
        return httpx.Response(200, json={"payload": []})

    def ghl_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/contacts/ct_1":
            return httpx.Response(
                200,
                json={"contact": {"id": "ct_1", "tags": [], "assignedTo": assigned_state["ghl_assignee"]}},
            )
        return httpx.Response(200, json={})

    cw_client = httpx.AsyncClient(transport=httpx.MockTransport(cw_handler))
    ghl_client = httpx.AsyncClient(transport=httpx.MockTransport(ghl_handler))

    cw = ChatwootConnector(
        "https://chatcrm.loboads.top",
        "tok",
        account_id=4,
        assignee_means_human=True,
        allow_crm_in_sandbox=True,
        client=cw_client,
    )
    ghl = GHLConnector(
        "tok",
        "loc_1",
        assignee_means_human=True,
        allow_crm_in_sandbox=True,
        client=ghl_client,
    )

    # GHL is_human_active detecta assignedTo quando assignee_means_human=True
    ghl_lead = LeadProfile(tenant_id="vizzu", phone="5591982054450", crm_contact_id="ct_1", is_sandbox=True)
    assert await ghl.is_human_active(ghl_lead) is True
    assigned_state["ghl_assignee"] = ""
    assert await ghl.is_human_active(ghl_lead) is False

    # Fluxo completo no SalesAgentRunner em modo Sandbox (allow_crm_in_sandbox=True):
    # 1) Atribuído no Chatwoot -> silencia a IA (`crm_human_active`)
    # 2) Desatribuído no Chatwoot -> IA volta a responder automaticamente!
    fake_redis = fakeredis.aioredis.FakeRedis()
    store = JsonTenantDataStore(TENANTS_DIR, allow_demo=True)
    conv = LeadConversationStore(fake_redis)
    pause = AIPauseRegistry(fake_redis)
    gw = _RecGW()
    settings = Settings(_env_file=None, environment="test", redis_backend="fake", allow_demo_data=True)

    lead_init = LeadProfile(
        tenant_id="companhia-dos-sonhos",
        phone="5591982054450",
        name="Danyllo",
        crm_contact_id="126",
        crm_conversation_id="7",
        is_sandbox=True,
    )
    await conv.save(lead_init, [])

    runner = SalesAgentRunner(
        store=store,
        catalog=CatalogService(store, clock=lambda: NOW),
        calendar=CalendarService(store, InMemoryBookingRepository(), clock=lambda: NOW),
        handoff=HandoffService(store, pause, lambda _t: cw, clock=lambda: NOW),
        pause_registry=pause,
        conversation_store=conv,
        gateway_resolver=lambda _p: gw,
        crm_resolver=lambda _t: cw,
        llm=DeterministicSalesChatModel(),
        settings=settings,
        check_crm_human_active=True,
        clock=lambda: NOW,
    )

    def _make_batch(mid: str, text: str) -> MessageBatch:
        m = IncomingMessage(
            message_id=mid,
            tenant_id="companhia-dos-sonhos",
            provider=Provider.WAHA,
            session_id="default",
            contact_phone="5591982054450",
            contact_name="Danyllo",
            type=MessageType.TEXT,
            text=text,
            is_sandbox=True,
            timestamp=NOW,
        )
        return MessageBatch(
            tenant_id="companhia-dos-sonhos",
            contact_phone="5591982054450",
            session_id="default",
            messages=[m],
            first_received_at=NOW,
            flushed_at=NOW,
        )

    # Atendente atribuído -> IA silenciada mesmo em Sandbox!
    t1 = await runner.handle_batch(_make_batch("m1", "Oi, tem colchão casal?"))
    assert t1.silenced is True
    assert t1.silence_reason == "crm_human_active"
    assert gw.sent == []

    # Atendente removido no Chatwoot -> IA retoma automaticamente!
    assigned_state["chatwoot_assignee"] = None
    t2 = await runner.handle_batch(_make_batch("m2", "Quanto está o colchão casal de molas ensacadas?"))
    assert t2.silenced is False
    assert t2.reply_text is not None
    assert len(gw.sent) >= 1

    await fake_redis.aclose()
    await cw_client.aclose()
    await ghl_client.aclose()
