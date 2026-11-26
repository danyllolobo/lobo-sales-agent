"""Suíte de Validação — Onda 1 (SDR Master, JEV Real TypeSafe, Intensidade por Nicho e Ciclo Nutrição vs. Perdido).

Cobre todos os critérios de aceite da Onda 1:
1. Fluxo "Nome Primeiro" + Fim da Pergunta Dupla + Fim da Perseguição por Nome (Reprodução Conversa #7:
   "olá" -> "Solteiro" -> "Onde fica" -> "Danyllo").
2. Pergunta direta urgente no Turno 1 sem nome -> resposta objetiva + APENAS 1 pergunta (nome).
3. Integração real TypeSafe JEV (`POST https://api.typesafe.ai/v1/systemone`, `model="jev-latest"`)
   com MockTransport: 1 chamada empacotada, fallback silencioso em ReadTimeout / HTTP 500 e piso 0ms
   para emergência clínica (0 chamadas HTTP).
4. Tabela-verdade tática `resolve_tactical_conduct` e intensidade comercial por segmento
   (`consultative_assertive`, `balanced`, `empathetic_careful`) + override no Painel/API.
5. Handoff `QUALIFIED_CLOSER_READY` com dossiê executivo estruturado e tag `pronto_closer`,
   vs. rejeição explícita com `CLOSED_LOST`, tag `perdido` e cancelamento de follow-up.
6. Ciclo oficial `Follow-up esgotado -> Nutrição` (`LeadStatus.NURTURING`, tag `nutricao`, nunca `Perdido`)
   e reativação automática quando o lead volta a responder em `node_triage`.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient

from main import create_app
from src.agent.followup import FollowUpService
from src.agent.graph import LeadConversationStore, SalesAgentRunner
from src.agent.jev_guard import JEVGuard, TYPESAFE_SYSTEMONE_URL, resolve_tactical_conduct
from src.agent.prompts import build_system_prompt
from src.config import PROJECT_ROOT, Settings
from src.core.schemas import (
    CRMProvider,
    FollowUpStep,
    IncomingMessage,
    LeadProfile,
    LeadStatus,
    MessageBatch,
    Provider,
    Segment,
    StandardTag,
    effective_sales_intensity,
)
from src.crm.base import CRMConnector
from src.gateways.base import SendResult
from src.gateways.waha import WahaGateway
from src.tools.calendar import CalendarService, InMemoryBookingRepository
from src.tools.catalog import CatalogService
from src.tools.handoff import AIPauseRegistry, HandoffReason, HandoffService
from src.tools.tenant_data import JsonTenantDataStore

TENANTS_DIR = PROJECT_ROOT / "data" / "tenants"
NOW = datetime(2026, 11, 26, 12, 0, tzinfo=UTC)


class _DummyGw(WahaGateway):
    def __init__(self) -> None:
        super().__init__("https://waha.example.com", "k", default_session="LoboAds")
        self.sent: list[Any] = []

    async def send_message(self, message):
        self.sent.append(message)
        return SendResult(provider=Provider.WAHA, message_id=f"msg_{len(self.sent)}")

    async def set_typing(self, session_id, to, typing=True):
        return None

    async def mark_seen(self, session_id, to, message_ids):
        return None

    async def react(self, session_id, chat_id, message_id, emoji):
        return None


class _RecordingCRM(CRMConnector):
    provider = CRMProvider.CHATWOOT

    def __init__(self) -> None:
        super().__init__("https://crm.example.com")
        self.escalations: list[tuple[LeadProfile, str]] = []

    def _headers(self) -> dict[str, str]:
        return {}

    async def ensure_contact(self, lead: LeadProfile) -> str:
        return "contact_1"

    async def is_human_active(self, lead: LeadProfile) -> bool:
        return False

    async def add_tags(self, lead: LeadProfile, tags: list[str]) -> list[str]:
        return list(tags)

    async def remove_tags(self, lead: LeadProfile, tags: list[str]) -> None:
        return None

    async def add_private_note(self, lead: LeadProfile, content: str) -> None:
        return None

    async def escalate_to_human(self, lead: LeadProfile, note: str) -> None:
        self.escalations.append((lead.model_copy(deep=True), note))

    async def aclose(self) -> None:
        return None


def _build_runner(
    tmp_path: Path,
    *,
    jev_guard: JEVGuard | None = None,
    clock_fn: Any | None = None,
) -> tuple[SalesAgentRunner, _DummyGw, _RecordingCRM, LeadConversationStore, JsonTenantDataStore]:
    tenants_copy = tmp_path / "tenants"
    if not tenants_copy.exists():
        shutil.copytree(TENANTS_DIR, tenants_copy)
    store = JsonTenantDataStore(tenants_copy, allow_demo=True)
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    pause_reg = AIPauseRegistry(redis)
    conv_store = LeadConversationStore(redis)
    crm = _RecordingCRM()
    gw = _DummyGw()
    clock = clock_fn or (lambda: NOW)
    catalog = CatalogService(store, clock=clock)
    calendar = CalendarService(store, InMemoryBookingRepository(), clock=clock)
    handoff = HandoffService(store, pause_reg, lambda _t: crm, pause_hours=24.0, clock=clock)
    runner = SalesAgentRunner(
        store=store,
        catalog=catalog,
        calendar=calendar,
        handoff=handoff,
        pause_registry=pause_reg,
        conversation_store=conv_store,
        gateway_resolver=lambda _p: gw,
        crm_resolver=lambda _t: crm,
        jev_guard=jev_guard,
        settings=Settings(_env_file=None, environment="test", redis_backend="fake", tenant_data_dir=tenants_copy),
        clock=clock,
    )
    return runner, gw, crm, conv_store, store


def _batch(tenant_id: str, phone: str, text: str, *, contact_name: str | None = None, msg_id: str = "m1") -> MessageBatch:
    msg = IncomingMessage(
        message_id=msg_id,
        tenant_id=tenant_id,
        provider=Provider.WAHA,
        session_id="LoboAds",
        contact_phone=phone,
        contact_name=contact_name,
        text=text,
        timestamp=NOW,
    )
    return MessageBatch(
        tenant_id=tenant_id,
        contact_phone=phone,
        session_id="LoboAds",
        messages=[msg],
        first_received_at=NOW,
        flushed_at=NOW,
    )


# =========================================================================== #
# 1. Conversa #7 — Nome Primeiro, Anti-Perseguição, Anti-Alucinação Geográfica
# =========================================================================== #
async def test_conv7_name_first_no_double_question_and_anti_chasing(tmp_path: Path):
    runner, _gw, _crm, _conv, _store = _build_runner(tmp_path)
    phone = "5591988880007"

    # Turno 1: "olá" sem nome confirmado -> APENAS 1 pergunta (o nome), sem perguntar medida junto
    t1 = await runner.handle_batch(_batch("companhia-dos-sonhos", phone, "olá", contact_name=None, msg_id="c7_1"))
    assert t1.human_handoff_requested is False
    assert t1.reply_text is not None
    assert "como posso te chamar" in t1.reply_text.lower()
    assert t1.reply_text.count("?") == 1
    assert "qual medida" not in t1.reply_text.lower()
    assert t1.lead.attributes.get("name_ask_count") == "1"
    assert t1.jev_decision is not None
    assert t1.jev_decision["conduct_mode"] == "ask_name_only"

    # Turno 2: Cliente ignora a pergunta do nome e diz "Solteiro" -> NÃO insiste no nome
    t2 = await runner.handle_batch(_batch("companhia-dos-sonhos", phone, "Solteiro", contact_name=None, msg_id="c7_2"))
    assert t2.human_handoff_requested is False
    assert t2.lead.name is None
    assert t2.reply_text is not None
    assert "como posso te chamar" not in t2.reply_text.lower()
    assert t2.lead.attributes.get("name_ask_count") == "1"

    # Turno 3: Cliente pergunta "Onde fica" ainda sem nome -> NÃO insiste no nome, usa apenas endereço literal
    t3 = await runner.handle_batch(_batch("companhia-dos-sonhos", phone, "Onde fica", contact_name=None, msg_id="c7_3"))
    assert t3.human_handoff_requested is False
    assert t3.reply_text is not None
    assert "como posso te chamar" not in t3.reply_text.lower()
    assert "tavares bastos" in t3.reply_text.lower()
    assert "supermercado" not in t3.reply_text.lower()
    assert "líder" not in t3.reply_text.lower()
    assert t3.lead.attributes.get("name_ask_count") == "1"

    # Turno 4: Cliente envia apenas "Danyllo" -> captura o nome e segue consultivamente
    t4 = await runner.handle_batch(_batch("companhia-dos-sonhos", phone, "Danyllo", contact_name=None, msg_id="c7_4"))
    assert t4.human_handoff_requested is False
    assert t4.lead.name == "Danyllo"
    assert t4.lead.attributes.get("name_confirmed") == "sim"
    assert "danyllo" in (t4.reply_text or "").lower()


async def test_turn1_direct_urgent_question_without_name_asks_only_one_question(tmp_path: Path):
    runner, _gw, _crm, _conv, _store = _build_runner(tmp_path)
    phone = "5591988880008"

    res = await runner.handle_batch(
        _batch(
            "companhia-dos-sonhos",
            phone,
            "Quanto tá o colchão casal de molas ensacadas?",
            contact_name="D Lobo",
            msg_id="u1",
        )
    )
    assert res.human_handoff_requested is False
    assert res.reply_text is not None
    assert "2.899,00" in res.reply_text
    assert "como posso te chamar" in res.reply_text.lower()
    assert res.reply_text.count("?") == 1
    assert res.lead.attributes.get("name_ask_count") == "1"


# =========================================================================== #
# 2. TypeSafe JEV Real API (MockTransport), Timeout Fallback & Safety Floor 0ms
# =========================================================================== #
async def test_jev_guard_typesafe_bundled_call_and_fallbacks():
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == TYPESAFE_SYSTEMONE_URL
        assert request.headers.get("Authorization") == "Bearer test_secret_key"
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "answers": {
                    "awareness_stage": {"choice": "comparing_evaluating"},
                    "lead_sentiment": {"choice": "enthusiastic_engaged"},
                    "buying_temperature": {"score": 2.4},
                    "is_explicit_rejection": {"noul": 0.02},
                    "is_price_objection": {"noul": 0.05},
                    "is_discount_above_table": {"noul": 0.03},
                    "is_human_request": {"noul": 0.01},
                    "is_ready_for_closer": {"noul": 0.15},
                    "has_direct_urgent_question": {"noul": 0.91},
                }
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    guard = JEVGuard(enabled=True, api_key="test_secret_key", http_client=client)

    try:
        dec = await guard.analyze_async(
            "Quero ver as opções de colchão king",
            segment=Segment.MATTRESS,
            sales_intensity="consultative_assertive",
            lead_name_known=True,
            name_ask_count=0,
            recent_conversation=[{"from": "lead", "text": "Oi"}],
            known_attributes={"cidade": "Belém"},
        )
        assert len(captured) == 1
        sent = captured[0]
        assert sent["model"] == "jev-latest"
        assert sent["state"]["segment"] == "mattress"
        assert sent["state"]["sales_intensity"] == "consultative_assertive"
        assert sent["state"]["lead_name_known"] is True
        assert set(sent["questions"].keys()) == {
            "awareness_stage",
            "lead_sentiment",
            "buying_temperature",
            "is_explicit_rejection",
            "is_price_objection",
            "is_discount_above_table",
            "is_human_request",
            "is_ready_for_closer",
            "has_direct_urgent_question",
        }
        assert dec.source == "typesafe_jev"
        assert dec.awareness_stage == "comparing_evaluating"
        assert dec.sentiment == "enthusiastic_engaged"
        assert dec.temperature == pytest.approx(2.4)
        assert dec.conduct_mode == "present_and_anchor_value"
        assert dec.allow_two_option_question is True

        # Piso 0ms de segurança NÃO chama rede
        emerg = await guard.analyze_async("Não quero mais viver", segment=Segment.PSYCHOLOGY)
        assert emerg.source == "safety_floor"
        assert emerg.handoff_reason is HandoffReason.CLINICAL_EMERGENCY
        assert len(captured) == 1
    finally:
        await client.aclose()

    # Fallback em ReadTimeout e HTTP 500
    def timeout_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timeout")

    def error500_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "server error"})

    for transport in (httpx.MockTransport(timeout_handler), httpx.MockTransport(error500_handler)):
        err_client = httpx.AsyncClient(transport=transport)
        try:
            g_err = JEVGuard(enabled=True, api_key="test_secret_key", http_client=err_client)
            fb = await g_err.analyze_async("Quanto custa o colchão casal?", segment=Segment.MATTRESS)
            assert fb.source == "deterministic_fallback"
            assert fb.conduct_mode in ("present_and_anchor_value", "ack_and_ask_name")
        finally:
            await err_client.aclose()


# =========================================================================== #
# 3. Tabela-Verdade, Intensidade por Nicho, Closer Dossier & Descarte Perdido
# =========================================================================== #
def test_sales_intensity_defaults_and_truth_table_calibration(tmp_path: Path):
    tenants_copy = tmp_path / "tenants"
    shutil.copytree(TENANTS_DIR, tenants_copy)
    store = JsonTenantDataStore(tenants_copy, allow_demo=True)

    assert effective_sales_intensity(store.get("companhia-dos-sonhos").tenant) == "consultative_assertive"
    assert effective_sales_intensity(store.get("splash-piscinas").tenant) == "consultative_assertive"
    assert effective_sales_intensity(store.get("vizzu").tenant) == "empathetic_careful"
    assert effective_sales_intensity(store.get("loboads").tenant) == "balanced"

    # Override manual
    vizzu = store.get("vizzu")
    vizzu_balanced = vizzu.model_copy(update={"tenant": vizzu.tenant.model_copy(update={"sales_intensity": "balanced"})})
    assert effective_sales_intensity(vizzu_balanced.tenant) == "balanced"

    # Calibração da tabela-verdade: mesmo sinal intermediário is_ready_for_closer=0.78
    assertive_dec = resolve_tactical_conduct(
        awareness_stage="ready_to_close",
        sentiment="enthusiastic_engaged",
        temperature=2.5,
        is_ready_for_closer=0.78,
        sales_intensity="consultative_assertive",
        segment=Segment.MATTRESS,
        lead_name_known=True,
    )
    assert assertive_dec.conduct_mode == "push_to_closer_handoff"
    assert assertive_dec.handoff_reason is HandoffReason.QUALIFIED_CLOSER_READY

    careful_dec = resolve_tactical_conduct(
        awareness_stage="ready_to_close",
        sentiment="neutral_pragmatic",
        temperature=2.3,
        is_ready_for_closer=0.78,
        sales_intensity="empathetic_careful",
        segment=Segment.PSYCHOLOGY,
        lead_name_known=True,
    )
    assert careful_dec.conduct_mode == "present_and_anchor_value"
    assert careful_dec.immediate_handoff is False

    prompt = build_system_prompt(vizzu, LeadProfile(tenant_id="vizzu", phone="5591900000001"), jev_decision=careful_dec)
    assert "<jev_tactical_brief>" in prompt
    assert "intensidade_comercial: empathetic_careful" in prompt


async def test_qualified_closer_ready_dossier_and_explicit_rejection_lost(tmp_path: Path):
    runner, _gw, crm, _conv, _store = _build_runner(tmp_path)

    # 1. Lead pronto para closer -> dossiê executivo + tag pronto_closer
    hot_phone = "5591988883333"
    await runner.handle_batch(
        _batch("companhia-dos-sonhos", hot_phone, "Quero um colchão king mais firme", contact_name="Carlos", msg_id="h1")
    )
    close_turn = await runner.handle_batch(
        _batch("companhia-dos-sonhos", hot_phone, "Fechado, quero fechar no Pix, manda a chave", contact_name="Carlos", msg_id="h2")
    )
    assert close_turn.human_handoff_requested is True
    assert close_turn.handoff_reason == HandoffReason.QUALIFIED_CLOSER_READY.value
    assert StandardTag.HOT_CLOSER.value in close_turn.lead.tags
    assert len(crm.escalations) == 1
    _esc_lead, note = crm.escalations[0]
    assert "DOSSIÊ SDR MASTER — LEAD PRONTO PARA CLOSER" in note
    assert "Carlos" in note
    assert "Termômetro JEV" in note

    # 2. Lead com rejeição explícita -> CLOSED_LOST + tag perdido + follow-up cancelado
    cold_phone = "5591988884444"
    lost_turn = await runner.handle_batch(
        _batch("companhia-dos-sonhos", cold_phone, "Não tenho mais interesse, já comprei em outro lugar", contact_name="Ana", msg_id="l1")
    )
    assert lost_turn.human_handoff_requested is False
    assert lost_turn.lead.status is LeadStatus.CLOSED_LOST
    assert StandardTag.LOST.value in lost_turn.lead.tags
    assert lost_turn.lead.attributes.get("followup_cancelled") == "true"


# =========================================================================== #
# 4. Ciclo Nutrição vs. Perdido e Reativação Automática + API Admin
# =========================================================================== #
async def test_followup_exhausted_moves_to_nurturing_and_reactivates_on_reply(tmp_path: Path):
    now_ref = [NOW]
    runner, gw, _crm, conv_store, store = _build_runner(tmp_path, clock_fn=lambda: now_ref[0])

    # Configura régua de 2 etapas curtas para validar transição ao fim do último toque
    cs = store.get("companhia-dos-sonhos")
    cs_short = cs.model_copy(
        update={
            "tenant": cs.tenant.model_copy(
                update={
                    "plan_tier": "pro",
                    "followup_enabled": True,
                    "followup_steps": [
                        FollowUpStep(step=1, delay_minutes=30, label="Toque 1", strategy="warm_check"),
                        FollowUpStep(step=2, delay_minutes=60, label="Toque 2 Final", strategy="breakup"),
                    ],
                }
            )
        }
    )
    store.save(cs_short)

    phone = "5591988885555"
    t1 = await runner.handle_batch(
        _batch("companhia-dos-sonhos", phone, "Queria ver colchão casal", contact_name="Marina", msg_id="n1")
    )
    assert t1.lead.status in (LeadStatus.IN_PROGRESS, LeadStatus.QUALIFIED)
    base_ts = max(NOW, t1.lead.last_interaction_at)

    fu = FollowUpService(
        store=store,
        conversation_store=conv_store,
        pause_registry=runner._pause,  # type: ignore[arg-type]
        gateway_resolver=lambda _p: gw,
        clock=lambda: now_ref[0],
    )

    # Dispara 1º toque (+40 min)
    now_ref[0] = base_ts + timedelta(minutes=40)
    sw1 = await fu.run_sweep(tenant_id="companhia-dos-sonhos")
    assert sw1["sent_count"] == 1, sw1
    lead_after_1, _ = await conv_store.load("companhia-dos-sonhos", phone)
    assert lead_after_1.status in (LeadStatus.IN_PROGRESS, LeadStatus.QUALIFIED)

    # Dispara 2º e último toque (+110 min) -> vai para NURTURING + tag nutricao (NUNCA LOST)
    now_ref[0] = base_ts + timedelta(minutes=110)
    sw2 = await fu.run_sweep(tenant_id="companhia-dos-sonhos")
    assert sw2["sent_count"] == 1, sw2

    lead_nut, _ = await conv_store.load("companhia-dos-sonhos", phone)
    assert lead_nut.status is LeadStatus.NURTURING
    assert StandardTag.NURTURING.value in lead_nut.tags
    assert StandardTag.LOST.value not in lead_nut.tags
    assert lead_nut.status not in (LeadStatus.CLOSED_LOST, LeadStatus.LOST)

    # Varredura seguinte ignora lead em Nutrição
    now_ref[0] = base_ts + timedelta(minutes=300)
    sw3 = await fu.run_sweep(tenant_id="companhia-dos-sonhos")
    assert sw3["sent_count"] == 0
    assert any(s["reason"] == "status_nurturing" for s in sw3["skipped"])

    # Board separa Nutrição de Perdido
    board = await fu.get_tenant_board("companhia-dos-sonhos")
    assert board["summary"]["nurturing_count"] == 1
    assert board["summary"]["lost_count"] == 0
    assert board["leads"][0]["followup_state"] == "nurturing"
    assert board["leads"][0]["status_label"] == "Em Nutrição"

    # Lead responde novamente -> reativa automaticamente para IN_PROGRESS / QUALIFIED e limpa nutricao
    now_ref[0] = base_ts + timedelta(minutes=360)
    reactivated = await runner.handle_batch(
        _batch("companhia-dos-sonhos", phone, "Voltei, quanto fica o casal de molas?", contact_name="Marina", msg_id="n2")
    )
    assert reactivated.human_handoff_requested is False
    assert reactivated.lead.status in (LeadStatus.IN_PROGRESS, LeadStatus.QUALIFIED)
    assert StandardTag.NURTURING.value not in reactivated.lead.tags
    assert "followup_count" not in reactivated.lead.attributes


def test_admin_api_saves_sales_intensity_and_exposes_effective_value(tmp_path: Path):
    tenants_copy = tmp_path / "tenants"
    shutil.copytree(TENANTS_DIR, tenants_copy)
    settings = Settings(
        _env_file=None,
        environment="development",
        redis_backend="fake",
        tenant_data_dir=tenants_copy,
        sandbox_config_path=tmp_path / "sandbox.json",
    )
    with TestClient(create_app(settings)) as client:
        data = client.get("/api/admin/tenants/loboads").json()
        data["tenant"]["sales_intensity"] = "consultative_assertive"
        res = client.put("/api/admin/tenants/loboads", json=data)
        assert res.status_code == 200, res.text
        summary = res.json()["summary"]
        assert summary["sales_intensity"] == "consultative_assertive"
        assert summary["effective_sales_intensity"] == "consultative_assertive"
