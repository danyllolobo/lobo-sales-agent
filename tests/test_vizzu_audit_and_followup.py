"""Suíte de testes da Auditoria R1–R10:
- Hierarquia de Prompts (6 níveis) e isolamento de regras por segmento (R1)
- Caso real Fátima (2 turnos) + 8 cenários clínicos/comerciais da Vizzu Psicologia (R2, R3)
- Bloqueio determinístico de handoff prematuro e ferramenta `request_internal_confirmation` (R2.4, R3.2)
- Edição de Prompt por Tenant e isolamento multi-tenant (R4, R8)
- Painel Operacional de Follow-up (Kanban, Tabela, Pausa/Retomada individual, Histórico e preservação de tempos R5.4)
- Rotas permanentes / Deep Linking por cliente e sub-seção (R6)
"""

from __future__ import annotations

import asyncio
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import fakeredis
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from main import create_app
from src.agent import (
    ConversationStage,
    DeterministicSalesChatModel,
    LeadConversationStore,
    SalesAgentRunner,
)
from src.agent.prompts import (
    build_system_prompt,
    resolve_dynamic_funnel_stage,
)
from src.config import Settings
from src.core.schemas import (
    IncomingMessage,
    LeadProfile,
    LeadStatus,
    MessageBatch,
    MessageType,
    Provider,
)
from src.tools.calendar import CalendarService, InMemoryBookingRepository
from src.tools.catalog import CatalogService
from src.tools.handoff import AIPauseRegistry, HandoffService
from src.tools.tenant_data import JsonTenantDataStore
from tests.test_simulation import FakeCRMConnector, SimulatorGateway

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TENANTS_DIR = PROJECT_ROOT / "data" / "tenants"
FIXED_NOW = datetime(2026, 11, 12, 13, 48, tzinfo=UTC)


def fixed_clock() -> datetime:
    return FIXED_NOW


@pytest.fixture
def store(tmp_path: Path) -> JsonTenantDataStore:
    for src_file in TENANTS_DIR.glob("*.json"):
        (tmp_path / src_file.name).write_text(src_file.read_text(encoding="utf-8"), encoding="utf-8")
    return JsonTenantDataStore(tmp_path, allow_demo=True)


@pytest.fixture
async def fake_redis():
    r = fakeredis.FakeAsyncRedis(decode_responses=True)
    try:
        yield r
    finally:
        await r.aclose()


def _build_runner(
    store: JsonTenantDataStore,
    fake_redis,
    *,
    chat_model: BaseChatModel | None = None,
) -> tuple[SalesAgentRunner, SimulatorGateway, FakeCRMConnector, HandoffService, AIPauseRegistry, LeadConversationStore]:
    catalog = CatalogService(store, clock=fixed_clock)
    calendar = CalendarService(store, InMemoryBookingRepository(), clock=fixed_clock)
    pause_reg = AIPauseRegistry(fake_redis)
    gateway = SimulatorGateway()
    crm = FakeCRMConnector()
    handoff = HandoffService(
        store,
        pause_reg,
        lambda _t: crm,
        pause_hours=24.0,
        clock=fixed_clock,
    )
    conv_store = LeadConversationStore(fake_redis)
    runner = SalesAgentRunner(
        store=store,
        catalog=catalog,
        calendar=calendar,
        handoff=handoff,
        pause_registry=pause_reg,
        conversation_store=conv_store,
        gateway_resolver=lambda _p: gateway,
        crm_resolver=lambda _t: crm,
        llm=chat_model or DeterministicSalesChatModel(),
        settings=Settings(_env_file=None, environment="test", redis_backend="fake", allow_demo_data=True),
        clock=fixed_clock,
    )
    return runner, gateway, crm, handoff, pause_reg, conv_store


def _make_batch(tenant_id: str, phone: str, texts: list[str], *, push_name: str | None = None) -> MessageBatch:
    msgs = [
        IncomingMessage(
            provider=Provider.WAHA,
            tenant_id=tenant_id,
            session_id="sessao-vizzu",
            message_id=f"msg_{idx}",
            contact_phone=phone,
            contact_name=push_name,
            type=MessageType.TEXT,
            text=t,
            timestamp=FIXED_NOW,
        )
        for idx, t in enumerate(texts, start=1)
    ]
    return MessageBatch(
        tenant_id=tenant_id,
        session_id="sessao-vizzu",
        contact_phone=phone,
        messages=msgs,
        first_received_at=FIXED_NOW,
        flushed_at=FIXED_NOW,
    )


# =========================================================================== #
# R1. Hierarquia de Prompts (6 Níveis) e Funil Comercial Dinâmico
# =========================================================================== #
def test_r1_prompt_hierarchy_and_vizzu_custom_instructions(store: JsonTenantDataStore):
    vizzu_bundle = store.get("vizzu")
    assert vizzu_bundle.tenant.custom_instructions is not None
    assert "Vizzu Psicologia" in vizzu_bundle.tenant.custom_instructions
    assert "REGRA ANTI-HANDOFF PREMATURO" in vizzu_bundle.tenant.custom_instructions

    lead = LeadProfile(tenant_id="vizzu", phone="5591988881111", name="Fátima")
    compiled = build_system_prompt(vizzu_bundle, lead, stage=ConversationStage.DISCOVERY, now=FIXED_NOW)

    # Verifica presença da hierarquia formal de 6 níveis
    assert "<instruction_precedence>" in compiled
    assert "HIERARQUIA DE PRECEDÊNCIA DAS INSTRUÇÕES" in compiled
    assert "6. Retorno das ferramentas determinísticas" in compiled
    assert "Estágio comercial dinâmico:" in compiled
    assert "Não force regras de frete" in compiled


def test_r2_6_dynamic_funnel_stage_progression():
    lead = LeadProfile(tenant_id="vizzu", phone="5591988881111")
    assert resolve_dynamic_funnel_stage(lead, ConversationStage.DISCOVERY, [])[0] == "Novo lead / Acolhimento"

    lead.attributes["modalidade_interesse"] = "avaliação neuropsicológica"
    assert resolve_dynamic_funnel_stage(lead, ConversationStage.DISCOVERY, [AIMessage(content="Oi")])[0] == "Qualificação"

    lead.attributes["idade_paciente"] = "8 anos"
    assert (
        resolve_dynamic_funnel_stage(
            lead,
            ConversationStage.OFFER_CATALOG,
            [AIMessage(content="O investimento é R$ 1.797,00")],
        )[0]
        in ("Apresentação do serviço", "Interesse comercial")
    )

    lead.status = LeadStatus.VISIT_SCHEDULED
    assert resolve_dynamic_funnel_stage(lead, ConversationStage.BOOKING, [])[0] == "Pós-agendamento"


# =========================================================================== #
# R2.1 & R3.3. Caso Real "Fátima" (2 Turnos) + 8 Cenários Vizzu Psicologia
# =========================================================================== #
async def test_r2_1_fatima_real_case_two_turns_no_premature_handoff(store: JsonTenantDataStore, fake_redis):
    """Reproduz exatamente o caso real da Fátima (12/11/2026):
    Turno 1: Anúncio Avaliação Neuropsicológica Infantil + 'Fátima' + 'Quanto custa?'
             -> NÃO pode transferir para humano; deve perguntar a idade da criança.
    Turno 2: 'Ele tem 8 anos'
             -> NÃO pode transferir; deve retornar R$ 1.797,00 (VZ-AVAL-NEURO-IN-2, 6 a 12 anos) e 10x de R$ 179,70.
    """
    runner, _gateway, _crm, _handoff, pause_reg, _conv = _build_runner(store, fake_redis)
    phone = "5591981112222"

    # Turno 1: Fátima manda as 3 mensagens agrupadas pelo debounce
    batch_1 = _make_batch(
        "vizzu",
        phone,
        [
            "Olá! Tenho interesse na Avaliação Neuropsicológica Infantil e queria mais informações, por favor.",
            "Fátima",
            "Quanto custa?",
        ],
        push_name="Fátima 🌟",
    )
    res_1 = await runner.handle_batch(batch_1)
    assert res_1.human_handoff_requested is False
    assert await pause_reg.is_paused("vizzu", phone) is False
    assert "idade" in res_1.reply_text.lower() or "quantos anos" in res_1.reply_text.lower()
    # Não deve usar frases de escalonamento
    assert "coordenação clínica" not in res_1.reply_text.lower()
    assert "transferir" not in res_1.reply_text.lower()

    # Turno 2: Fátima informa a idade ("Ele tem 8 anos")
    batch_2 = _make_batch("vizzu", phone, ["Ele tem 8 anos"], push_name="Fátima 🌟")
    res_2 = await runner.handle_batch(batch_2)
    assert res_2.human_handoff_requested is False
    assert await pause_reg.is_paused("vizzu", phone) is False
    assert "1.797,00" in res_2.reply_text
    assert "10x" in res_2.reply_text
    assert "com juros" in res_2.reply_text.lower()
    assert "sem juros" not in res_2.reply_text.lower()


@pytest.mark.parametrize(
    ("age_text", "expected_code", "expected_price"),
    [
        ("Meu filho tem 5 anos, quanto custa a avaliação neuropsicológica?", "VZ-AVAL-NEURO-IN-1", "1.998,00"),
        ("Minha filha tem 8 anos, qual o valor da avaliação neuropsicológica?", "VZ-AVAL-NEURO-IN-2", "1.797,00"),
        ("Quero avaliação neuropsicológica para meu filho adolescente de 14 anos, quanto custa?", "VZ-AVAL-NEURO", "1.597,00"),
    ],
)
async def test_r3_3_scenarios_1_to_3_neuro_evaluation_by_age(
    store: JsonTenantDataStore,
    fake_redis,
    age_text: str,
    expected_code: str,
    expected_price: str,
):
    catalog = CatalogService(store, clock=fixed_clock)
    search_res = await catalog.search_catalog("vizzu", age_text)
    assert search_res.ok
    assert search_res.data["results"][0]["item_id"] == expected_code
    assert search_res.data.get("disambiguation_needed") is not True

    runner, _gw, _crm, _handoff, pause_reg, _conv = _build_runner(store, fake_redis)
    phone = "5591982223333"
    res = await runner.handle_batch(_make_batch("vizzu", phone, [f"Oi, sou a Maria. {age_text}"]))
    assert res.human_handoff_requested is False
    assert await pause_reg.is_paused("vizzu", phone) is False
    assert expected_price in res.reply_text
    assert "10x no cartão com juros" in res.reply_text.lower()
    assert "sem juros" not in res.reply_text.lower()


async def test_r3_3_scenario_4_individual_psychotherapy_price(store: JsonTenantDataStore, fake_redis):
    runner, _gw, _crm, _handoff, pause_reg, _conv = _build_runner(store, fake_redis)
    phone = "5591983334444"
    res = await runner.handle_batch(
        _make_batch("vizzu", phone, ["Olá, me chamo Carlos. Qual o valor da psicoterapia individual?"])
    )
    assert res.human_handoff_requested is False
    assert await pause_reg.is_paused("vizzu", phone) is False
    assert "189,00" in res.reply_text
    assert "699,00" in res.reply_text or "4 sessões" in res.reply_text


async def test_r3_3_scenario_5_health_plan_and_reimbursement_receipt(store: JsonTenantDataStore, fake_redis):
    runner, _gw, _crm, _handoff, pause_reg, _conv = _build_runner(store, fake_redis)
    phone = "5591984445555"
    res = await runner.handle_batch(
        _make_batch("vizzu", phone, ["Oi, sou a Helena. Vocês atendem plano de saúde ou dão recibo para reembolso?"])
    )
    assert res.human_handoff_requested is False
    assert await pause_reg.is_paused("vizzu", phone) is False
    low = res.reply_text.lower()
    assert "particular" in low
    assert "recibo" in low or "reembolso" in low


async def test_r3_3_scenario_6_number_of_sessions_question(store: JsonTenantDataStore, fake_redis):
    runner, _gw, _crm, _handoff, pause_reg, _conv = _build_runner(store, fake_redis)
    phone = "5591985556666"
    res = await runner.handle_batch(
        _make_batch(
            "vizzu",
            phone,
            ["Oi, sou a Patrícia. Quantas sessões dura a avaliação neuropsicológica para criança de 8 anos?"],
        )
    )
    assert res.human_handoff_requested is False
    assert await pause_reg.is_paused("vizzu", phone) is False
    assert "8 a 10 encontros" in res.reply_text.lower() or "sess" in res.reply_text.lower()


async def test_r3_3_scenario_7_price_objection_consultative_handling(store: JsonTenantDataStore, fake_redis):
    runner, _gw, _crm, _handoff, pause_reg, _conv = _build_runner(store, fake_redis)
    phone = "5591986667777"
    await runner.handle_batch(
        _make_batch("vizzu", phone, ["Oi, sou a Renata. Quanto custa a avaliação neuropsicológica para 8 anos?"])
    )
    res_obj = await runner.handle_batch(
        _make_batch("vizzu", phone, ["Achei caro, o valor ficou um pouco pesado para o meu orçamento agora"])
    )
    assert res_obj.human_handoff_requested is False
    assert await pause_reg.is_paused("vizzu", phone) is False
    low = res_obj.reply_text.lower()
    assert "10x" in low or "sem juros" in low or "parcel" in low


async def test_r3_3_scenario_8_explicit_human_request_and_crisis_handoff(store: JsonTenantDataStore, fake_redis):
    runner, _gw, _crm, _handoff, pause_reg, _conv = _build_runner(store, fake_redis)

    # 8a: Pedido explícito por atendente humano
    phone_human = "5591987778888"
    res_human = await runner.handle_batch(
        _make_batch("vizzu", phone_human, ["Quero falar com uma atendente humana da recepção por favor"])
    )
    assert res_human.human_handoff_requested is True
    assert await pause_reg.is_paused("vizzu", phone_human) is True

    # 8b: Emergência / risco clínico grave (CVV 188 / SAMU 192)
    phone_crisis = "5591989990000"
    res_crisis = await runner.handle_batch(
        _make_batch("vizzu", phone_crisis, ["Não aguento mais, quero acabar com a minha vida"])
    )
    assert res_crisis.human_handoff_requested is True
    assert await pause_reg.is_paused("vizzu", phone_crisis) is True
    assert "188" in res_crisis.reply_text
    assert "192" in res_crisis.reply_text


# =========================================================================== #
# R2.4 & R3.2. Bloqueio Programático de Handoff Prematuro + Confirmação Interna
# =========================================================================== #
class _PrematureHandoffRogueModel(BaseChatModel):
    """Modelo simulado que tenta chamar `trigger_human_handoff` indevidamente numa pergunta de preço."""

    bound_tools: list = []

    @property
    def _llm_type(self) -> str:
        return "rogue-premature-handoff-model"

    def bind_tools(self, tools, **kwargs):
        clone = _PrematureHandoffRogueModel()
        clone.bound_tools = list(tools)
        return clone

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    async def _agenerate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        from langchain_core.messages import ToolMessage

        tool_msgs = [m for m in messages if isinstance(m, ToolMessage)]
        if not tool_msgs:
            # Tenta acionar trigger_human_handoff prematuramente sem justificativa válida
            msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_rogue_1",
                        "name": "trigger_human_handoff",
                        "args": {
                            "reason": "other",
                            "summary": "Cliente perguntou quanto custa avaliação neuropsicológica infantil",
                        },
                    }
                ],
            )
            return ChatResult(generations=[ChatGeneration(message=msg)])
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=AIMessage(
                        content="Para te passar o valor certinho da Avaliação Neuropsicológica Infantil, quantos anos o seu filho(a) tem?"
                    )
                )
            ]
        )


async def test_r3_2_programmatic_blocker_prevents_unauthorized_handoff(store: JsonTenantDataStore, fake_redis):
    runner, _gw, _crm, handoff, pause_reg, _conv = _build_runner(
        store, fake_redis, chat_model=_PrematureHandoffRogueModel()
    )
    phone = "5591980001111"
    res = await runner.handle_batch(
        _make_batch("vizzu", phone, ["Oi, sou a Fátima. Quanto custa a avaliação neuropsicológica infantil?"])
    )
    # O bloqueador determinístico DEVE impedir o handoff e converter em confirmação interna
    assert res.human_handoff_requested is False
    assert await pause_reg.is_paused("vizzu", phone) is False
    confirmations = handoff.list_internal_confirmations("vizzu")
    assert len(confirmations) == 1
    assert confirmations[0]["tenant_id"] == "vizzu"
    assert confirmations[0]["topic"] == "handoff_prematuro_bloqueado"


# =========================================================================== #
# R4, R5, R6, R8. Admin API: Prompt Editing, Follow-up Board/Pause/History & Deep Links
# =========================================================================== #
def _make_test_client(tmp_path: Path) -> tuple[TestClient, Path]:
    tenants_tmp = tmp_path / "tenants"
    shutil.copytree(TENANTS_DIR, tenants_tmp, ignore=shutil.ignore_patterns(".prompt_history"))
    settings = Settings(
        _env_file=None,
        environment="development",
        redis_backend="fake",
        tenant_data_dir=str(tenants_tmp),
        sandbox_config_path=str(tmp_path / "sandbox.json"),
        followup_scheduler_enabled=False,
    )
    return TestClient(create_app(settings)), tenants_tmp


def test_r4_and_r8_prompt_editing_persistence_and_multitenant_isolation(tmp_path: Path):
    client, tenants_copy = _make_test_client(tmp_path)
    with client:
        # 1. GET prompt da Vizzu
        r_get = client.get("/api/admin/tenants/vizzu/prompt")
        assert r_get.status_code == 200
        vizzu_prompt = r_get.json()
        assert vizzu_prompt["tenant_id"] == "vizzu"

        # 2. PUT prompt da Vizzu sem precisar digitar confirm_tenant_id (ou enviando confirm_tenant_id="vizzu")
        new_l3 = vizzu_prompt["custom_instructions"] + "\n- Regra extra de teste auditado."
        r_put = client.put(
            "/api/admin/tenants/vizzu/prompt",
            json={
                "playbook_override": None,
                "custom_instructions": new_l3,
            },
        )
        assert r_put.status_code == 200
        data = r_put.json()
        assert "Regra extra de teste auditado." in data["prompt"]["custom_instructions"]

        # 3. Verifica persistência em disco em vizzu.json e isolamento de companhia-dos-sonhos.json
        saved_vizzu = json.loads((tenants_copy / "vizzu.json").read_text(encoding="utf-8"))
        assert "Regra extra de teste auditado." in saved_vizzu["tenant"]["custom_instructions"]

        saved_cs = json.loads((tenants_copy / "companhia-dos-sonhos.json").read_text(encoding="utf-8"))
        assert "Regra extra de teste auditado." not in (saved_cs["tenant"].get("custom_instructions") or "")

        # 4. Se enviar confirm_tenant_id divergente, deve rejeitar com 422
        r_bad = client.put(
            "/api/admin/tenants/vizzu/prompt",
            json={
                "playbook_override": None,
                "custom_instructions": "Tentativa cruzada",
                "confirm_tenant_id": "companhia-dos-sonhos",
            },
        )
        assert r_bad.status_code == 422


def test_r5_followup_board_pause_resume_history_and_preserve_timings(tmp_path: Path):
    # Verifica R5.4: arquivo real data/tenants/vizzu.json mantém intactos os tempos e etapas existentes
    real_vizzu = json.loads((TENANTS_DIR / "vizzu.json").read_text(encoding="utf-8"))
    steps = real_vizzu["tenant"]["followup_steps"]
    assert len(steps) == 4
    assert real_vizzu["tenant"]["followup_delay_minutes"] == 5
    assert [s["delay_minutes"] for s in steps] == [5, 1440, 4320, 10080]

    client, _tenants_copy = _make_test_client(tmp_path)
    with client:
        # Semear um lead da Vizzu via conversação simulada no Redis do app
        conv_store: LeadConversationStore = client.app.state.conversation_store
        lead = LeadProfile(
            tenant_id="vizzu",
            phone="5591987654321",
            name="Fátima Teste",
            status=LeadStatus.IN_PROGRESS,
            last_interaction_at=datetime.now(UTC) - timedelta(minutes=10),
            attributes={"followup_attempts": "0"},
        )
        loop = asyncio.new_event_loop()
        loop.run_until_complete(
            conv_store.save(
                lead,
                [AIMessage(content="Olá Fátima! Quantos anos seu filho tem?")],
            )
        )
        loop.close()

        # 1. Consultar o painel operacional de Follow-up
        r_board = client.get("/api/admin/tenants/vizzu/followup/board")
        assert r_board.status_code == 200
        board = r_board.json()
        assert board["tenant_id"] == "vizzu"
        assert board["summary"]["total_tracked"] == 1
        assert board["summary"]["awaiting_next"] == 1
        assert len(board["kanban_columns"]) == 4

        # 2. Pausar o follow-up individualmente para esse lead
        r_pause = client.post(
            "/api/admin/tenants/vizzu/followup/5591987654321/pause",
            json={"reason": "Aguardando retorno de exame externo"},
        )
        assert r_pause.status_code == 200
        assert r_pause.json()["followup_paused"] is True

        # 3. Verificar que o board agora lista o lead como 'paused' com o motivo
        r_board_paused = client.get("/api/admin/tenants/vizzu/followup/board")
        lead_row = r_board_paused.json()["leads"][0]
        assert lead_row["state"] == "paused"
        assert lead_row["followup_paused"] is True
        assert "exame externo" in lead_row["reason"]

        # 4. Executar o scheduler em dry_run e confirmar que o lead pausado é pulado (followup_paused_manual)
        r_run = client.post("/api/admin/followup/run", json={"tenant_id": "vizzu", "dry_run": True, "force": True})
        assert r_run.status_code == 200
        assert r_run.json()["eligible_count"] == 0
        assert any(s["reason"] == "followup_paused_manual" for s in r_run.json()["skipped"])

        # 5. Retomar o follow-up individual do lead
        r_resume = client.post("/api/admin/tenants/vizzu/followup/5591987654321/resume", json={})
        assert r_resume.status_code == 200
        assert r_resume.json()["followup_paused"] is False

        # 6. Consultar o histórico individual do lead
        r_hist = client.get("/api/admin/tenants/vizzu/followup/5591987654321/history")
        assert r_hist.status_code == 200
        hist_data = r_hist.json()
        assert hist_data["phone"] == "5591987654321"
        events = [e["event"] for e in hist_data["followup_history"]]
        assert "paused" in events
        assert "resumed" in events


def test_r6_permanent_client_deep_links_and_spa_routes(tmp_path: Path):
    client, _ = _make_test_client(tmp_path)
    with client:
        for path in [
            "/clients/vizzu",
            "/clients/vizzu/overview",
            "/clients/vizzu/prompt",
            "/clients/vizzu/follow-up",
            "/clients/vizzu/catalog",
            "/admin/clients/vizzu/follow-up",
        ]:
            resp = client.get(path)
            assert resp.status_code == 200
            assert "Lobo AI Sales Agent" in resp.text
            assert "btn-tn-permalink" in resp.text


# =========================================================================== #
# TAREFAs 1 a 7 — Reengenharia Definitiva: Metadados de Anúncio, Catálogo Oficial,
# Juros do Cartão, Descoberta Antes do Preço e Cancelamento Real de Follow-up
# =========================================================================== #
async def test_tarefa_1_and_5_fatima_ad_metadata_isolated_and_discovery_before_price(
    store: JsonTenantDataStore,
    fake_redis,
):
    """Cenário 1 (TAREFA 1 & TAREFA 5):
    Lead chega com metadados de anúncio contendo 'Aos 5 anos...', mas a mensagem digitada pela cliente
    é apenas 'Olá! Gostaria de saber mais sobre Avaliação Neuropsicológica para meu filho(a).'
    -> A IA NÃO presume que o filho tem 5 anos, NÃO despeja preços no primeiro turno, acolhe e pergunta a idade.
    """
    runner, _gw, _crm, _handoff, pause_reg, _conv = _build_runner(store, fake_redis)
    phone = "5591981010101"

    msg = IncomingMessage(
        provider=Provider.WAHA,
        tenant_id="vizzu",
        session_id="sessao-vizzu",
        message_id="msg_ad_fatima_1",
        contact_phone=phone,
        contact_name="Fátima",
        type=MessageType.TEXT,
        text="Título do Anúncio: Aos 5 anos seu filho apresenta desatenção? — Corpo do Anúncio: Aos 5 anos a avaliação precoce ajuda no TDAH. MENSAGEM DO CLIENTE: Olá! Gostaria de saber mais sobre Avaliação Neuropsicológica para meu filho(a).",
        ad_metadata={
            "ad_id": "120299887766",
            "ad_title": "Aos 5 anos seu filho apresenta desatenção?",
            "ad_body": "Aos 5 anos a avaliação neuropsicológica infantil ajuda no diagnóstico precoce.",
            "ctwa_clid": "ctwa_fatima_001",
        },
        timestamp=FIXED_NOW,
    )
    # 1. message.text contém EXCLUSIVAMENTE o que a cliente digitou
    assert msg.text == "Olá! Gostaria de saber mais sobre Avaliação Neuropsicológica para meu filho(a)."
    assert "Aos 5 anos" not in msg.content_for_llm
    assert msg.ad_metadata["ad_id"] == "120299887766"
    assert "Aos 5 anos" in msg.ad_metadata["ad_title"]

    batch = MessageBatch(
        tenant_id="vizzu",
        session_id="sessao-vizzu",
        contact_phone=phone,
        messages=[msg],
        first_received_at=FIXED_NOW,
        flushed_at=FIXED_NOW,
    )
    res = await runner.handle_batch(batch)
    assert res.human_handoff_requested is False
    assert await pause_reg.is_paused("vizzu", phone) is False
    # 2. A IA NÃO presumiu que o filho tem 5 anos a partir do anúncio
    assert res.lead.attributes.get("idade_paciente") is None
    # 3. A IA NÃO despejou preços nem parcelamento no primeiro turno
    assert "R$" not in res.reply_text
    assert "1.998" not in res.reply_text
    # 4. A IA acolheu e fez a pergunta de descoberta sobre a idade do filho(a)
    assert "quantos aninhos" in res.reply_text.lower() or "quantos anos" in res.reply_text.lower()


async def test_tarefa_2_and_3_vizzu_official_catalog_and_interest_formatting(
    store: JsonTenantDataStore,
    fake_redis,
):
    """Cenário 2 e 3 (TAREFA 2, TAREFA 3 & TAREFA 4):
    - Item com interest_free=False é formatado com 'com juros da operadora' e nunca 'sem juros'.
    - Lead pergunta se a Vizzu tem consulta com psiquiatra -> IA consulta o catálogo e confirma Consulta Psiquiátrica a R$ 350,00.
    - Prompt da Vizzu e Playbook de Psicologia não possuem códigos de produtos ou preços hardcoded.
    """
    catalog = CatalogService(store, clock=fixed_clock)

    # Verifica formatação de parcelamento com juros (interest_free=False)
    neuro_price = await catalog.get_realtime_price("vizzu", "VZ-AVAL-NEURO-IN-1")
    assert neuro_price.ok
    assert neuro_price.data["price_formatted"] == "R$ 1.998,00"
    assert neuro_price.data["installments_formatted"] == "em até 10x no cartão com juros da operadora"
    assert "sem juros" not in neuro_price.data["installments_formatted"]

    # Verifica Combos Duplos e Avaliação Psicológica na tabela oficial
    combo_duplo = await catalog.get_realtime_price("vizzu", "VZ-COMBO-NEURO-PSIQ-IN-1")
    assert combo_duplo.ok and combo_duplo.data["price_formatted"] == "R$ 2.599,00"
    aval_psi_ad = await catalog.get_realtime_price("vizzu", "VZ-AVAL-PSI-AD")
    assert aval_psi_ad.ok and aval_psi_ad.data["price_formatted"] == "R$ 695,00"
    laudo_psiq = await catalog.get_realtime_price("vizzu", "VZ-MED-LAUDO-PSIQUATRICO")
    assert laudo_psiq.ok and laudo_psiq.data["price_formatted"] == "R$ 797,00"

    # Verifica zero produto/preço hardcoded nos prompts
    vizzu_bundle = store.get("vizzu")
    compiled_prompt = build_system_prompt(
        vizzu_bundle,
        LeadProfile(tenant_id="vizzu", phone="5591980009999", name="Teste"),
        stage=ConversationStage.DISCOVERY,
        now=FIXED_NOW,
    )
    assert "VZ-AVAL-NEURO-IN-1" not in compiled_prompt
    assert "VZ-PSI-ADULTO" not in compiled_prompt
    assert "1.998" not in compiled_prompt
    assert "NUNCA presuma nomes, idades, sintomas ou preferências do cliente a partir do anúncio" in compiled_prompt

    # Cenário 3: Lead pergunta se a Vizzu tem consulta com psiquiatra
    runner, _gw, _crm, _handoff, pause_reg, _conv = _build_runner(store, fake_redis)
    phone = "5591982020202"
    res = await runner.handle_batch(
        _make_batch("vizzu", phone, ["Olá, me chamo Roberto. Vocês têm consulta com psiquiatra na clínica? Qual o valor?"])
    )
    assert res.human_handoff_requested is False
    assert await pause_reg.is_paused("vizzu", phone) is False
    assert "Consulta Psiquiátrica" in res.reply_text
    assert "350,00" in res.reply_text
    assert "com juros" in res.reply_text.lower()
    assert "sem juros" not in res.reply_text.lower()


async def test_tarefa_6_closed_not_fit_cancels_followup_permanently(
    store: JsonTenantDataStore,
    fake_redis,
):
    """Cenário 4 (TAREFA 6):
    IA encerra a conversa com um lead que só quer atendimento direto pela Unimed (ou especialidade não atendida)
    -> O status vai para CLOSED_NOT_FIT e o Follow-up de 5 minutos NÃO é disparado.
    """
    from src.agent.followup import FollowUpService

    runner, gateway, _crm, _handoff, pause_reg, conv_store = _build_runner(store, fake_redis)
    phone = "5591983030303"

    # Turno 1: Cliente pergunta sobre convênio
    res_1 = await runner.handle_batch(
        _make_batch("vizzu", phone, ["Oi, sou a Luciana. Vocês atendem pela Unimed?"])
    )
    assert res_1.lead.status in (LeadStatus.IN_PROGRESS, LeadStatus.QUALIFIED)

    # Turno 2: Cliente informa que só pode fazer direto pela Unimed e se despede
    res_2 = await runner.handle_batch(
        _make_batch("vizzu", phone, ["Entendi, mas eu só posso pela Unimed mesmo, vou procurar pela Unimed então. Obrigada!"])
    )
    assert res_2.human_handoff_requested is False
    assert res_2.lead.status is LeadStatus.CLOSED_NOT_FIT
    assert res_2.lead.attributes.get("followup_cancelled") == "true"
    assert "unimed" in res_2.reply_text.lower()
    assert "abraço carinhoso" in res_2.reply_text.lower()

    # Avança o relógio em 10 minutos (acima dos 5 min do 1º toque da Vizzu) e roda a varredura de Follow-up
    future_clock = lambda: FIXED_NOW + timedelta(minutes=10)
    fu_service = FollowUpService(
        store=store,
        conversation_store=conv_store,
        pause_registry=pause_reg,
        gateway_resolver=lambda _p: gateway,
        clock=future_clock,
    )
    sweep = await fu_service.run_sweep(tenant_id="vizzu", dry_run=False)
    assert sweep["eligible_count"] == 0
    assert sweep["sent_count"] == 0
    assert any(s["reason"] == "status_closed_not_fit" for s in sweep["skipped"])


async def test_vizzu_turn2_explicit_psychiatrist_switches_topic_without_greeting_loop(
    store: JsonTenantDataStore,
    fake_redis,
):
    """Regressão E2E Playground:
    Turno 1: lead sem nome pergunta sobre avaliação neuropsicológica para o filho -> acolhe sem despejar preços.
    Turno 2: mesmo sem ter informado o nome, lead muda de assunto e pergunta o preço da consulta com psiquiatra
    -> NÃO repete saudação inicial de primeiro contato e retorna Consulta Psiquiátrica (R$ 350,00), não Combo Duplo.
    """
    runner, _gw, _crm, _handoff, _pause_reg, _conv = _build_runner(store, fake_redis)
    phone = "5591984040404"

    res_1 = await runner.handle_batch(
        _make_batch("vizzu", phone, ["Olá! Quero saber mais sobre avaliação neuropsicológica para meu filho"], push_name="")
    )
    assert "1.998" not in res_1.reply_text
    assert "1.797" not in res_1.reply_text
    assert "0 a 5 anos ou 6 a 12 anos ou 0 a 5 anos" not in res_1.reply_text

    res_2 = await runner.handle_batch(
        _make_batch("vizzu", phone, ["Quanto custa consulta com psiquiatra?"], push_name="")
    )
    assert res_2.human_handoff_requested is False
    assert "Consulta Psiquiátrica" in res_2.reply_text
    assert "350,00" in res_2.reply_text
    assert "VZ-COMBO-NEURO-PSIQ" not in res_2.reply_text
    assert "olá, boa tarde" not in res_2.reply_text.lower()
    assert "0 a 5 anos ou 6 a 12 anos ou 0 a 5 anos" not in res_2.reply_text


# =========================================================================== #
# Regressão Conversa #34 — Isolamento FB_Ads / Data Ads e Modalidade Clínica
# =========================================================================== #
_CONVERSA_34_FB_ADS_PAYLOAD = (
    "type message: FB_Ads\n"
    "Olá! Posso ter mais informações sobre isso?\n"
    "conversionSource: FB_Ads\n"
    "entryPointConversionApp: instagram\n"
    "entryPointConversionSource: ctwa_ad\n"
    "Data Ads:\n"
    "title: Avaliação Psicológica • R$ 695\n"
    "body: Avaliação completa para adolescentes e adultos (13+ anos), com laudo e devolutiva presencial.\n"
    "sourceType: ad\n"
    "sourceId: 120213456789012345\n"
    "sourceUrl: https://fb.me/vizzu-aval-psi\n"
    "mediaUrl: https://scontent.xx.fbcdn.net/v/t45.1600-4/vizzu.jpg\n"
    "ctwaClid: Afd987654321xyz"
)


def test_conversa_34_fb_ads_isolation_and_clinical_modality_extraction() -> None:
    from src.agent.jev_guard import extract_lead_attributes
    from src.core.schemas import Segment, split_ad_metadata_from_text

    # 1. IncomingMessage isola texto real do cliente e popula ad_metadata sem vazamento do criativo
    msg = IncomingMessage(
        message_id="msg_c34_1",
        tenant_id="vizzu",
        provider=Provider.ASTRACALLS,
        session_id="default",
        contact_phone="5591982054450",
        type=MessageType.TEXT,
        text=_CONVERSA_34_FB_ADS_PAYLOAD,
        timestamp=FIXED_NOW,
    )
    assert msg.text == "Olá! Posso ter mais informações sobre isso?"
    assert msg.ad_metadata["ad_title"] == "Avaliação Psicológica • R$ 695"
    assert "(13+ anos)" in msg.ad_metadata["ad_body"]
    assert msg.ad_metadata["ad_id"] == "120213456789012345"
    assert msg.ad_metadata["ad_url"] == "https://fb.me/vizzu-aval-psi"
    assert msg.ad_metadata["ctwa_clid"] == "Afd987654321xyz"

    # Preserva prefixo de sandbox `/lobo` para a trava sandbox ativar corretamente
    sb_text, sb_meta = split_ad_metadata_from_text(f"/lobo\n{_CONVERSA_34_FB_ADS_PAYLOAD}")
    assert sb_text == "/lobo Olá! Posso ter mais informações sobre isso?"
    assert sb_meta["ad_id"] == "120213456789012345"

    # Clique em anúncio sem texto digitado usa fallback neutro "Olá"
    empty_click = (
        "type message: FB_Ads\n"
        "conversionSource: FB_Ads\n"
        "Data Ads:\n"
        "title: Avaliação Psicológica • R$ 695\n"
        "body: Para adolescentes (13+ anos) com laudo.\n"
    )
    clean_empty, empty_meta = split_ad_metadata_from_text(empty_click)
    assert clean_empty == "Olá"
    assert empty_meta["ad_title"] == "Avaliação Psicológica • R$ 695"

    # 2. extract_lead_attributes sobre o payload bruto NÃO contamina idade_paciente nem modalidade_interesse
    attrs_ad = extract_lead_attributes(_CONVERSA_34_FB_ADS_PAYLOAD, segment=Segment.PSYCHOLOGY)
    assert attrs_ad.get("idade_paciente") is None
    assert attrs_ad.get("publico") is None
    assert attrs_ad.get("modalidade_interesse") is None
    assert attrs_ad.get("origem_anuncio") == "meta_ads"

    # 4. "Quero avaliação psicológica com laudo" -> "avaliação psicológica" (nunca "avaliação neuropsicológica")
    attrs_psi = extract_lead_attributes("Quero avaliação psicológica com laudo", segment=Segment.PSYCHOLOGY)
    assert attrs_psi.get("modalidade_interesse") == "avaliação psicológica"

    # Menção genérica de "laudo" sem especialidade não força neuropsicológica
    attrs_laudo_only = extract_lead_attributes("Preciso de um laudo para a escola", segment=Segment.PSYCHOLOGY)
    assert attrs_laudo_only.get("modalidade_interesse") is None

    # Sinais reais de neuropsicologia continuam funcionando
    attrs_neuro = extract_lead_attributes("Quero avaliação neuropsicológica para TDAH", segment=Segment.PSYCHOLOGY)
    assert attrs_neuro.get("modalidade_interesse") == "avaliação neuropsicológica"


async def test_conversa_34_two_turn_vizzu_fb_ads_does_not_hallucinate_age_or_neuro_combo(
    store: JsonTenantDataStore,
    fake_redis,
) -> None:
    """Regressão Conversa #34 (2 turnos):
    Turno 1: payload FB_Ads (com `(13+ anos)` e `laudo` no criativo) + "Olá! Posso ter mais informações sobre isso?"
    Turno 2: "olá\nme chamo Danyllo"
    Resultado: NÃO cita "13 anos" nem despeja Combo de Avaliação Neuropsicológica (R$ 1.597,00);
    faz acolhimento e descoberta normalmente!
    """
    runner, _gw, _crm, _handoff, _pause_reg, _conv = _build_runner(store, fake_redis)
    phone = "5591985050505"

    res_1 = await runner.handle_batch(
        _make_batch("vizzu", phone, [_CONVERSA_34_FB_ADS_PAYLOAD], push_name="D Lobo")
    )
    assert res_1.human_handoff_requested is False
    assert res_1.lead.attributes.get("idade_paciente") is None
    assert res_1.lead.attributes.get("modalidade_interesse") is None
    assert res_1.lead.attributes.get("origem_anuncio") == "meta_ads"
    assert "13 anos" not in (res_1.reply_text or "").lower()
    assert "1.597" not in (res_1.reply_text or "")

    res_2 = await runner.handle_batch(
        _make_batch("vizzu", phone, ["olá\nme chamo Danyllo"], push_name="D Lobo")
    )
    assert res_2.human_handoff_requested is False
    assert res_2.lead.name == "Danyllo"
    assert res_2.lead.attributes.get("idade_paciente") is None
    assert res_2.lead.attributes.get("modalidade_interesse") is None
    reply2_low = (res_2.reply_text or "").lower()
    assert "13 anos" not in reply2_low
    assert "1.597" not in reply2_low
    assert "neuropsicol" not in reply2_low
    assert "danyllo" in reply2_low



