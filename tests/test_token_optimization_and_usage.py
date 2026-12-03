"""Testes de otimização de tokens, prompt caching, roteamento econômico de follow-up e telemetria de custos."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fakeredis.aioredis
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from main import create_app
from src.agent.followup import FollowUpService, resolve_followup_model_name
from src.agent.graph import LeadConversationStore, SalesAgentRunner
from src.agent.nodes import (
    _compact_tool_payload,
    _trim_history_window,
    create_gemini_chat_model,
    create_openai_chat_model,
)
from src.agent.prompts import (
    build_static_prompt_prefix,
    build_system_prompt,
    kernel_prompt,
)
from src.agent.state import ConversationStage
from src.config import Settings
from src.core.schemas import (
    SUPPORTED_LLM_MODELS,
    IncomingMessage,
    LeadProfile,
    LeadStatus,
    MessageBatch,
    MessageType,
    Provider,
    TenantConfig,
)
from src.core.usage import (
    MODEL_PRICING_USD_PER_1M,
    UsageTracker,
    estimate_cost_usd,
    extract_llm_usage,
)
from src.tools.calendar import CalendarService, InMemoryBookingRepository
from src.tools.catalog import CatalogService
from src.tools.handoff import AIPauseRegistry, HandoffService
from src.tools.tenant_data import JsonTenantDataStore

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TENANTS_DIR = PROJECT_ROOT / "data" / "tenants"
FIXED_NOW = datetime(2026, 12, 3, 14, 0, tzinfo=timezone.utc)


def test_gemini_flash_lite_registered_and_instantiates_safely() -> None:
    assert SUPPORTED_LLM_MODELS[0] == "default"
    assert SUPPORTED_LLM_MODELS[1] == "gemini-3.5-flash-lite"
    assert "gemini-3.5-flash-lite" in MODEL_PRICING_USD_PER_1M

    html = (PROJECT_ROOT / "static" / "admin" / "index.html").read_text(encoding="utf-8")
    js = (PROJECT_ROOT / "static" / "admin" / "app.js").read_text(encoding="utf-8")
    assert 'value="gemini-3.5-flash-lite"' in html
    assert '"gemini-3.5-flash-lite"' in js
    assert "Econômico" in js

    settings = Settings(
        _env_file=None,
        environment="development",
        redis_backend="fake",
        google_api_key="test-google-key",
        openai_api_key="sk-test-openai-key",
        llm_thinking_level="low",
        llm_max_output_tokens=1024,
    )

    lite = create_gemini_chat_model(settings, model_name="gemini-3.5-flash-lite")
    assert getattr(lite, "_llm_type", None) == "chat-google-generative-ai"
    assert getattr(lite, "max_output_tokens", None) == 1024
    # gemini-3.5-flash-lite usa thinking_level="minimal" por padrão quando config é low/minimal
    tc = getattr(lite, "thinking_config", None)
    assert isinstance(tc, dict) and tc.get("thinking_level") == "minimal"

    hydro = create_gemini_chat_model(settings, model_name="gemini-4-hydrogen")
    assert getattr(hydro, "max_output_tokens", None) == 1024
    tc_h = getattr(hydro, "thinking_config", None)
    assert isinstance(tc_h, dict) and tc_h.get("thinking_level") == "low"

    luna = create_openai_chat_model(settings, "gpt-6-luna", reasoning_effort_override="minimal")
    assert getattr(luna, "model_name", None) == "gpt-6-luna"
    assert getattr(luna, "max_tokens", None) == 1024
    # OpenAI GPT-6 mapeia "minimal" -> "none" (HTTP 200)
    assert getattr(luna, "reasoning_effort", None) == "none"

    sol = create_openai_chat_model(settings, "gpt-6.2-sol")
    assert getattr(sol, "reasoning_effort", None) == "low"


def test_thinking_and_reasoning_fallback_never_crashes_when_sdk_rejects_params(monkeypatch: pytest.MonkeyPatch) -> None:
    import langchain_google_genai
    import langchain_openai

    calls_g: list[dict[str, Any]] = []
    calls_o: list[dict[str, Any]] = []

    class _StrictGemini:
        model_fields = {"thinking_level": object(), "max_output_tokens": object()}

        def __init__(self, **kwargs: Any) -> None:
            calls_g.append(kwargs)
            if "thinking_level" in kwargs or "thinking_config" in kwargs:
                raise TypeError("unsupported thinking param")
            self.kwargs = kwargs

    class _StrictOpenAI:
        model_fields = {"reasoning_effort": object(), "max_tokens": object()}

        def __init__(self, **kwargs: Any) -> None:
            calls_o.append(kwargs)
            if "reasoning_effort" in kwargs or "max_completion_tokens" in kwargs:
                raise TypeError("unsupported reasoning param")
            self.kwargs = kwargs

    monkeypatch.setattr(langchain_google_genai, "ChatGoogleGenerativeAI", _StrictGemini)
    monkeypatch.setattr(langchain_openai, "ChatOpenAI", _StrictOpenAI)

    settings = Settings(
        _env_file=None,
        environment="development",
        redis_backend="fake",
        google_api_key="test-google-key",
        openai_api_key="sk-test-openai-key",
    )

    g = create_gemini_chat_model(settings, model_name="gemini-3.5-flash-lite")
    assert len(calls_g) == 2
    assert "thinking_level" not in g.kwargs
    assert g.kwargs["max_output_tokens"] == 1024

    o = create_openai_chat_model(settings, "gpt-6.2-sol")
    assert len(calls_o) == 2
    assert "reasoning_effort" not in o.kwargs
    assert o.kwargs["max_tokens"] == 1024


def test_static_prompt_prefix_identical_across_turns_and_layer1_trimmed() -> None:
    store = JsonTenantDataStore(TENANTS_DIR, allow_demo=True)
    comp = store.get("companhia-dos-sonhos")

    # Camada 1 reduzida >35% (de ~18.737 chars para <= 12.000 chars) e compilado <= 15.000 chars
    k = kernel_prompt()
    assert len(k) <= 12_000

    p1 = build_system_prompt(
        comp,
        LeadProfile(tenant_id="companhia-dos-sonhos", phone="5591982054450", status=LeadStatus.IN_PROGRESS),
        stage=ConversationStage.DISCOVERY,
        now=datetime(2026, 12, 3, 9, 15, tzinfo=timezone.utc),
        effective_model="gemini-3.5-flash-lite",
    )
    p2 = build_system_prompt(
        comp,
        LeadProfile(
            tenant_id="companhia-dos-sonhos",
            phone="5591999991234",
            name="Danyllo",
            status=LeadStatus.QUALIFIED,
            attributes={"tamanho": "casal", "bairro": "Marco"},
        ),
        stage=ConversationStage.OFFER_CATALOG,
        now=datetime(2026, 12, 10, 19, 45, tzinfo=timezone.utc),
        history=[HumanMessage(content="Oi"), AIMessage(content="Olá! Como posso te chamar?")],
        effective_model="gpt-6-luna",
    )
    assert len(p1) <= 15_000

    prefix = build_static_prompt_prefix(comp)
    assert len(prefix) >= 9_000
    # Prefixo 100% idêntico byte-a-byte entre turnos, datas, leads e modelos diferentes (Prompt Caching!)
    assert p1.startswith(prefix)
    assert p2.startswith(prefix)
    assert p1[: len(prefix)] == p2[: len(prefix)]
    # Dados dinâmicos ficam estritamente após o prefixo estático
    assert "2026-12-03" not in prefix
    assert "Danyllo" not in prefix
    assert "gemini-3.5-flash-lite" not in prefix


def test_history_window_trimming_without_orphan_tool_message_and_tool_compaction() -> None:
    msgs: list[BaseMessage] = []
    for i in range(10):
        msgs.append(HumanMessage(content=f"pergunta {i}"))
        msgs.append(AIMessage(content="", tool_calls=[{"id": f"c_{i}", "name": "search_catalog", "args": {}}]))
        msgs.append(ToolMessage(content='{"ok": true}', tool_call_id=f"c_{i}", name="search_catalog"))
        msgs.append(AIMessage(content=f"resposta {i}"))

    # Total 40 msgs; janela de 14 cairia exatamente no meio de um par AIMessage/ToolMessage
    trimmed = _trim_history_window(msgs, 14)
    assert len(trimmed) <= 14
    assert len(trimmed) > 0
    assert not isinstance(trimmed[0], ToolMessage)
    assert trimmed[-1].content == "resposta 9"

    # Compactação de ToolMessage remove None, "", [] e {} mas preserva 0, False, formatted_card e mídias
    raw_payload = {
        "tool": "search_catalog",
        "ok": True,
        "requires_human": False,
        "reason": None,
        "agent_instruction": "",
        "data": {
            "results": [
                {
                    "name": "Colchão Prime Casal",
                    "price": 2899.0,
                    "fee": 0,
                    "in_stock": True,
                    "notes": "",
                    "empty_list": [],
                    "empty_dict": {},
                    "images": ["/media/catalog/x.jpg"],
                    "videos": [],
                    "formatted_card": "*Colchão Prime Casal*\nR$ 2.899,00",
                }
            ]
        },
    }
    compact = _compact_tool_payload(raw_payload)
    assert "reason" not in compact
    assert "agent_instruction" not in compact
    assert compact["requires_human"] is False
    item = compact["data"]["results"][0]
    assert item["fee"] == 0
    assert item["in_stock"] is True
    assert item["formatted_card"] == "*Colchão Prime Casal*\nR$ 2.899,00"
    assert item["images"] == ["/media/catalog/x.jpg"]
    assert "notes" not in item
    assert "empty_list" not in item
    assert "empty_dict" not in item
    assert "videos" not in item


def test_followup_economic_model_routing() -> None:
    settings = Settings(
        _env_file=None,
        environment="development",
        redis_backend="fake",
        google_api_key="test-google-key",
        openai_api_key="sk-test-openai-key",
    )

    # Família Gemini cara -> gemini-3.5-flash-lite
    for expensive_g in ("gemini-4-hydrogen", "gemini-4-argon", "gemini-3-pro", "gemini-2.5-pro"):
        t_cfg = TenantConfig(tenant_id="t1", display_name="Loja", llm_model=expensive_g)
        assert resolve_followup_model_name(t_cfg, settings) == "gemini-3.5-flash-lite"

    # Família OpenAI cara -> gpt-6-luna
    for expensive_o in ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra"):
        t_cfg = TenantConfig(tenant_id="t1", display_name="Loja", llm_model=expensive_o)
        assert resolve_followup_model_name(t_cfg, settings) == "gpt-6-luna"

    # Modelos já econômicos são mantidos
    for econ in ("gpt-6-luna", "gemini-3.5-flash-lite", "gemini-3.8-flash"):
        t_cfg = TenantConfig(tenant_id="t1", display_name="Loja", llm_model=econ)
        assert resolve_followup_model_name(t_cfg, settings) == econ

    # Override explícito via .env (`FOLLOWUP_LLM_MODEL`) tem prioridade máxima
    override_settings = settings.model_copy(update={"followup_llm_model": "gpt-6-luna"})
    t_cfg = TenantConfig(tenant_id="t1", display_name="Loja", llm_model="gemini-4-argon")
    assert resolve_followup_model_name(t_cfg, override_settings) == "gpt-6-luna"

    # Instanciação real no FollowUpService usa o modelo econômico com thinking minimal/none
    fu = FollowUpService(
        store=JsonTenantDataStore(TENANTS_DIR, allow_demo=True),
        conversation_store=LeadConversationStore(),
        pause_registry=AIPauseRegistry(None),
        gateway_resolver=lambda _p: None,
        settings=settings,
    )
    resolved_oa = fu._resolve_followup_llm(TenantConfig(tenant_id="t1", display_name="Loja", llm_model="gpt-6.2-sol"))
    assert resolved_oa is not None
    assert getattr(resolved_oa, "model_name", None) == "gpt-6-luna"
    assert getattr(resolved_oa, "reasoning_effort", None) == "none"

    resolved_gem = fu._resolve_followup_llm(TenantConfig(tenant_id="t1", display_name="Loja", llm_model="gemini-4-hydrogen"))
    assert resolved_gem is not None
    assert getattr(resolved_gem, "model", None) == "gemini-3.5-flash-lite"


class _FakeUsageLLM(BaseChatModel):
    """LLM fake que retorna usage_metadata realista (input + cache_read + output + reasoning)."""

    model_name: str = "gemini-3.5-flash-lite"

    @property
    def _llm_type(self) -> str:
        return "fake-usage"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
        msg = AIMessage(
            content="Oi! Tudo bem? Como posso te chamar?",
            usage_metadata={
                "input_tokens": 4000,
                "output_tokens": 200,
                "total_tokens": 4200,
                "input_token_details": {"cache_read": 3000},
                "output_token_details": {"reasoning": 40},
            },
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.mark.asyncio
async def test_usage_tracker_cost_math_runner_and_admin_endpoint(tmp_path: Path) -> None:
    # 1. Extração de uso (Gemini/OpenAI + determinístico zerado) e cálculo de custo com desconto de cache
    sample_msg = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": 1_000_000,
            "output_tokens": 100_000,
            "total_tokens": 1_100_000,
            "input_token_details": {"cache_read": 800_000},
            "output_token_details": {"reasoning": 20_000},
        },
    )
    extracted = extract_llm_usage(sample_msg)
    assert extracted == {
        "input_tokens": 1_000_000,
        "cached_tokens": 800_000,
        "output_tokens": 100_000,
        "reasoning_tokens": 20_000,
        "total_tokens": 1_100_000,
    }
    assert extract_llm_usage(AIMessage(content="sem metadados")) == {
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "reasoning_tokens": 0,
        "total_tokens": 0,
    }

    # gpt-6-luna: input=0.10, cached=0.01, output=0.50 por 1M
    # uncached=200k*0.10/1M=0.02 + cached=800k*0.01/1M=0.008 + out=100k*0.50/1M=0.05 = 0.078 USD
    cost_luna = estimate_cost_usd("gpt-6-luna", input_tokens=1_000_000, cached_tokens=800_000, output_tokens=100_000)
    assert abs(cost_luna - 0.078) < 1e-6

    # 2. UsageTracker no fakeredis gravando turno real via SalesAgentRunner
    fake_redis = fakeredis.aioredis.FakeRedis()
    tracker = UsageTracker(fake_redis)
    store = JsonTenantDataStore(TENANTS_DIR, allow_demo=True)
    conv = LeadConversationStore(fake_redis)
    pause = AIPauseRegistry(fake_redis)
    settings = Settings(
        _env_file=None,
        environment="test",
        redis_backend="fake",
        allow_demo_data=True,
        usd_to_brl_rate=5.80,
    )
    runner = SalesAgentRunner(
        store=store,
        catalog=CatalogService(store, clock=lambda: FIXED_NOW),
        calendar=CalendarService(store, InMemoryBookingRepository(), clock=lambda: FIXED_NOW),
        handoff=HandoffService(store, pause, lambda _t: None, clock=lambda: FIXED_NOW),
        pause_registry=pause,
        conversation_store=conv,
        llm=_FakeUsageLLM(),
        settings=settings,
        usage_tracker=tracker,
        clock=lambda: FIXED_NOW,
    )
    msg = IncomingMessage(
        message_id="m_usage_1",
        tenant_id="vizzu",
        provider=Provider.SIMULATOR,
        session_id="default",
        contact_phone="5591988887777",
        type=MessageType.TEXT,
        text="Oi",
        timestamp=FIXED_NOW,
    )
    res = await runner.handle_batch(
        MessageBatch(
            tenant_id="vizzu",
            contact_phone="5591988887777",
            session_id="default",
            messages=[msg],
            first_received_at=FIXED_NOW,
            flushed_at=FIXED_NOW,
        )
    )
    assert res.token_usage is not None
    assert res.token_usage["input_tokens"] == 4000
    assert res.token_usage["cached_tokens"] == 3000
    assert res.token_usage["output_tokens"] == 200
    assert res.token_usage["reasoning_tokens"] == 40
    assert res.token_usage["estimated_cost_usd"] > 0
    assert res.token_usage["estimated_cost_brl"] > 0

    # 3. Endpoint GET /api/admin/tenants/{tenant_id}/usage
    tenants_tmp = tmp_path / "tenants"
    shutil.copytree(TENANTS_DIR, tenants_tmp, ignore=shutil.ignore_patterns(".prompt_history"))
    app_settings = Settings(
        _env_file=None,
        environment="development",
        redis_backend="fake",
        tenant_data_dir=str(tenants_tmp),
        sandbox_config_path=str(tmp_path / "sandbox.json"),
        usd_to_brl_rate=5.80,
    )
    app = create_app(app_settings, llm=_FakeUsageLLM())
    with TestClient(app) as client:
        pg = client.post(
            "/api/admin/playground/simulate",
            json={
                "tenant_id": "vizzu",
                "engine": "gemini",
                "phone": "5591988889999",
                "messages": ["Olá"],
            },
        )
        assert pg.status_code == 200
        pg_body = pg.json()
        assert pg_body["token_usage"] is not None
        assert pg_body["token_usage"]["input_tokens"] == 4000
        assert pg_body["token_usage"]["cached_tokens"] == 3000

        r_usage = client.get("/api/admin/tenants/vizzu/usage")
        assert r_usage.status_code == 200
        u_data = r_usage.json()
        assert u_data["tenant_id"] == "vizzu"
        assert u_data["usd_to_brl_rate"] == 5.80
        assert u_data["month"]["turns"] >= 1
        assert u_data["month"]["input_tokens"] >= 4000
        assert u_data["month"]["cached_tokens"] >= 3000
        assert u_data["month"]["estimated_cost_usd"] > 0
        assert u_data["month"]["estimated_cost_brl"] > 0
        assert u_data["today"]["turns"] >= 1
        assert len(u_data["month"]["by_model"]) >= 1

    await fake_redis.aclose()
