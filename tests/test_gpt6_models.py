"""Testes da família OpenAI GPT-6 (substituindo modelos GPT-4) no backend e Painel Admin."""

from __future__ import annotations

from pathlib import Path

from src.agent.followup import _extract_llm_text
from src.agent.nodes import (
    DeterministicSalesChatModel,
    _extract_ai_text,
    create_gemini_chat_model,
    create_openai_chat_model,
    is_openai_model,
    openai_supports_custom_temperature,
)
from src.config import Settings
from src.core.schemas import SUPPORTED_LLM_MODELS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GPT6_MODELS = ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna")


def test_gpt6_models_replace_gpt4_in_schema_and_admin_ui() -> None:
    for model in GPT6_MODELS:
        assert model in SUPPORTED_LLM_MODELS
        assert is_openai_model(model) is True
        assert openai_supports_custom_temperature(model) is False

    assert "gpt-4o" not in SUPPORTED_LLM_MODELS
    assert "gpt-4o-mini" not in SUPPORTED_LLM_MODELS

    html = (PROJECT_ROOT / "static" / "admin" / "index.html").read_text(encoding="utf-8")
    js = (PROJECT_ROOT / "static" / "admin" / "app.js").read_text(encoding="utf-8")
    for model in GPT6_MODELS:
        assert f'value="{model}"' in html
        assert f'"{model}"' in js
    assert "gpt-4o" not in html
    assert "gpt-4o" not in js


def test_gpt6_models_instantiate_chat_openai_without_custom_temperature() -> None:
    settings = Settings(
        _env_file=None,
        environment="test",
        redis_backend="fake",
        openai_api_key="sk-test-dummy-key",
        gemini_model="gpt-6.2-sol",
    )

    for model in GPT6_MODELS:
        llm = create_openai_chat_model(settings, model)
        assert getattr(llm, "_llm_type", None) == "openai-chat"
        assert getattr(llm, "model_name", None) == model
        # GPT-6+ rejeita temperature != 1 (HTTP 400); deve permanecer None/padrão da API
        assert getattr(llm, "temperature", None) is None

    # Roteamento automático via create_gemini_chat_model quando o modelo global for GPT-6
    global_llm = create_gemini_chat_model(settings)
    assert getattr(global_llm, "_llm_type", None) == "openai-chat"
    assert getattr(global_llm, "model_name", None) == "gpt-6.2-sol"
    assert getattr(global_llm, "temperature", None) is None

    # Sem OPENAI_API_KEY, cai no DeterministicSalesChatModel sem quebrar
    no_key_settings = Settings(_env_file=None, environment="test", redis_backend="fake", gemini_model="gpt-6-luna")
    fallback_llm = create_gemini_chat_model(no_key_settings)
    assert isinstance(fallback_llm, DeterministicSalesChatModel)
    assert fallback_llm.model_name == "gpt-6-luna"


def test_extract_text_ignores_openai_reasoning_blocks() -> None:
    blocks = [
        {"type": "reasoning", "text": "pensamento interno que nunca deve ir para o cliente"},
        {"type": "text", "text": "Oi! Tudo bem? Como posso te chamar?", "phase": "final_answer"},
    ]
    assert _extract_ai_text(blocks) == "Oi! Tudo bem? Como posso te chamar?"
    assert _extract_llm_text(blocks) == "Oi! Tudo bem? Como posso te chamar?"
