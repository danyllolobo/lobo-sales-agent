"""Testes da Onda 2 (Revisada):

1. Apresentação obrigatória no Turno 1 em 2 balões (multi-nicho) + `agent_greeting_role`
   + tolerância a erros de digitação comuns no WhatsApp.
2. Follow-up Cirúrgico Contextual gerado por IA (histórico real, guardrail anti-alucinação
   de preços, prioridade `custom_message`, fallback determinístico em timeout/erro).
3. Fase 2 Multi-Nicho: cards visuais (`retail_showcase`, `service_clean`, `conversational`),
   verdade estrita de juros, `split_human_chunks` indivisível, plano de mídia em ordem
   (Imagens -> Vídeos -> Pausa -> Texto), deduplicação e resiliência, upload e URLs seguras.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import fakeredis
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from main import create_app
from src.agent.followup import FollowUpService
from src.agent.graph import LeadConversationStore, SalesAgentRunner
from src.agent.jev_guard import extract_lead_attributes, load_session_authorized_prices
from src.agent.nodes import DeterministicSalesChatModel
from src.agent.prompts import HUMAN_PERSONA_RULES
from src.config import PROJECT_ROOT, Settings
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
    split_human_chunks,
)
from src.gateways.base import SendResult, WhatsAppGateway
from src.tools.calendar import CalendarService, InMemoryBookingRepository
from src.tools.catalog import CatalogService, format_product_card, tokenize
from src.tools.handoff import AIPauseRegistry, HandoffService
from src.tools.tenant_data import (
    CatalogConfig,
    CatalogItem,
    JsonTenantDataStore,
    PriceInfo,
    effective_card_style,
    validate_catalog_media_url,
)

TENANTS_DIR = PROJECT_ROOT / "data" / "tenants"
NOW = datetime(2026, 11, 26, 14, 0, tzinfo=UTC)


class _RecordingGateway(WhatsAppGateway):
    provider = Provider.WAHA

    def __init__(self, *, fail_image_once: bool = False) -> None:
        super().__init__("https://waha.example.com", "k", default_session="LoboAds")
        self.sent: list[OutgoingMessage] = []
        self.events: list[str] = []
        self._fail_image_once = fail_image_once
        self._failed_once = False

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

    async def send_message(self, message: OutgoingMessage) -> SendResult:
        if self._fail_image_once and message.type is MessageType.IMAGE and not self._failed_once:
            self._failed_once = True
            raise RuntimeError("Simulated CDN glitch")
        self.sent.append(message)
        self.events.append(message.type.value)
        return SendResult(provider=self.provider, message_id=f"OUT_{len(self.sent)}")

    async def download_media(self, message: IncomingMessage) -> bytes:  # pragma: no cover
        return b""


class _FakeFollowUpLLM(BaseChatModel):
    replies: list[str]
    prompts_seen: list[str] = []
    raise_exc: Exception | None = None

    @property
    def _llm_type(self) -> str:
        return "fake-followup-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        joined = "\n".join(str(m.content) for m in messages)
        self.prompts_seen.append(joined)
        if self.raise_exc is not None:
            raise self.raise_exc
        reply = self.replies.pop(0) if self.replies else "Oi! Conseguimos continuar de onde paramos?"
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def _batch(
    tenant_id: str,
    text: str,
    *,
    phone: str = "5591988887701",
    name: str | None = None,
    msg_id: str = "m1",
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
                timestamp=NOW,
            )
        ],
        first_received_at=NOW,
        flushed_at=NOW,
    )


def _runner(
    store: JsonTenantDataStore,
    redis,
    *,
    gateway: WhatsAppGateway | None = None,
    clock=lambda: NOW,
) -> tuple[SalesAgentRunner, LeadConversationStore, AIPauseRegistry]:
    pause = AIPauseRegistry(redis)
    conv = LeadConversationStore(redis)
    gw_resolver = (lambda _p: gateway) if gateway is not None else None
    runner = SalesAgentRunner(
        store=store,
        catalog=CatalogService(store, clock=clock),
        calendar=CalendarService(store, InMemoryBookingRepository(), clock=clock),
        handoff=HandoffService(store, pause, lambda _t: None, clock=clock),
        pause_registry=pause,
        conversation_store=conv,
        gateway_resolver=gw_resolver,
        llm=DeterministicSalesChatModel(),
        settings=Settings(_env_file=None, redis_backend="fake", allow_demo_data=True),
        clock=clock,
    )
    return runner, conv, pause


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


# =========================================================================== #
# Parte A — Turno 1 em 2 Balões (Multi-Nicho) & Erros de Digitação
# =========================================================================== #
async def test_turn1_greeting_two_bubbles_multi_niche_and_name_only(store: JsonTenantDataStore, fake_redis):
    assert "Sou o consultor aqui da loja" not in HUMAN_PERSONA_RULES
    runner, _conv, _pause = _runner(store, fake_redis)

    # Varejo (Companhia dos Sonhos)
    t_retail = await runner.handle_batch(_batch("companhia-dos-sonhos", "Olá!", phone="5591988887701", msg_id="r1"))
    assert t_retail.reply_text is not None
    chunks_retail = split_human_chunks(t_retail.reply_text)
    assert len(chunks_retail) == 2
    assert "companhia dos sonhos" in chunks_retail[0].lower()
    assert "consultor de atendimento aqui da loja" in chunks_retail[0].lower()
    assert "como posso te chamar?" in chunks_retail[1].lower()
    assert t_retail.reply_text.count("?") == 1

    # Clínica (Vizzu Psicologia)
    t_clinic = await runner.handle_batch(_batch("vizzu", "Oi, boa tarde", phone="5591988887702", msg_id="c1"))
    assert t_clinic.reply_text is not None
    chunks_clinic = split_human_chunks(t_clinic.reply_text)
    assert len(chunks_clinic) == 2
    assert "vizzu" in chunks_clinic[0].lower()
    assert "equipe de acolhimento da clínica" in chunks_clinic[0].lower()
    assert "como posso te chamar?" in chunks_clinic[1].lower()
    assert t_clinic.reply_text.count("?") == 1


async def test_whatsapp_common_typos_normalized_in_search_and_extraction(store: JsonTenantDataStore, fake_redis):
    assert "queen" in tokenize("colxão quen")
    assert "solteiro" in tokenize("medida soltero")
    assert "ortopedico" in tokenize("modelo ortopedco")

    attrs = extract_lead_attributes("quero um colchão quen de molas ensacda", Segment.MATTRESS)
    assert attrs["tamanho"] == "queen"
    assert attrs["tecnologia"] == "molas ensacadas"

    runner, _conv, _pause = _runner(store, fake_redis)
    await runner.handle_batch(_batch("companhia-dos-sonhos", "Oi", phone="5591988887703", msg_id="t1"))
    await runner.handle_batch(_batch("companhia-dos-sonhos", "Marcos", phone="5591988887703", msg_id="t2"))
    t3 = await runner.handle_batch(
        _batch("companhia-dos-sonhos", "Qual o valor do quen mais firme?", phone="5591988887703", msg_id="t3")
    )
    assert t3.human_handoff_requested is False
    assert t3.reply_text is not None
    assert "queen" in t3.reply_text.lower()


# =========================================================================== #
# Parte B — Follow-up Cirúrgico Contextual com IA & Guardrails
# =========================================================================== #
async def test_followup_contextual_llm_guardrails_priority_and_timeout_fallback(
    store: JsonTenantDataStore,
    fake_redis,
):
    pause = AIPauseRegistry(fake_redis)
    conv = LeadConversationStore(fake_redis)
    gw = _RecordingGateway()

    old_ts = NOW - timedelta(hours=4)
    lead = LeadProfile(
        tenant_id="companhia-dos-sonhos",
        phone="5591988887710",
        name="Carlos",
        status=LeadStatus.QUALIFIED,
        attributes={
            "tamanho": "king",
            "firmeza": "firme",
            "_authorized_prices_session": "3.699,00|3.514,05|369,90",
        },
        last_interaction_at=old_ts,
    )
    history = [
        HumanMessage(content="Oi, procuro colchão king mais firme"),
        AIMessage(content="O *Colchão Ortopédico D45 Premium King* sai por R$ 3.699,00 ou R$ 3.514,05 à vista! Em qual bairro você mora?"),
    ]
    await conv.save(lead, history)

    # 1) LLM tenta alucinar R$ 1.500,00 -> guardrail pede correção e aceita resposta válida com R$ 3.514,05 autorizado
    fake_llm = _FakeFollowUpLLM(
        replies=[
            "Oi, Carlos! Consigo fazer por R$ 1.500,00 hoje!",
            "Oi, Carlos! Ainda tenho o D45 King firme com valor de R$ 3.514,05 no Pix. Qual bairro seria a entrega?",
        ]
    )
    fu = FollowUpService(
        store=store,
        conversation_store=conv,
        pause_registry=pause,
        gateway_resolver=lambda _p: gw,
        llm=fake_llm,
        clock=lambda: NOW,
    )
    res = await fu.run_sweep(tenant_id="companhia-dos-sonhos", force=True)
    assert res["sent_count"] == 1
    assert res["sent"][0]["generation_mode"] == "llm_contextual"
    assert "3.514,05" in gw.sent[0].text
    assert "1.500,00" not in gw.sent[0].text
    assert len(fake_llm.prompts_seen) == 2

    # 2) LLM falha com erro -> cai no fallback determinístico sem perder o envio
    lead2 = LeadProfile(
        tenant_id="vizzu",
        phone="5591988887711",
        name="Ana",
        status=LeadStatus.IN_PROGRESS,
        last_interaction_at=old_ts,
    )
    await conv.save(lead2, [HumanMessage(content="Quero terapia"), AIMessage(content="Para adulto ou criança?")])
    err_llm = _FakeFollowUpLLM(replies=[], raise_exc=TimeoutError("LLM timeout"))
    fu_err = FollowUpService(
        store=store,
        conversation_store=conv,
        pause_registry=pause,
        gateway_resolver=lambda _p: gw,
        llm=err_llm,
        clock=lambda: NOW,
    )
    res_err = await fu_err.run_sweep(tenant_id="vizzu", force=True)
    assert res_err["sent_count"] == 1
    assert res_err["sent"][0]["generation_mode"] == "deterministic_fallback"

    # 3) Step com custom_message configurado no painel tem prioridade literal ("custom_template")
    custom_step = FollowUpStep(
        step=1,
        delay_minutes=30,
        label="Personalizado",
        strategy="warm_check",
        custom_message="Oi {nome}! Mensagem fixa da {empresa}.",
    )
    t_data = store.get("vizzu")
    msg, mode = await fu.generate_contextual_followup_message(lead2, t_data, [], step=custom_step)
    assert mode == "custom_template"
    assert msg == "Oi Ana! Mensagem fixa da Vizzu Psicologia."
    assert load_session_authorized_prices(lead)  # confirma sessão de preços legível


# =========================================================================== #
# Parte C — Cards Visuais Multi-Nicho, Split Atômico & Envio Ordenado de Mídia
# =========================================================================== #
def test_cards_multi_niche_and_interest_truth():
    retail_item = CatalogItem(
        item_id="airtech-casal",
        name="Airtech Springpocket",
        category="colchao",
        brand="Ortobom",
        subtitle="CASAL | ORTOBOM",
        specs=["Molas ensacadas", "Suporte 130Kg", "Tecido Malha fria"],
        combo_label="BASE + COLCHÃO",
        price=PriceInfo(amount=Decimal("1300.00"), cash_amount=Decimal("1200.00"), max_installments=10, interest_free=True),
    )
    card_r = format_product_card(retail_item, style="retail_showcase")
    assert card_r is not None
    assert "*Airtech Springpocket*" in card_r
    assert "CASAL | ORTOBOM" in card_r
    assert "❄️ Tecido Malha fria" in card_r
    assert "👉 *BASE + COLCHÃO*" in card_r
    assert "💵 *À vista:* R$ 1.200,00" in card_r
    assert "💳 *No cartão:* R$ 1.300,00" in card_r
    assert "👉 *Até 10x de R$ 130,00 no cartão de crédito sem juros*" in card_r

    # Juros pagos pelo cliente (interest_free=False) -> JAMAIS escreve "sem juros"!
    clinic_item = CatalogItem(
        item_id="neuro-infantil",
        name="Avaliação Neuropsicológica Infantil",
        category="avaliacao",
        subtitle="6 a 12 anos | Presencial",
        specs=["6 sessões presenciais", "Inclui devolutiva e laudo completo"],
        price=PriceInfo(amount=Decimal("1998.00"), max_installments=10, interest_free=False),
    )
    card_c = format_product_card(clinic_item, style="service_clean")
    assert card_c is not None
    assert "*Avaliação Neuropsicológica Infantil*\n6 a 12 anos | Presencial" in card_c
    assert "• 6 sessões presenciais" in card_c
    assert "Investimento: R$ 1.998,00" in card_c
    assert "Parcelamento: em até 10x no cartão com juros da operadora" in card_c
    assert "sem juros" not in card_c.lower()

    assert format_product_card(retail_item, style="conversational") is None
    assert effective_card_style(CatalogConfig(), Segment.MATTRESS) == "retail_showcase"
    assert effective_card_style(CatalogConfig(), Segment.PSYCHOLOGY) == "service_clean"
    assert effective_card_style(CatalogConfig(card_style="conversational"), Segment.MATTRESS) == "conversational"

    # split_human_chunks nunca quebra o card no meio e separa intro / card / fechamento
    full_reply = f"Olá, Joyce!\n\n{card_r}\n\nEm qual bairro seria a entrega?"
    chunks = split_human_chunks(full_reply, max_chars=400, max_chunks=4)
    assert len(chunks) == 3
    assert chunks[0] == "Olá, Joyce!"
    assert chunks[1] == card_r
    assert chunks[2] == "Em qual bairro seria a entrega?"


async def test_ordered_media_dispatch_dedup_and_error_resilience(tmp_path: Path, fake_redis, monkeypatch):
    # Prepara tenant temporário com item com 2 imagens + 1 vídeo
    tenants_tmp = tmp_path / "tenants"
    tenants_tmp.mkdir()
    base_data = json.loads((TENANTS_DIR / "companhia-dos-sonhos.json").read_text(encoding="utf-8"))
    for it in base_data["catalog"]["items"]:
        if it["item_id"] == "CS-ORT-KING":
            it["images"] = [
                "/media/catalog/companhia-dos-sonhos/img1.jpg",
                "/media/catalog/companhia-dos-sonhos/img2.png",
            ]
            it["videos"] = ["/media/catalog/companhia-dos-sonhos/demo.mp4"]
            it["video_wait_seconds"] = 4.0
    (tenants_tmp / "companhia-dos-sonhos.json").write_text(json.dumps(base_data), encoding="utf-8")

    sleep_calls: list[float] = []

    async def fake_sleep(secs: float) -> None:
        sleep_calls.append(secs)

    monkeypatch.setattr("src.agent.graph.asyncio.sleep", fake_sleep)

    tmp_store = JsonTenantDataStore(tenants_tmp, allow_demo=True)
    gw = _RecordingGateway(fail_image_once=True)
    runner, _conv, pause = _runner(tmp_store, fake_redis, gateway=gw)

    await runner.handle_batch(_batch("companhia-dos-sonhos", "Oi", phone="5591988887799", name="Joyce", msg_id="m1"))
    gw.events.clear()
    gw.sent.clear()
    sleep_calls.clear()

    # Pergunta direta sobre o D45 King com preço -> dispara: imagem2 (imagem1 falhou sem quebrar) -> video -> sleep(4s) -> texto
    t2 = await runner.handle_batch(
        _batch("companhia-dos-sonhos", "Quanto está o colchão ortopédico D45 king?", phone="5591988887799", name="Joyce", msg_id="m2")
    )
    assert t2.outgoing_media_plan is not None
    assert gw.events[:2] == ["image", "video"]
    assert all(ev == "text" for ev in gw.events[2:])
    assert 0.6 in sleep_calls
    assert 4.0 in sleep_calls
    # Todos os message_id enviados foram registrados como outbound do bot no AIPauseRegistry
    assert await pause.is_bot_outbound("companhia-dos-sonhos", "5591988887799", message_id="OUT_1") is True

    # Repetição na mesma conversa -> deduplica pelo `_sent_media_item_ids`, NÃO reenvia imagens/vídeo
    gw.events.clear()
    t3 = await runner.handle_batch(
        _batch("companhia-dos-sonhos", "Me confirma o valor do D45 king?", phone="5591988887799", name="Joyce", msg_id="m3")
    )
    assert t3.outgoing_media_plan is None
    assert "image" not in gw.events
    assert "video" not in gw.events
    assert "text" in gw.events


def test_media_upload_serving_and_security(tmp_path: Path):
    # Validações de URL de mídia bloqueiam XSS/SSRF/Path Traversal
    for bad in (
        "javascript:alert(1)",
        "data:image/png;base64,AAA",
        "http://127.0.0.1/img.png",
        "http://169.254.169.254/latest/meta-data",
        "/media/catalog/vizzu/../secret.png",
        "/media/catalog/vizzu/file.exe",
    ):
        with pytest.raises(ValueError):
            validate_catalog_media_url(bad, media_kind="image")

    tenants_copy = tmp_path / "tenants"
    tenants_copy.mkdir()
    for p in TENANTS_DIR.glob("*.json"):
        (tenants_copy / p.name).write_bytes(p.read_bytes())

    settings = Settings(
        _env_file=None,
        environment="test",
        redis_backend="fake",
        tenant_data_dir=tenants_copy,
        media_dir=tmp_path / "media",
        allow_demo_data=True,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        up = client.post(
            "/api/admin/tenants/companhia-dos-sonhos/catalog/colchao-ortopedico-d45-king/media",
            files={"file": ("foto.png", png_bytes, "image/png")},
        )
        assert up.status_code == 200, up.text
        body = up.json()
        assert body["kind"] == "image"
        assert body["url"].startswith("/media/catalog/companhia-dos-sonhos/")

        # Rejeita extensão inválida / assinatura falsa (.exe disfarçado de .png)
        bad_up = client.post(
            "/api/admin/tenants/companhia-dos-sonhos/catalog/colchao-ortopedico-d45-king/media",
            files={"file": ("evil.png", b"MZ\x90\x00notapng", "image/png")},
        )
        assert bad_up.status_code == 422

        # Serving público funciona com X-Content-Type-Options: nosniff
        got = client.get(body["url"])
        assert got.status_code == 200
        assert got.content == png_bytes
        assert got.headers.get("x-content-type-options") == "nosniff"

        # Path traversal retorna 404
        assert client.get("/media/catalog/companhia-dos-sonhos/..%2F..%2Fsecret.png").status_code in (400, 404)

        # Summary do Admin expõe os novos campos da Onda 2
        tenants_list = client.get("/api/admin/tenants").json()
        by_id = {x["tenant_id"]: x for x in tenants_list}
        assert by_id["companhia-dos-sonhos"]["effective_card_style"] == "retail_showcase"
        assert by_id["vizzu"]["effective_card_style"] == "service_clean"
        assert "effective_greeting_role" in by_id["vizzu"]

        # Delete remove o arquivo do disco
        dl = client.delete(
            "/api/admin/tenants/companhia-dos-sonhos/catalog/colchao-ortopedico-d45-king/media",
            params={"url": body["url"]},
        )
        assert dl.status_code == 200
        assert dl.json()["file_removed"] is True
        assert client.get(body["url"]).status_code == 404


def test_admin_token_media_upload_and_followup_board_scheduler(tmp_path: Path):
    tenants_copy = tmp_path / "tenants"
    tenants_copy.mkdir()
    for p in TENANTS_DIR.glob("*.json"):
        (tenants_copy / p.name).write_bytes(p.read_bytes())

    settings = Settings(
        _env_file=None,
        environment="development",
        redis_backend="fake",
        tenant_data_dir=tenants_copy,
        media_dir=tmp_path / "media",
        admin_token="segredo-qa-123",
        followup_scheduler_enabled=False,
        allow_demo_data=True,
    )
    assert settings.is_test is False
    app = create_app(settings)
    with TestClient(app) as client:
        png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
        unauth = client.post(
            "/api/admin/tenants/companhia-dos-sonhos/catalog/CS-ORT-KING/media",
            files={"file": ("foto.png", png_bytes, "image/png")},
        )
        assert unauth.status_code == 401

        auth = client.post(
            "/api/admin/tenants/companhia-dos-sonhos/catalog/CS-ORT-KING/media",
            headers={"X-Admin-Token": "segredo-qa-123"},
            files={"file": ("foto.png", png_bytes, "image/png")},
        )
        assert auth.status_code == 200, auth.text

        board = client.get(
            "/api/admin/tenants/companhia-dos-sonhos/followup/board",
            headers={"X-Admin-Token": "segredo-qa-123"},
        )
        assert board.status_code == 200
        assert "scheduler" in board.json()


async def test_followup_scheduler_and_local_media_base64_dispatch(tmp_path: Path, fake_redis):
    from src.agent.followup import FollowUpScheduler

    tenants_dir = tmp_path / "tenants"
    tenants_dir.mkdir()
    media_dir = tmp_path / "media"
    local_dir = media_dir / "catalog" / "companhia-dos-sonhos"
    local_dir.mkdir(parents=True)
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x01\x02\x03" * 8
    (local_dir / "king.png").write_bytes(png_bytes)

    base_data = json.loads((TENANTS_DIR / "companhia-dos-sonhos.json").read_text(encoding="utf-8"))
    base_data["tenant"]["followup_enabled"] = True
    for it in base_data["catalog"]["items"]:
        if it["item_id"] == "CS-ORT-KING":
            it["images"] = ["/media/catalog/companhia-dos-sonhos/king.png"]
    (tenants_dir / "companhia-dos-sonhos.json").write_text(json.dumps(base_data), encoding="utf-8")

    settings = Settings(
        _env_file=None,
        environment="development",
        redis_backend="fake",
        tenant_data_dir=tenants_dir,
        media_dir=media_dir,
        allow_demo_data=True,
    )
    store = JsonTenantDataStore(tenants_dir, allow_demo=True)
    pause = AIPauseRegistry(fake_redis)
    conv = LeadConversationStore(fake_redis)
    gw = _RecordingGateway()

    runner = SalesAgentRunner(
        store=store,
        catalog=CatalogService(store, clock=lambda: NOW),
        calendar=CalendarService(store, InMemoryBookingRepository(), clock=lambda: NOW),
        handoff=HandoffService(store, pause, lambda _t: None, clock=lambda: NOW),
        pause_registry=pause,
        conversation_store=conv,
        gateway_resolver=lambda _p: gw,
        llm=DeterministicSalesChatModel(),
        settings=settings,
        clock=lambda: NOW,
    )

    # 1) Turno com mídia local envia data_base64 + mimetype quando public_base_url não está configurada
    await conv.mark_inbound_received("companhia-dos-sonhos", "5591982054450", NOW - timedelta(minutes=10))
    await runner.handle_batch(_batch("companhia-dos-sonhos", "Oi", phone="5591982054450", name="Danyllo", msg_id="d1"))
    gw.sent.clear()
    await runner.handle_batch(
        _batch("companhia-dos-sonhos", "Quanto está o colchão ortopédico D45 king?", phone="5591982054450", name="Danyllo", msg_id="d2")
    )
    img_msgs = [m for m in gw.sent if m.type is MessageType.IMAGE]
    assert len(img_msgs) == 1
    assert img_msgs[0].media is not None
    assert img_msgs[0].media.data_base64 is not None
    assert img_msgs[0].media.mimetype == "image/png"

    # 2) list_conversations ignora chaves `inbound_at:*`
    convs = await conv.list_conversations(tenant_id="companhia-dos-sonhos")
    assert len(convs) == 1
    assert convs[0]["lead"].phone == "5591982054450"

    # 3) FollowUpScheduler.run_once com environment="development" e settings passado nunca levanta erro `is_test`
    later = convs[0]["lead"].last_interaction_at + timedelta(minutes=5)
    fu = FollowUpService(
        store=store,
        conversation_store=conv,
        pause_registry=pause,
        gateway_resolver=lambda _p: gw,
        llm=DeterministicSalesChatModel(),
        settings=settings,
        clock=lambda: later,
    )
    scheduler = FollowUpScheduler(fu, redis=fake_redis, interval_seconds=60.0, clock=lambda: later)
    gw.sent.clear()
    sched_res = await scheduler.run_once()
    assert sched_res is not None
    assert scheduler.last_error is None
    assert sched_res["sent_count"] == 1
    assert any("danyllo" in (m.text or "").lower() or "entrega" in (m.text or "").lower() for m in gw.sent)


def test_split_human_chunks_keeps_single_card_bubble_without_brand() -> None:
    from src.core.schemas import split_human_chunks

    reply = (
        "Tem sim! Ele tá disponível a pronta-entrega e tem 3 anos de garantia de fábrica. "
        "Como as molas são ensacadas individualmente, não balança quando a outra pessoa se mexe e ainda vem com tecido em malha fria.\n\n"
        "*Colchão Molas Ensacadas Prime Casal*\n\n"
        "CASAL\n\n"
        "✅ Molas ensacadas\n"
        "✅ Suporte 150Kg por lado\n"
        "☑️ Conforto Intermediário\n"
        "✅ Colchão 30 cm\n"
        "✅ Europillow\n"
        "✅ Sem EPS\n\n"
        "💵 *À vista:* R$ 2.754,05\n"
        "💳 *No cartão:* R$ 2.899,00\n\n"
        "👉 *Até 10x de R$ 289,90 no cartão de crédito sem juros*\n\n"
        "Qual é o seu bairro pra eu confirmar o prazo de entrega pra você?"
    )
    chunks = split_human_chunks(reply, max_chars=400, max_chunks=4)
    assert len(chunks) == 3
    assert chunks[0].startswith("Tem sim!")
    assert "*Colchão Molas Ensacadas Prime Casal*" in chunks[1]
    assert "CASAL" in chunks[1]
    assert "✅ Sem EPS" in chunks[1]
    assert "💵 *À vista:* R$ 2.754,05" in chunks[1]
    assert "👉 *Até 10x de R$ 289,90" in chunks[1]
    assert chunks[2] == "Qual é o seu bairro pra eu confirmar o prazo de entrega pra você?"

    single_nl_reply = (
        "Tem sim!\n"
        "*Colchão Molas Ensacadas Prime Casal*\n"
        "CASAL\n"
        "✅ Molas ensacadas\n"
        "💵 *À vista:* R$ 2.754,05\n"
        "Qual é o seu bairro?"
    )
    chunks_single = split_human_chunks(single_nl_reply, max_chars=400, max_chunks=4)
    assert len(chunks_single) == 3
    assert chunks_single[0] == "Tem sim!"
    assert "*Colchão Molas Ensacadas Prime Casal*" in chunks_single[1]
    assert "💵 *À vista:* R$ 2.754,05" in chunks_single[1]
    assert chunks_single[2] == "Qual é o seu bairro?"


@pytest.mark.asyncio
async def test_followup_timeout_secondary_model_and_history_aware_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import fakeredis.aioredis

    from src.agent.followup import FollowUpService, build_followup_message
    from src.agent.graph import AIPauseRegistry, LeadConversationStore
    from src.config import Settings
    from src.core.schemas import FollowUpStep, LeadProfile, LeadStatus, Segment
    from src.tools.tenant_data import JsonTenantDataStore

    fake_redis = fakeredis.aioredis.FakeRedis()
    tenants_dir = tmp_path / "tenants"
    tenants_dir.mkdir(parents=True, exist_ok=True)
    base_data = json.loads((TENANTS_DIR / "companhia-dos-sonhos.json").read_text(encoding="utf-8"))
    base_data["tenant"]["llm_model"] = "gemini-4-hydrogen"
    (tenants_dir / "companhia-dos-sonhos.json").write_text(json.dumps(base_data), encoding="utf-8")

    store = JsonTenantDataStore(tenants_dir, allow_demo=True)
    tenant = store.get("companhia-dos-sonhos")
    settings = Settings(
        _env_file=None,
        environment="development",
        gemini_api_key="test-key",
        gemini_model="gemini-3.8-flash",
        redis_backend="fake",
        tenant_data_dir=tenants_dir,
        allow_demo_data=True,
    )

    class _SlowPrimaryModel:
        async def ainvoke(self, messages: Any, **_kwargs: Any) -> AIMessage:
            raise TimeoutError("primary timed out")

    captured_prompts: list[str] = []

    class _FastSecondaryModel:
        async def ainvoke(self, messages: Any, **_kwargs: Any) -> AIMessage:
            captured_prompts.append("\n".join(str(getattr(m, "content", "")) for m in messages))
            return AIMessage(
                content=(
                    "Danyllo, o Colchão Molas Ensacadas Prime Casal tá disponível a pronta-entrega com garantia de fábrica! "
                    "Qual é o seu bairro pra eu confirmar o prazo da entrega grátis pra você?"
                )
            )

    def _fake_factory(_settings: Any, *, model_name: str | None = None) -> Any:
        if model_name == "gemini-4-hydrogen":
            return _SlowPrimaryModel()
        return _FastSecondaryModel()

    monkeypatch.setattr("src.agent.nodes.create_gemini_chat_model", _fake_factory)

    fu = FollowUpService(
        store=store,
        conversation_store=LeadConversationStore(fake_redis),
        pause_registry=AIPauseRegistry(fake_redis),
        gateway_resolver=lambda _p: _RecordingGateway(),
        settings=settings,
        clock=lambda: NOW,
    )
    assert fu._llm_timeout_seconds >= 20.0

    lead = LeadProfile(
        tenant_id="companhia-dos-sonhos",
        phone="5591982054450",
        name="Danyllo",
        status=LeadStatus.IN_PROGRESS,
        attributes={
            "tamanho": "casal",
            "_authorized_prices_session": "2.754,05|2.899,00|289,90",
        },
    )
    history = [
        HumanMessage(content="Tem de casal de molas ensacadas?"),
        AIMessage(
            content=(
                "Tem sim!\n\n"
                "*Colchão Molas Ensacadas Prime Casal*\n\nCASAL\n\n✅ Molas ensacadas\n\n"
                "💵 *À vista:* R$ 2.754,05\n💳 *No cartão:* R$ 2.899,00\n\n"
                "Qual é o seu bairro pra eu confirmar o prazo de entrega pra você?"
            )
        ),
    ]
    step = FollowUpStep(delay_minutes=2, label="1º Toque", strategy="warm_check")
    msg, mode = await fu.generate_contextual_followup_message(lead, tenant, history, step=step)
    assert mode == "llm_contextual"
    assert "Colchão Molas Ensacadas Prime Casal" in msg
    assert captured_prompts and "garantia" in captured_prompts[0].lower()

    # Fallback determinístico com histórico não repete pergunta de "mais firme ou mais macio"
    fb_msg = build_followup_message(lead, "Companhia dos Sonhos", Segment.MATTRESS, step=step, history=history)
    assert "Colchão Molas Ensacadas Prime Casal" in fb_msg
    assert "mais firme" not in fb_msg.lower()


def test_enforce_formatted_cards_upgrades_prose_and_keeps_each_card_atomic() -> None:
    from src.agent.nodes import _enforce_formatted_cards
    from src.core.schemas import split_human_chunks
    from src.tools.catalog import format_product_card
    from src.tools.results import ToolResult
    from src.tools.tenant_data import JsonTenantDataStore, effective_card_style

    store = JsonTenantDataStore(TENANTS_DIR, allow_demo=True)
    tenant = store.get("companhia-dos-sonhos")
    style = effective_card_style(tenant.catalog, tenant.tenant.segment)
    prime = next(it for it in tenant.catalog.items if it.item_id == "CS-ENS-CASAL")
    espuma = next(it for it in tenant.catalog.items if it.item_id == "CS-ESP-CASAL")

    prime_card = format_product_card(prime, style=style)
    espuma_card = format_product_card(espuma, style=style)
    assert prime_card is not None and espuma_card is not None
    # Todos os 7 specs do CS-ENS-CASAL (inclusive Tecido Malha Fria) devem aparecer no card
    assert "❄️ Tecido Malha Fria" in prime_card

    tool_res = ToolResult.success(
        "search_catalog",
        "companhia-dos-sonhos",
        {
            "results": [
                {
                    "item_id": prime.item_id,
                    "name": prime.name,
                    "in_stock": True,
                    "price_available": True,
                    "price_formatted": "R$ 2.899,00",
                    "cash_price_formatted": "R$ 2.754,05",
                    "card_style": style,
                    "formatted_card": prime_card,
                },
                {
                    "item_id": espuma.item_id,
                    "name": espuma.name,
                    "in_stock": True,
                    "price_available": True,
                    "price_formatted": "R$ 1.299,00",
                    "card_style": style,
                    "formatted_card": espuma_card,
                },
            ],
            "total": 2,
            "has_in_stock": True,
        },
    )

    degraded_prose = (
        "Aqui na loja temos duas opções de colchão de casal à pronta-entrega:\n\n"
        "*Colchão Molas Ensacadas Prime Casal*\n"
        "Molas ensacadas com pillow top, conforto intermediário e suporte de 150 kg por lado (138x188x30 cm).\n"
        "R$ 2.899,00 em até 10x de R$ 289,90 sem juros no cartão, ou R$ 2.754,05 à vista.\n\n"
        "*Colchão Espuma D33 Casal*\n"
        "Espuma firme, opção mais enxuta no valor (138x188x20 cm).\n"
        "R$ 1.299,00 em até 6x de R$ 216,50 sem juros no cartão.\n\n"
        "Qual desses modelos faz mais sentido pro que você está buscando?"
    )

    upgraded = _enforce_formatted_cards(degraded_prose, [tool_res])
    assert upgraded is not None
    chunks = split_human_chunks(upgraded, max_chars=400, max_chunks=4)
    assert len(chunks) == 4
    assert chunks[0] == "Aqui na loja temos duas opções de colchão de casal à pronta-entrega:"
    assert "*Colchão Molas Ensacadas Prime Casal*" in chunks[1]
    assert "✅ Molas ensacadas" in chunks[1]
    assert "❄️ Tecido Malha Fria" in chunks[1]
    assert "💵 *À vista:* R$ 2.754,05" in chunks[1]
    assert "👉 *Até 10x de R$ 289,90 no cartão de crédito sem juros*" in chunks[1]
    assert "*Colchão Espuma D33 Casal*" in chunks[2]
    assert "💵 *Valor:* R$ 1.299,00" in chunks[2]
    assert "👉 *Até 6x de R$ 216,50 no cartão de crédito sem juros*" in chunks[2]
    assert chunks[3] == "Qual desses modelos faz mais sentido pro que você está buscando?"

    # Também testa card com subtítulo completo de 3 partes + combo (ex.: print Fit Spring Pocket Premium)
    combo_card_reply = (
        "*Fit Spring Pocket Premium*\n\n"
        "CASAL | LINHA PREMIUM | ORTOBOM\n\n"
        "✅ Molas ensacadas\n"
        "✅ Suporte 150Kg por lado\n"
        "☑️ Conforto Intermediário\n"
        "✅ Colchão 30 cm\n"
        "☑️ Europillow\n"
        "✅ Sem EPS\n\n"
        "👉 *BASE + COLCHÃO*\n\n"
        "💵 *À vista:* R$ 1.700,00\n"
        "💳 *No cartão:* R$ 1.800,00\n\n"
        "👉 *Até 10x de R$ 180,00 no cartão de crédito sem juros*\n\n"
        "Qual é o seu bairro pra eu conferir a entrega, ou prefere passar aqui na loja pra testar ele pessoalmente?"
    )
    combo_chunks = split_human_chunks(combo_card_reply, max_chars=400, max_chunks=4)
    assert len(combo_chunks) == 2
    assert "*Fit Spring Pocket Premium*" in combo_chunks[0]
    assert "CASAL | LINHA PREMIUM | ORTOBOM" in combo_chunks[0]
    assert "👉 *BASE + COLCHÃO*" in combo_chunks[0]
    assert "👉 *Até 10x de R$ 180,00 no cartão de crédito sem juros*" in combo_chunks[0]
    assert combo_chunks[1].startswith("Qual é o seu bairro")


