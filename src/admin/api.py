"""API do painel administrativo (`/api/admin/*`).

Todas as rotas passam por `require_admin` (token opcional; obrigatório em produção).
Erros retornam `{"detail": "..."}` com status HTTP adequado — o painel transforma isso
em toast vermelho; sucesso vira toast verde.
"""

from __future__ import annotations

import json
import logging
import os
import re
import uuid
from email.parser import BytesParser
from email.policy import default as email_policy
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError, field_validator

from src.admin.auth import require_admin
from src.admin.diagnostics import INTEGRATIONS, integration_overview, run_all_checks, run_check
from src.admin.playground import PlaygroundUnavailable
from src.agent.prompts import (
    MAX_LAYER_CHARS,
    build_system_prompt,
    default_segment_playbook,
    effective_playbook,
    kernel_prompt,
    sanitize_prompt_layer,
)
from src.agent.state import ConversationStage
from src.core.exceptions import ConfigurationError, CRMError, GatewayError, LoboError, TenantNotFoundError
from src.core.sandbox import SandboxConfig
from src.core.schemas import (
    PLAN_SPECS,
    CRMProvider,
    LeadProfile,
    OutgoingMessage,
    Provider,
    TenantId,
    effective_greeting_role,
    effective_sales_intensity,
    mask_phone,
    normalize_phone,
    utcnow,
)
from src.tools.tenant_data import TenantData, effective_card_style, stamp_missing_price_dates

logger = logging.getLogger("lobo.admin")

router = APIRouter(prefix="/api/admin", tags=["admin"], dependencies=[Depends(require_admin)])


# --------------------------------------------------------------------------- #
# Modelos de entrada
# --------------------------------------------------------------------------- #
def _phone(v: str) -> str:
    try:
        return normalize_phone(v)
    except (ValueError, TypeError) as exc:
        raise ValueError("telefone inválido: use DDI+DDD+número, ex.: 5591988887777") from exc


class PhoneIn(BaseModel):
    phone: str

    @field_validator("phone")
    @classmethod
    def _check_phone(cls, v: str) -> str:
        return _phone(v)


class SandboxUpdate(BaseModel):
    enabled: bool | None = None
    allowed_phones: list[str] | None = None
    trigger_keywords: list[str] | None = None
    stop_keywords: list[str] | None = None
    session_ttl_minutes: int | None = None
    debounce_silence_seconds: float | None = None
    debounce_max_window_seconds: float | None = None
    split_messages: bool | None = None
    llm_model: str | None = None


class SimulateIn(BaseModel):
    tenant_id: TenantId
    engine: Literal["deterministic", "gemini"] = "deterministic"
    phone: str = "5591900000001"
    name: str | None = Field(default="Lead Playground", max_length=80)
    messages: list[str] = Field(min_length=1, max_length=20)

    @field_validator("phone")
    @classmethod
    def _check_phone(cls, v: str) -> str:
        return _phone(v)

    @field_validator("messages")
    @classmethod
    def _messages(cls, v: list[str]) -> list[str]:
        cleaned = [m.strip()[:2000] for m in v if m and m.strip()]
        if not cleaned:
            raise ValueError("envie ao menos uma mensagem com texto")
        return cleaned


class PauseIn(BaseModel):
    hours: float | None = Field(default=None, gt=0, le=24 * 30)


class SendTestIn(BaseModel):
    tenant_id: TenantId
    provider: Literal["waha", "astracalls"]
    phone: str
    text: str = Field(min_length=1, max_length=1000)
    session_id: str | None = Field(default=None, max_length=120)

    @field_validator("phone")
    @classmethod
    def _check_phone(cls, v: str) -> str:
        return _phone(v)


class WebhookConfigUpdate(BaseModel):
    whatsapp_provider: Literal["waha", "astracalls"] | None = None
    whatsapp_session_id: str | None = Field(default=None, max_length=120)
    webhook_secret: str | None = Field(default=None, max_length=256)


class FollowUpRunIn(BaseModel):
    tenant_id: str | None = None
    dry_run: bool = False
    force: bool = False


class FollowUpPauseIn(BaseModel):
    reason: str | None = Field(default=None, max_length=200)


def _mask_secret(secret: str | None) -> str | None:
    if not secret:
        return None
    if len(secret) <= 4:
        return "••••••••"
    return f"••••••••{secret[-4:]}"


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _state(request: Request) -> Any:
    return request.app.state


def _tenant_or_404(request: Request, tenant_id: str, *, include_inactive: bool = True) -> TenantData:
    store = _state(request).tenants
    try:
        return store.get_any(tenant_id) if include_inactive else store.get(tenant_id)
    except TenantNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Cliente '{tenant_id}' não encontrado.") from exc


def _validation_response(exc: ValidationError) -> JSONResponse:
    errors = [
        {"loc": ".".join(str(p) for p in err.get("loc", ())), "msg": err.get("msg", "inválido")}
        for err in exc.errors()
    ]
    first = errors[0] if errors else {"loc": "", "msg": "dados inválidos"}
    detail = f"Validação falhou em '{first['loc']}': {first['msg']}" if first["loc"] else first["msg"]
    if len(errors) > 1:
        detail += f" (+{len(errors) - 1} erro(s))"
    return JSONResponse(status_code=422, content={"detail": detail, "errors": errors})


def _tenant_summary(t: TenantData) -> dict[str, Any]:
    plan_spec = PLAN_SPECS.get(t.tenant.plan_tier) or PLAN_SPECS["pro"]
    return {
        "tenant_id": t.tenant_id,
        "display_name": t.tenant.display_name,
        "segment": t.tenant.segment.value,
        "niche_name": t.tenant.niche_name,
        "custom_instructions": t.tenant.custom_instructions,
        "plan_tier": t.tenant.plan_tier,
        "plan_spec": plan_spec,
        "monthly_turn_limit": t.tenant.monthly_turn_limit or plan_spec["monthly_turn_limit"],
        "followup_enabled": t.tenant.followup_enabled,
        "followup_delay_minutes": t.tenant.followup_delay_minutes,
        "followup_max_attempts": t.tenant.followup_max_attempts,
        "followup_steps": [s.model_dump(mode="json") for s in t.tenant.followup_steps],
        "external_webhook_url": t.tenant.external_webhook_url,
        "active": t.tenant.active,
        "demo_data": t.demo_data,
        "whatsapp_provider": t.tenant.whatsapp_provider.value,
        "whatsapp_session_id": t.tenant.whatsapp_session_id,
        "webhook_secret_configured": bool(t.tenant.webhook_secret),
        "webhook_secret_masked": _mask_secret(t.tenant.webhook_secret),
        "crm_provider": t.tenant.crm_provider.value,
        "timezone": t.tenant.timezone,
        "debounce_silence_seconds": t.tenant.debounce_silence_seconds,
        "debounce_max_window_seconds": t.tenant.debounce_max_window_seconds,
        "split_messages": t.tenant.split_messages,
        "llm_model": t.tenant.llm_model,
        "sales_intensity": t.tenant.sales_intensity,
        "effective_sales_intensity": effective_sales_intensity(t.tenant),
        "agent_greeting_role": t.tenant.agent_greeting_role,
        "agent_name": t.tenant.agent_name,
        "agent_gender": t.tenant.agent_gender,
        "effective_greeting_role": effective_greeting_role(t.tenant),
        "card_style": t.catalog.card_style,
        "effective_card_style": effective_card_style(t.catalog, t.tenant.segment),
        "items": len(t.catalog.items),
        "delivery_zones": len(t.delivery.zones),
        "services": len(t.calendar.services) if t.calendar else 0,
    }


async def _invalidate_crm(request: Request, tenant_id: str) -> None:
    crm = _state(request).crm_cache.pop(tenant_id, None)
    if crm is not None:
        try:
            await crm.aclose()
        except Exception:  # noqa: BLE001
            pass


# --------------------------------------------------------------------------- #
# Visão geral & integrações
# --------------------------------------------------------------------------- #
@router.get("/overview")
async def overview(request: Request) -> dict[str, Any]:
    st = _state(request)
    settings = st.settings
    sandbox = await st.sandbox.status()
    return {
        "project_name": settings.project_name,
        "version": request.app.version,
        "environment": settings.environment,
        "gemini_model": settings.gemini_model,
        "redis_backend": settings.redis_backend,
        "debounce": {
            "silence_seconds": st.buffer.silence_seconds,
            "max_window_seconds": st.buffer.max_window_seconds,
            "split_messages": settings.split_messages,
        },
        "auth_required": settings.admin_auth_required,
        "sandbox_active": sandbox["active"],
        "sandbox_forced": sandbox["forced_by_environment"],
        "tenants": [_tenant_summary(t) for t in st.tenants.all()],
        "plans": PLAN_SPECS,
        "integrations": integration_overview(settings, st.tenants),
        "playground_gemini_available": st.playground.gemini_available,
        "server_time": utcnow().isoformat(),
    }


@router.get("/integrations")
async def integrations(request: Request) -> list[dict[str, Any]]:
    return integration_overview(_state(request).settings, _state(request).tenants)


@router.post("/integrations/test-all")
async def integrations_test_all(request: Request) -> list[dict[str, Any]]:
    st = _state(request)
    return await run_all_checks(st.settings, st.http_client, st.tenants)


@router.post("/integrations/{name}/test")
async def integrations_test(name: str, request: Request) -> dict[str, Any]:
    if name not in INTEGRATIONS:
        raise HTTPException(status_code=404, detail=f"Integração desconhecida: {name}")
    st = _state(request)
    return await run_check(name, st.settings, st.http_client, st.tenants)


# --------------------------------------------------------------------------- #
# Sandbox
# --------------------------------------------------------------------------- #
@router.get("/sandbox")
async def sandbox_get(request: Request) -> dict[str, Any]:
    return await _state(request).sandbox.status()


@router.put("/sandbox")
async def sandbox_put(request: Request, body: SandboxUpdate) -> Any:
    st = _state(request)
    sandbox = st.sandbox
    current = await sandbox.get_config()
    updates = body.model_dump(exclude_none=True)
    merged = {**current.model_dump(), **updates}
    if merged.get("debounce_silence_seconds") is not None and merged.get("debounce_max_window_seconds") is None:
        merged["debounce_max_window_seconds"] = max(
            st.buffer.max_window_seconds, float(merged["debounce_silence_seconds"]) + 5.0
        )
    try:
        new_config = SandboxConfig.model_validate(merged)
    except ValidationError as exc:
        return _validation_response(exc)
    await sandbox.save_config(new_config)

    # Aplica imediatamente no buffer e nas configurações em memória
    if new_config.debounce_silence_seconds is not None:
        st.buffer.silence_seconds = new_config.debounce_silence_seconds
    if new_config.debounce_max_window_seconds is not None:
        st.buffer.max_window_seconds = new_config.debounce_max_window_seconds
    st.settings.split_messages = new_config.split_messages
    if new_config.llm_model:
        st.settings.gemini_model = new_config.llm_model
    return await sandbox.status()


@router.post("/sandbox/phones")
async def sandbox_add_phone(request: Request, body: PhoneIn) -> dict[str, Any]:
    sandbox = _state(request).sandbox
    config = await sandbox.get_config()
    if body.phone not in config.allowed_phones:
        await sandbox.save_config(config.model_copy(update={"allowed_phones": [*config.allowed_phones, body.phone]}))
    return await sandbox.status()


@router.delete("/sandbox/phones/{phone}")
async def sandbox_remove_phone(request: Request, phone: str) -> dict[str, Any]:
    sandbox = _state(request).sandbox
    try:
        target = normalize_phone(phone)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="telefone inválido") from exc
    config = await sandbox.get_config()
    if target not in config.allowed_phones:
        detail = "Número vem de SANDBOX_ALLOWED_PHONES (.env) e não pode ser removido pelo painel." \
            if target in sandbox.seed_phones else "Número não está na whitelist."
        raise HTTPException(status_code=404, detail=detail)
    await sandbox.save_config(
        config.model_copy(update={"allowed_phones": [p for p in config.allowed_phones if p != target]})
    )
    return await sandbox.status()


@router.delete("/sandbox/sessions/{tenant_id}/{phone}")
async def sandbox_end_session(request: Request, tenant_id: TenantId, phone: str) -> dict[str, Any]:
    try:
        result = await _state(request).control.reset(tenant_id, phone)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="telefone inválido") from exc
    return {"reset": result, **(await _state(request).sandbox.status())}


# --------------------------------------------------------------------------- #
# Playground
# --------------------------------------------------------------------------- #
@router.post("/playground/simulate")
async def playground_simulate(request: Request, body: SimulateIn) -> dict[str, Any]:
    try:
        return await _state(request).playground.simulate(
            tenant_id=body.tenant_id, engine=body.engine, phone=body.phone, name=body.name, messages=body.messages
        )
    except PlaygroundUnavailable as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TenantNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Cliente '{body.tenant_id}' não encontrado ou inativo.") from exc


@router.delete("/playground/conversations/{tenant_id}/{phone}")
async def playground_reset(request: Request, tenant_id: TenantId, phone: str) -> dict[str, Any]:
    try:
        return await _state(request).playground.reset(tenant_id, phone)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="telefone inválido") from exc


# --------------------------------------------------------------------------- #
# Tenants (clientes): leitura, criação e edição com recarga imediata
# --------------------------------------------------------------------------- #
@router.get("/tenants")
async def tenants_list(request: Request) -> list[dict[str, Any]]:
    return [_tenant_summary(t) for t in _state(request).tenants.all()]


@router.get("/tenants/{tenant_id}")
async def tenants_get(request: Request, tenant_id: TenantId) -> dict[str, Any]:
    return _tenant_or_404(request, tenant_id).model_dump(mode="json")


async def _save_tenant(request: Request, payload: dict[str, Any], *, create: bool, path_id: str | None) -> Any:
    st = _state(request)
    # Normaliza debounce_max_window_seconds quando o usuário move apenas o slider de silêncio na UI
    t_raw = payload.get("tenant")
    if isinstance(t_raw, dict):
        s_val = t_raw.get("debounce_silence_seconds")
        m_val = t_raw.get("debounce_max_window_seconds")
        if s_val is not None and m_val is not None:
            try:
                if float(s_val) >= float(m_val):
                    t_raw["debounce_max_window_seconds"] = min(60.0, float(s_val) + 5.0)
            except (TypeError, ValueError):
                pass
        plan_code = str(t_raw.get("plan_tier") or "pro")
        plan_spec = PLAN_SPECS.get(plan_code) or PLAN_SPECS["pro"]
        if not plan_spec.get("followup_allowed", True):
            t_raw["followup_enabled"] = False
        max_items = plan_spec.get("max_catalog_items")
        cat_items = (payload.get("catalog") or {}).get("items") or []
        if max_items is not None and len(cat_items) > int(max_items):
            raise HTTPException(
                status_code=422,
                detail=(
                    f"O {plan_spec['name']} permite até {max_items} itens no catálogo "
                    f"(atual: {len(cat_items)}). Mude para o Plano Pro Vendas para catálogo ilimitado."
                ),
            )
    try:
        data = TenantData.model_validate(payload)
    except ValidationError as exc:
        return _validation_response(exc)
    if path_id is not None and data.tenant_id != path_id:
        raise HTTPException(status_code=422, detail="O tenant_id do corpo difere do informado na URL.")
    data = stamp_missing_price_dates(data, utcnow())
    try:
        saved = st.tenants.save(data, create=create)
    except TenantNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Cliente '{data.tenant_id}' não encontrado.") from exc
    except ConfigurationError as exc:
        raise HTTPException(status_code=409, detail=exc.message) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Falha ao gravar o arquivo do cliente ({type(exc).__name__}).") from exc
    await _invalidate_crm(request, saved.tenant_id)
    return {"tenant": saved.model_dump(mode="json"), "summary": _tenant_summary(saved)}


@router.post("/tenants", status_code=201)
async def tenants_create(request: Request, payload: dict[str, Any] = Body(...)) -> Any:
    return await _save_tenant(request, payload, create=True, path_id=None)


@router.put("/tenants/{tenant_id}")
async def tenants_update(request: Request, tenant_id: TenantId, payload: dict[str, Any] = Body(...)) -> Any:
    _tenant_or_404(request, tenant_id)
    return await _save_tenant(request, payload, create=False, path_id=tenant_id)


_IMAGE_MEDIA_EXTS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})
_VIDEO_MEDIA_EXTS: frozenset[str] = frozenset({".mp4", ".mov", ".webm"})
_MAX_IMAGE_UPLOAD_BYTES = 5 * 1024 * 1024
_MAX_VIDEO_UPLOAD_BYTES = 25 * 1024 * 1024


def _sniff_media_kind(ext: str, raw: bytes) -> Literal["image", "video"] | None:
    if ext in _IMAGE_MEDIA_EXTS:
        if ext == ".png" and raw.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image"
        if ext in (".jpg", ".jpeg") and raw.startswith(b"\xff\xd8\xff"):
            return "image"
        if ext == ".webp" and len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
            return "image"
        return None
    if ext in _VIDEO_MEDIA_EXTS:
        if ext in (".mp4", ".mov") and len(raw) >= 12 and b"ftyp" in raw[4:16]:
            return "video"
        if ext == ".webm" and raw.startswith(b"\x1a\x45\xdf\xa3"):
            return "video"
        return None
    return None


@router.post("/tenants/{tenant_id}/catalog/{item_id}/media")
async def catalog_media_upload(request: Request, tenant_id: TenantId, item_id: str) -> dict[str, Any]:
    """Recebe upload multipart (`file`) de imagem (<=5MB) ou vídeo (<=25MB) e salva sob `media_dir/catalog/<tenant_id>/`."""
    _tenant_or_404(request, tenant_id)
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,80}", item_id) or ".." in item_id:
        raise HTTPException(status_code=422, detail="item_id inválido para upload de mídia")

    content_type = request.headers.get("content-type") or ""
    if "multipart/form-data" not in content_type.lower():
        raise HTTPException(status_code=415, detail="Envie o arquivo via multipart/form-data (campo 'file').")

    body = await request.body()
    if len(body) > _MAX_VIDEO_UPLOAD_BYTES + 1024 * 256:
        raise HTTPException(status_code=413, detail="Arquivo excede o limite máximo de 25 MB.")

    raw_mime = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body
    parsed = BytesParser(policy=email_policy).parsebytes(raw_mime)
    if not parsed.is_multipart():
        raise HTTPException(status_code=400, detail="Corpo multipart inválido.")

    uploaded_filename: str | None = None
    uploaded_bytes: bytes | None = None
    for part in parsed.iter_parts():
        if part.get_param("name", header="content-disposition") == "file":
            uploaded_filename = part.get_filename() or ""
            payload_bytes = part.get_payload(decode=True)
            if isinstance(payload_bytes, bytes):
                uploaded_bytes = payload_bytes
            break

    if uploaded_bytes is None or not uploaded_bytes:
        raise HTTPException(status_code=422, detail="Campo 'file' obrigatório e não pode estar vazio.")

    ext = os.path.splitext((uploaded_filename or "").strip().lower())[1]
    kind = _sniff_media_kind(ext, uploaded_bytes)
    if kind is None:
        raise HTTPException(
            status_code=422,
            detail="Formato ou assinatura binária inválida. Imagens: .jpg, .png, .webp; Vídeos: .mp4, .mov, .webm.",
        )
    if kind == "image" and len(uploaded_bytes) > _MAX_IMAGE_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Imagem excede o limite de 5 MB.")
    if kind == "video" and len(uploaded_bytes) > _MAX_VIDEO_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Vídeo excede o limite de 25 MB.")

    safe_prefix = re.sub(r"[^a-z0-9_-]", "-", item_id.lower()).strip("-")[:40] or "item"
    safe_name = f"{safe_prefix}-{uuid.uuid4().hex[:8]}{ext}"
    st = _state(request)
    tenant_root = (st.settings.media_dir / "catalog" / tenant_id).resolve()
    tenant_root.mkdir(parents=True, exist_ok=True)
    target = (tenant_root / safe_name).resolve()
    if not target.is_relative_to(tenant_root):
        raise HTTPException(status_code=400, detail="Caminho de destino inválido.")
    target.write_bytes(uploaded_bytes)

    return {
        "url": f"/media/catalog/{tenant_id}/{safe_name}",
        "filename": safe_name,
        "kind": kind,
        "bytes": len(uploaded_bytes),
    }


@router.delete("/tenants/{tenant_id}/catalog/{item_id}/media")
async def catalog_media_delete(
    request: Request,
    tenant_id: TenantId,
    item_id: str,
    url: str = "",
) -> dict[str, Any]:
    """Remove mídia local do catálogo quando pertence ao `tenant_id`."""
    _tenant_or_404(request, tenant_id)
    prefix = f"/media/catalog/{tenant_id}/"
    clean_url = (url or "").strip()
    if not clean_url.startswith(prefix):
        raise HTTPException(status_code=422, detail="URL de mídia inválida para este cliente.")
    filename = clean_url[len(prefix) :]
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,160}", filename) or ".." in filename:
        raise HTTPException(status_code=422, detail="Nome de arquivo inválido.")

    st = _state(request)
    tenant_root = (st.settings.media_dir / "catalog" / tenant_id).resolve()
    target = (tenant_root / filename).resolve()
    if not target.is_relative_to(tenant_root):
        raise HTTPException(status_code=422, detail="Caminho inválido.")
    deleted_file = False
    if target.is_file():
        target.unlink()
        deleted_file = True
    return {"deleted": True, "file_removed": deleted_file, "item_id": item_id, "url": clean_url}


@router.get("/tenants/{tenant_id}/usage")
async def tenant_usage(request: Request, tenant_id: TenantId) -> dict[str, Any]:
    """Retorna consumo real de tokens (mês e dia atual), quebra por modelo e custo estimado em USD e BRL."""
    t = _tenant_or_404(request, tenant_id)
    st = _state(request)
    tracker = getattr(st, "usage_tracker", None)
    if tracker is None:
        from src.core.usage import UsageTracker

        tracker = UsageTracker(getattr(st, "redis", None))
    data = await tracker.get_tenant_usage(
        tenant_id,
        usd_to_brl_rate=st.settings.usd_to_brl_rate,
    )
    data["monthly_turn_limit"] = t.tenant.monthly_turn_limit
    return data


@router.get("/tenants/{tenant_id}/crm/kanban/discover")
async def crm_kanban_discover(
    request: Request,
    tenant_id: TenantId,
    provider: str | None = None,
    account_id: int | None = None,
    location_id: str | None = None,
    token_setting: str | None = None,
    location_setting: str | None = None,
) -> dict[str, Any]:
    """Consulta funis/pipelines, etapas e sequências/workflows do CRM (Chatwoot/AstraChat ou GoHighLevel)."""
    t = _tenant_or_404(request, tenant_id)
    st = _state(request)
    settings = st.settings
    eff_provider = (provider or t.tenant.crm_provider.value or "").strip().lower()

    if eff_provider == CRMProvider.GHL.value:
        from pydantic import SecretStr

        from src.crm.ghl import GHLConnector

        cfg_ghl = t.crm.ghl
        tok_field = (token_setting or (cfg_ghl.token_setting if cfg_ghl else "") or "ghl_vizzu_api_token").strip()
        loc_field = (location_setting or (cfg_ghl.location_setting if cfg_ghl else "") or "ghl_vizzu_location_id").strip()
        if not (tok_field.startswith("ghl_") and tok_field.endswith("_token")):
            raise HTTPException(status_code=422, detail="Campo de token GHL inválido (use padrão ghl_*_token).")
        if not (loc_field.startswith("ghl_") and loc_field.endswith("_location_id")):
            raise HTTPException(status_code=422, detail="Campo de location GHL inválido (use padrão ghl_*_location_id).")

        token = getattr(settings, tok_field, None)
        eff_location = (
            (location_id or "").strip()
            or (getattr(settings, loc_field, None) or "").strip()
            or ((cfg_ghl.location_id if cfg_ghl else "") or "").strip()
        )
        if not isinstance(token, SecretStr) or not eff_location:
            raise HTTPException(
                status_code=400,
                detail=f"GHL não configurado no servidor (defina {tok_field.upper()} e {loc_field.upper()} no .env ou informe location_id).",
            )
        ghl_conn = GHLConnector(token, eff_location, client=getattr(st, "http_client", None))
        try:
            funnels = await ghl_conn.list_kanban_funnels()
            sequences = await ghl_conn.list_kanban_sequences()
        except CRMError as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Não foi possível carregar pipelines do GoHighLevel ({exc.message}).",
            ) from exc
        finally:
            await ghl_conn.aclose()
        return {
            "tenant_id": tenant_id,
            "provider": CRMProvider.GHL.value,
            "location_id": eff_location,
            "funnels": funnels,
            "sequences": sequences,
        }

    if eff_provider != CRMProvider.CHATWOOT.value:
        raise HTTPException(
            status_code=422,
            detail="Selecione 'chatwoot' ou 'ghl' como CRM Nativo do cliente para carregar funis/pipelines.",
        )

    if not settings.chatwoot_enabled or settings.chatwoot_api_token is None or not settings.chatwoot_base_url:
        raise HTTPException(
            status_code=400,
            detail="ChatCRM / AstraChat não configurado no servidor (defina CHATWOOT_BASE_URL e CHATWOOT_API_TOKEN no .env).",
        )
    target_account_id = account_id or (t.crm.chatwoot.account_id if t.crm.chatwoot else None)
    if target_account_id is None or target_account_id < 1:
        raise HTTPException(
            status_code=422,
            detail="Informe um account_id válido do ChatCRM/AstraChat para carregar os funis.",
        )

    from src.crm.chatwoot import ChatwootConnector

    connector = ChatwootConnector(
        settings.chatwoot_base_url,
        settings.chatwoot_api_token,
        account_id=int(target_account_id),
        client=getattr(st, "http_client", None),
    )
    try:
        funnels = await connector.list_kanban_funnels()
        try:
            sequences = await connector.list_kanban_sequences()
        except CRMError:
            sequences = []
    except CRMError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Não foi possível carregar funis do ChatCRM ({exc.message}).",
        ) from exc
    finally:
        await connector.aclose()

    return {
        "tenant_id": tenant_id,
        "provider": CRMProvider.CHATWOOT.value,
        "account_id": int(target_account_id),
        "funnels": funnels,
        "sequences": sequences,
    }


# --------------------------------------------------------------------------- #
# System Prompt por cliente (Camada 1 somente leitura; Camadas 2 e 3 editáveis)
# --------------------------------------------------------------------------- #
class PromptLayersIn(BaseModel):
    playbook_override: str | None = Field(default=None, max_length=MAX_LAYER_CHARS + 2000)
    custom_instructions: str | None = Field(default=None, max_length=MAX_LAYER_CHARS + 2000)


class PromptSaveIn(PromptLayersIn):
    # Confirmação explícita (validada quando enviada)
    confirm_tenant_id: str | None = Field(default=None, max_length=64)


_PREVIEW_PHONE = "5591900000000"


def _prompt_history_dir(request: Request, tenant_id: str) -> Path | None:
    store = _state(request).tenants
    path_for = getattr(store, "path_for", None)
    if path_for is None:
        return None
    return Path(path_for(tenant_id)).parent / ".prompt_history" / tenant_id


def _list_prompt_revisions(request: Request, tenant_id: str, limit: int = 20) -> list[dict[str, Any]]:
    folder = _prompt_history_dir(request, tenant_id)
    if folder is None or not folder.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for f in sorted(folder.glob("*.json"), reverse=True)[:limit]:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append({"revision": f.stem, "saved_at": data.get("saved_at"), **{
            k: data.get(k) for k in ("playbook_override", "custom_instructions")
        }})
    return out


def _backup_prompt_layers(request: Request, tenant: TenantData) -> str | None:
    folder = _prompt_history_dir(request, tenant.tenant_id)
    if folder is None:
        return None
    now = utcnow()
    revision = now.strftime("%Y%m%dT%H%M%S%fZ")
    try:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{revision}.json").write_text(
            json.dumps(
                {
                    "saved_at": now.isoformat(),
                    "playbook_override": tenant.tenant.playbook_override,
                    "custom_instructions": tenant.tenant.custom_instructions,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        # Retém apenas as 30 versões mais recentes
        for old in sorted(folder.glob("*.json"), reverse=True)[30:]:
            old.unlink(missing_ok=True)
    except OSError as exc:
        logger.warning("Falha ao gravar backup do prompt (%s)", type(exc).__name__)
        return None
    return revision


def _with_layers(tenant: TenantData, playbook_override: str | None, custom_instructions: str | None) -> TenantData:
    return tenant.model_copy(
        update={
            "tenant": tenant.tenant.model_copy(
                update={
                    "playbook_override": sanitize_prompt_layer(playbook_override),
                    "custom_instructions": sanitize_prompt_layer(custom_instructions),
                }
            )
        }
    )


def _prompt_state(request: Request, tenant: TenantData) -> dict[str, Any]:
    st = _state(request)
    lead = LeadProfile(tenant_id=tenant.tenant_id, phone=_PREVIEW_PHONE)
    eff_model = (
        st.settings.gemini_model
        if (tenant.tenant.llm_model or "").strip() in ("", "default")
        else tenant.tenant.llm_model
    )
    compiled = build_system_prompt(tenant, lead, stage=ConversationStage.DISCOVERY, effective_model=eff_model)
    eff_playbook = effective_playbook(tenant)
    custom_instr = tenant.tenant.custom_instructions or ""
    k_text = kernel_prompt()
    return {
        "tenant_id": tenant.tenant_id,
        "display_name": tenant.tenant.display_name,
        "segment": tenant.tenant.segment.value,
        "segment_default_playbook": default_segment_playbook(tenant.tenant.segment).replace(
            "{display_name}", tenant.tenant.display_name
        ),
        "playbook_override": tenant.tenant.playbook_override,
        "custom_instructions": tenant.tenant.custom_instructions,
        "effective_playbook": eff_playbook,
        "kernel_chars": len(k_text),
        "playbook_chars": len(eff_playbook),
        "custom_chars": len(custom_instr),
        "compiled_preview": compiled,
        "compiled_chars": len(compiled),
        "max_layer_chars": MAX_LAYER_CHARS,
        "revisions": _list_prompt_revisions(request, tenant.tenant_id),
    }


@router.get("/tenants/{tenant_id}/prompt")
async def tenant_prompt_get(request: Request, tenant_id: TenantId) -> dict[str, Any]:
    return _prompt_state(request, _tenant_or_404(request, tenant_id))


@router.post("/tenants/{tenant_id}/prompt/preview")
async def tenant_prompt_preview(request: Request, tenant_id: TenantId, body: PromptLayersIn) -> dict[str, Any]:
    """Compila o prompt com o rascunho do editor SEM gravar nada."""
    draft = _with_layers(_tenant_or_404(request, tenant_id), body.playbook_override, body.custom_instructions)
    state = _prompt_state(request, draft)
    state.pop("revisions", None)
    return state


@router.put("/tenants/{tenant_id}/prompt")
async def tenant_prompt_save(request: Request, tenant_id: TenantId, body: PromptSaveIn) -> Any:
    current = _tenant_or_404(request, tenant_id)
    if body.confirm_tenant_id is not None and body.confirm_tenant_id.strip() != tenant_id:
        raise HTTPException(
            status_code=422,
            detail=f"Confirmação inválida: digite exatamente '{tenant_id}' para aplicar a alteração do prompt.",
        )
    revision = _backup_prompt_layers(request, current)
    updated = _with_layers(current, body.playbook_override, body.custom_instructions)
    result = await _save_tenant(request, updated.model_dump(mode="json"), create=False, path_id=tenant_id)
    if isinstance(result, JSONResponse):
        return result
    saved = _tenant_or_404(request, tenant_id)
    logger.info("System prompt (camadas 2/3) atualizado tenant=%s backup=%s", tenant_id, revision)
    return {**result, "prompt": _prompt_state(request, saved), "backup_revision": revision}


# --------------------------------------------------------------------------- #
# Conversas reais & handoff
# --------------------------------------------------------------------------- #
@router.get("/conversations")
async def conversations_list(request: Request, tenant_id: str | None = None) -> list[dict[str, Any]]:
    st = _state(request)
    items = await st.conversation_store.list_conversations(tenant_id=tenant_id or None)
    out: list[dict[str, Any]] = []
    for item in items:
        lead = item["lead"]
        try:
            pause_info = await st.pause_registry.get(lead.tenant_id, lead.phone)
        except LoboError:
            pause_info = None
        out.append(
            {
                "tenant_id": lead.tenant_id,
                "phone": lead.phone,
                "phone_masked": mask_phone(lead.phone),
                "name": lead.name,
                "status": lead.status.value,
                "tags": lead.tags,
                "attributes": lead.attributes,
                "source": lead.source,
                "last_interaction_at": lead.last_interaction_at.isoformat(),
                "message_count": item["message_count"],
                "last_message": item["last_message"],
                "last_role": item["last_role"],
                "ai_paused": bool(pause_info) or lead.ai_paused,
                "pause": pause_info,
            }
        )
    return out


@router.post("/conversations/{tenant_id}/{phone}/resume")
async def conversations_resume(request: Request, tenant_id: TenantId, phone: str) -> dict[str, Any]:
    _tenant_or_404(request, tenant_id)
    try:
        return await _state(request).control.resume_ai(tenant_id, phone)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="telefone inválido") from exc


@router.post("/conversations/{tenant_id}/{phone}/pause")
async def conversations_pause(request: Request, tenant_id: TenantId, phone: str, body: PauseIn | None = None) -> dict[str, Any]:
    _tenant_or_404(request, tenant_id)
    try:
        return await _state(request).control.pause_ai(tenant_id, phone, hours=body.hours if body else None)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="telefone inválido") from exc
    except LoboError as exc:
        raise HTTPException(status_code=503, detail=exc.message) from exc


@router.delete("/conversations/{tenant_id}/{phone}")
async def conversations_reset(request: Request, tenant_id: TenantId, phone: str) -> dict[str, Any]:
    try:
        return await _state(request).control.reset(tenant_id, phone)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="telefone inválido") from exc


# --------------------------------------------------------------------------- #
# Webhooks & disparo de teste real
# --------------------------------------------------------------------------- #
@router.get("/webhooks")
async def webhooks(request: Request) -> dict[str, Any]:
    proto = request.headers.get("x-forwarded-proto") or request.url.scheme
    host = request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc
    st = _state(request)
    return {
        "base_url": f"{proto}://{host}",
        "trigger_keywords": (await st.sandbox.get_config()).trigger_keywords,
        "tenants": [
            {
                **_tenant_summary(t),
                "paths": {p: f"/webhook/{t.tenant_id}/{p}" for p in ("waha", "astracalls")},
            }
            for t in st.tenants.all()
        ],
    }


@router.put("/webhooks/{tenant_id}")
async def webhooks_update(request: Request, tenant_id: TenantId, body: WebhookConfigUpdate) -> dict[str, Any]:
    st = _state(request)
    existing = _tenant_or_404(request, tenant_id)
    payload = existing.model_dump(mode="json")
    t_dict = payload.setdefault("tenant", {})
    if body.whatsapp_provider is not None:
        t_dict["whatsapp_provider"] = body.whatsapp_provider
    if "whatsapp_session_id" in body.model_fields_set:
        t_dict["whatsapp_session_id"] = (body.whatsapp_session_id or "").strip() or None
    if "webhook_secret" in body.model_fields_set:
        raw_secret = (body.webhook_secret or "").strip()
        if not raw_secret:
            t_dict["webhook_secret"] = None
        elif raw_secret.startswith("••••"):
            t_dict["webhook_secret"] = existing.tenant.webhook_secret
        else:
            t_dict["webhook_secret"] = raw_secret
    try:
        validated = TenantData.model_validate(payload)
    except ValidationError as exc:
        return _validation_response(exc)  # type: ignore[return-value]
    saved = st.tenants.save(validated)
    return {
        **_tenant_summary(saved),
        "paths": {p: f"/webhook/{saved.tenant_id}/{p}" for p in ("waha", "astracalls")},
    }


@router.post("/followup/run")
async def followup_run(request: Request, body: FollowUpRunIn | None = None) -> dict[str, Any]:
    st = _state(request)
    opts = body or FollowUpRunIn()
    return await st.followup.run_sweep(
        tenant_id=opts.tenant_id or None,
        dry_run=opts.dry_run,
        force=opts.force,
    )


@router.get("/followup/status")
async def followup_status(request: Request, tenant_id: str | None = None) -> dict[str, Any]:
    """Status do agendador automático + fila: quem recebe o próximo toque e quando (sem enviar nada)."""
    st = _state(request)
    scheduler = getattr(st, "followup_scheduler", None)
    preview = await st.followup.run_sweep(tenant_id=tenant_id or None, dry_run=True)
    queue: list[dict[str, Any]] = []
    for item in preview.get("eligible", []):
        queue.append({**{k: item.get(k) for k in ("tenant_id", "phone_masked", "name", "attempt", "total_steps",
                                                    "step_label", "strategy")}, "due_in_minutes": 0.0})
    for item in preview.get("skipped", []):
        if item.get("reason") == "delay_not_reached":
            queue.append({
                "tenant_id": item.get("tenant_id"),
                "phone_masked": item.get("phone"),
                "attempt": item.get("step"),
                "strategy": item.get("strategy"),
                "due_in_minutes": round(max(0.0, item["required_minutes"] - item["elapsed_minutes"]), 1),
            })
    queue.sort(key=lambda q: q.get("due_in_minutes") or 0)
    reasons: dict[str, int] = {}
    for item in preview.get("skipped", []):
        reasons[item.get("reason", "?")] = reasons.get(item.get("reason", "?"), 0) + 1
    return {
        "scheduler": scheduler.status() if scheduler is not None else {"running": False},
        "evaluated": preview.get("evaluated", 0),
        "queue": queue[:50],
        "skipped_reasons": reasons,
    }


@router.get("/tenants/{tenant_id}/followup/board")
async def tenant_followup_board(request: Request, tenant_id: TenantId) -> dict[str, Any]:
    """Painel operacional de Follow-up do cliente: KPIs + Kanban por etapa + Tabela de leads (R5.2)."""
    _tenant_or_404(request, tenant_id)
    st = _state(request)
    board = await st.followup.get_tenant_board(tenant_id)
    scheduler = getattr(st, "followup_scheduler", None)
    board["scheduler"] = scheduler.status() if scheduler is not None else {"running": False}
    return board


@router.get("/tenants/{tenant_id}/followup/{phone}/history")
async def tenant_followup_lead_history(request: Request, tenant_id: TenantId, phone: str) -> dict[str, Any]:
    """Histórico individual de follow-up e conversa de um lead (R5.3)."""
    _tenant_or_404(request, tenant_id)
    try:
        clean_phone = _phone(phone)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="telefone inválido") from exc
    return await _state(request).followup.get_lead_followup_detail(tenant_id, clean_phone)


@router.post("/tenants/{tenant_id}/followup/{phone}/pause")
async def tenant_followup_lead_pause(
    request: Request,
    tenant_id: TenantId,
    phone: str,
    body: FollowUpPauseIn | None = None,
) -> dict[str, Any]:
    """Pausa o follow-up individual de um lead (R5.2)."""
    _tenant_or_404(request, tenant_id)
    try:
        clean_phone = _phone(phone)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="telefone inválido") from exc
    reason = (body.reason if body and body.reason else "Pausado manualmente pelo painel")
    return await _state(request).followup.pause_lead_followup(tenant_id, clean_phone, reason=reason)


@router.post("/tenants/{tenant_id}/followup/{phone}/resume")
async def tenant_followup_lead_resume(request: Request, tenant_id: TenantId, phone: str) -> dict[str, Any]:
    """Retoma o follow-up individual de um lead pausado (R5.2)."""
    _tenant_or_404(request, tenant_id)
    try:
        clean_phone = _phone(phone)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="telefone inválido") from exc
    return await _state(request).followup.resume_lead_followup(tenant_id, clean_phone)


@router.get("/confirmations")
async def internal_confirmations_list(request: Request, tenant_id: str | None = None) -> list[dict[str, Any]]:
    """Lista confirmações internas não-bloqueantes registradas pelos agentes (R2.4)."""
    st = _state(request)
    handoff_svc = getattr(st, "handoff", None)
    if handoff_svc is None:
        return []
    return handoff_svc.list_internal_confirmations(tenant_id=tenant_id or None)


# --------------------------------------------------------------------------- #
# Kernel global do agente (Camada 1) — independente de cliente, somente leitura
# --------------------------------------------------------------------------- #
@router.get("/kernel")
async def kernel_get() -> dict[str, Any]:
    text = kernel_prompt()
    return {
        "kernel": text,
        "chars": len(text),
        "blocks": re.findall(r"<([a-z_]+)>", text),
        "editable": False,
    }


@router.post("/gateway/test-send")
async def gateway_test_send(request: Request, body: SendTestIn) -> dict[str, Any]:
    st = _state(request)
    tenant = _tenant_or_404(request, body.tenant_id)
    provider = Provider(body.provider)
    try:
        gateway = st.get_gateway(provider)
    except ConfigurationError as exc:
        raise HTTPException(status_code=400, detail=exc.message) from exc
    session = body.session_id or tenant.tenant.whatsapp_session_id or gateway.default_session
    outgoing = OutgoingMessage(
        tenant_id=tenant.tenant_id,
        provider=provider,
        session_id=session,
        contact_phone=body.phone,
        text=body.text,
        simulate_typing=False,
    )
    # Registra o eco ANTES do envio: o webhook `from_me` desta mensagem não pausa a IA.
    await st.pause_registry.register_bot_outbound(tenant.tenant_id, body.phone, text=body.text)
    try:
        result = await gateway.send_message(outgoing)
    except GatewayError as exc:
        raise HTTPException(status_code=502, detail=f"{provider.value.upper()} recusou o envio: {exc.message}") from exc
    if result.message_id:
        await st.pause_registry.register_bot_outbound(tenant.tenant_id, body.phone, message_id=result.message_id)
    logger.info("Disparo de teste via %s sessão=%s contato=%s", provider.value, session, mask_phone(body.phone))
    return {"provider": provider.value, "session_id": session, "message_id": result.message_id, "to": body.phone}


__all__ = ["router"]
