"""Conector GoHighLevel (LeadConnector API v2) — Vizzu Psicologia.

Base: https://services.leadconnectorhq.com
Headers: `Authorization: Bearer <Private Integration Token>`, `Version: 2021-07-28`
- POST   /contacts/upsert          localizar/criar contato por telefone (por location)
- POST   /contacts/{id}/notes      anotação interna
- POST   /contacts/{id}/tags       adicionar tags (não remove as existentes)
- DELETE /contacts/{id}/tags       remover tags
- GET    /contacts/{id}            tags atuais (detecção de humano ativo)
- PUT    /contacts/{id}            atribuir responsável no handoff (`assignedTo`)
"""

from __future__ import annotations

import json
import logging
import re
from datetime import timedelta
from typing import Any, ClassVar

import httpx
from pydantic import SecretStr

from src.core.exceptions import CRMError
from src.core.schemas import (
    CRMProvider,
    LeadProfile,
    StandardTag,
    normalize_phone,
    utcnow,
    validate_human_name,
)
from src.crm.base import CRMConnector

logger = logging.getLogger("lobo.crm.ghl")
GHL_BASE_URL = "https://services.leadconnectorhq.com"
GHL_API_VERSION = "2021-07-28"


def format_e164(phone: str) -> str:
    """Formata telefone no padrão oficial E.164 com `+` na frente (`+<país><DDD><número>`)."""
    digits = normalize_phone(phone)
    return f"+{digits}"


def br_phone_e164_variants(phone: str) -> tuple[str, list[str]]:
    """Gera o telefone canônico E.164 e as variantes de busca (com e sem 9º dígito) para celulares BR.

    Retorna `(canonical_e164, [variant_with_9, variant_without_9])`.
    Para números brasileiros móveis (`55` + DDD 2 dígitos + 8 ou 9 dígitos iniciados em 6-9),
    a variante canônica possui sempre 13 dígitos (`+55<DDD>9<8 dígitos>`), seguida da variante
    legada de 12 dígitos (`+55<DDD><8 dígitos>`) usada pelo WhatsApp/WAHA em contas antigas.
    """
    digits = normalize_phone(phone)
    if digits.startswith("55") and len(digits) in (12, 13):
        ddd = digits[2:4]
        subscriber = digits[4:]
        if len(subscriber) == 8 and subscriber[0] in "6789":
            with_nine = f"+55{ddd}9{subscriber}"
            without_nine = f"+55{ddd}{subscriber}"
            return with_nine, [with_nine, without_nine]
        if len(subscriber) == 9 and subscriber[0] == "9" and subscriber[1] in "6789":
            with_nine = f"+55{ddd}{subscriber}"
            without_nine = f"+55{ddd}{subscriber[1:]}"
            return with_nine, [with_nine, without_nine]
    canonical = f"+{digits}"
    return canonical, [canonical]


class GHLConnector(CRMConnector):
    provider: ClassVar[CRMProvider] = CRMProvider.GHL

    def __init__(
        self,
        api_token: SecretStr | str,
        location_id: str,
        *,
        base_url: str = GHL_BASE_URL,
        handoff_user_id: str | None = None,
        assignee_means_human: bool = False,
        bot_user_ids: list[str] | None = None,
        kanban_enabled: bool = False,
        kanban_funnel_id: str | None = None,
        kanban_stage_map: dict[str, str] | None = None,
        nurturing_sequence_id: str | None = None,
        sync_items_to_card: bool = True,
        create_closer_task_on_handoff: bool = True,
        allow_crm_in_sandbox: bool = False,
        source: str = "Lobo AI Sales Agent",
        timeout: float = 15.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(base_url, timeout=timeout, client=client)
        if not location_id:
            raise ValueError("GHLConnector: location_id é obrigatório")
        self._token = api_token.get_secret_value() if isinstance(api_token, SecretStr) else api_token
        self.location_id = location_id
        self.handoff_user_id = handoff_user_id
        self.assignee_means_human = bool(assignee_means_human)
        self.bot_user_ids = {str(u).strip() for u in (bot_user_ids or []) if str(u).strip()}
        self.kanban_enabled = bool(kanban_enabled)
        self.kanban_funnel_id = (kanban_funnel_id or "").strip() or None
        self.kanban_stage_map: dict[str, str] = {
            str(k): str(v).strip() for k, v in (kanban_stage_map or {}).items() if v and str(v).strip()
        }
        self.nurturing_sequence_id = (nurturing_sequence_id or "").strip() or None
        self.sync_items_to_card = bool(sync_items_to_card)
        self.create_closer_task_on_handoff = bool(create_closer_task_on_handoff)
        self.allow_crm_in_sandbox = bool(allow_crm_in_sandbox)
        self.source = source

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._token}",
            "Version": GHL_API_VERSION,
            "Accept": "application/json",
        }

    async def _find_existing_contact(
        self, lead: LeadProfile, variants: list[str]
    ) -> dict[str, Any] | None:
        """Busca contato existente na API v2 do GHL (`GET /contacts/search/duplicate`) por variantes E.164."""
        for number in variants:
            try:
                resp = await self._request(
                    "GET",
                    "/contacts/search/duplicate",
                    lead=lead,
                    params={"locationId": self.location_id, "number": number},
                )
            except CRMError as exc:
                if exc.context.get("status_code") == 404:
                    break
                raise
            contact = resp.get("contact") if isinstance(resp, dict) else None
            if isinstance(contact, dict) and contact.get("id"):
                return contact
        return None

    async def ensure_contact(self, lead: LeadProfile) -> str:
        if lead.crm_contact_id:
            return lead.crm_contact_id
        canonical_e164, variants = br_phone_e164_variants(lead.phone)
        existing = await self._find_existing_contact(lead, variants)
        if existing is not None:
            contact_id = str(existing["id"])
            lead.crm_contact_id = contact_id
            existing_name = validate_human_name(
                str(existing.get("firstName") or existing.get("name") or "")
            )
            lead_valid_name = validate_human_name(lead.name) if lead.name else None
            existing_phone = str(existing.get("phone") or "").strip()

            update_body: dict[str, Any] = {}
            if lead_valid_name and (
                not existing_name
                or (
                    lead.attributes.get("name_confirmed") == "sim"
                    and existing_name.lower() != lead_valid_name.lower()
                )
            ):
                update_body["firstName"] = lead_valid_name.split()[0]
                update_body["name"] = lead_valid_name
            if not existing_phone.startswith("+") or existing_phone != canonical_e164:
                update_body["phone"] = canonical_e164

            if update_body:
                update_body.setdefault(
                    "phone", existing_phone if existing_phone.startswith("+") else canonical_e164
                )
                await self._request("PUT", f"/contacts/{contact_id}", lead=lead, json=update_body)
                if lead_valid_name:
                    lead.name = lead_valid_name
            elif existing_name and not lead.name:
                lead.name = existing_name
                lead.attributes["name_confirmed"] = "sim"
            return contact_id

        body: dict[str, Any] = {
            "locationId": self.location_id,
            "phone": canonical_e164,
            "source": self.source,
        }
        if lead.name:
            body["name"] = lead.name
        resp = await self._request("POST", "/contacts/upsert", lead=lead, json=body)
        contact = resp.get("contact") if isinstance(resp, dict) else None
        if not isinstance(contact, dict) or not contact.get("id"):
            raise CRMError("GHL: resposta de upsert sem id de contato", tenant_id=lead.tenant_id)
        lead.crm_contact_id = str(contact["id"])
        if not lead.name:
            crm_name = validate_human_name(str(contact.get("firstName") or contact.get("name") or ""))
            if crm_name:
                lead.name = crm_name
                lead.attributes["name_confirmed"] = "sim"
        return lead.crm_contact_id

    async def add_private_note(self, lead: LeadProfile, content: str) -> None:
        contact_id = await self.ensure_contact(lead)
        await self._request("POST", f"/contacts/{contact_id}/notes", lead=lead, json={"body": content})

    async def add_tags(self, lead: LeadProfile, tags: list[str]) -> list[str]:
        contact_id = await self.ensure_contact(lead)
        clean = self._clean_tags(tags)
        resp = await self._request("POST", f"/contacts/{contact_id}/tags", lead=lead, json={"tags": clean})
        result = resp.get("tags") if isinstance(resp, dict) and isinstance(resp.get("tags"), list) else clean
        for t in clean:
            lead.add_tag(t)
        return [str(t) for t in result]

    async def remove_tags(self, lead: LeadProfile, tags: list[str]) -> None:
        contact_id = await self.ensure_contact(lead)
        clean = self._clean_tags(tags)
        await self._request("DELETE", f"/contacts/{contact_id}/tags", lead=lead, json={"tags": clean})
        for t in clean:
            lead.remove_tag(t)

    async def is_human_active(self, lead: LeadProfile) -> bool:
        contact_id = await self.ensure_contact(lead)
        resp = await self._request("GET", f"/contacts/{contact_id}", lead=lead)
        contact = resp.get("contact", {}) if isinstance(resp, dict) else {}
        tags = [str(t).lower() for t in contact.get("tags") or []]
        if StandardTag.HUMAN_HANDOFF.value in tags:
            return True
        if self.assignee_means_human:
            assigned_to = str(contact.get("assignedTo") or "").strip()
            if assigned_to and assigned_to not in self.bot_user_ids:
                return True
        return False

    async def escalate_to_human(self, lead: LeadProfile, note: str) -> None:
        await super().escalate_to_human(lead, note)
        if self.handoff_user_id:
            contact_id = await self.ensure_contact(lead)
            await self._request(
                "PUT", f"/contacts/{contact_id}", lead=lead, json={"assignedTo": self.handoff_user_id}
            )

    # ------------------------------------------------------------------ #
    # GoHighLevel API v2 — Pipelines / Opportunities / Tasks / Workflows
    # ------------------------------------------------------------------ #
    @staticmethod
    def _is_sandbox_lead(lead: LeadProfile) -> bool:
        return bool(
            lead.is_sandbox
            or str(lead.attributes.get("is_sandbox") or "").lower() in ("true", "1", "sim")
        )

    def _can_write_kanban(self, lead: LeadProfile) -> bool:
        if not self.kanban_enabled:
            return False
        if self._is_sandbox_lead(lead) and not self.allow_crm_in_sandbox:
            return False
        return True

    async def list_kanban_funnels(self) -> list[dict[str, Any]]:
        """Lista pipelines e etapas do GHL (`GET /opportunities/pipelines?locationId=...`)."""
        resp = await self._request(
            "GET",
            "/opportunities/pipelines",
            params={"locationId": self.location_id},
        )
        raw_pipes = resp.get("pipelines", []) if isinstance(resp, dict) else []
        out: list[dict[str, Any]] = []
        for p in raw_pipes if isinstance(raw_pipes, list) else []:
            if not isinstance(p, dict) or not p.get("id"):
                continue
            stages = [
                {"id": str(s["id"]), "name": str(s.get("name") or "")}
                for s in (p.get("stages") or [])
                if isinstance(s, dict) and s.get("id")
            ]
            out.append({"id": str(p["id"]), "name": str(p.get("name") or ""), "stages": stages})
        return out

    async def list_kanban_sequences(self) -> list[dict[str, Any]]:
        """Lista workflows disponíveis na location do GHL (`GET /workflows/?locationId=...`)."""
        try:
            resp = await self._request("GET", "/workflows/", params={"locationId": self.location_id})
        except CRMError:
            return []
        raw_wf = resp.get("workflows", []) if isinstance(resp, dict) else []
        return [
            {"id": str(w["id"]), "name": str(w.get("name") or "")}
            for w in (raw_wf if isinstance(raw_wf, list) else [])
            if isinstance(w, dict) and w.get("id")
        ]

    async def ensure_kanban_card(self, lead: LeadProfile, *, stage_key: str = "new_lead") -> str | None:
        """Localiza ou cria a Opportunity no Pipeline do GHL e salva `crm_kanban_card_id` no lead."""
        if not self._can_write_kanban(lead) or not self.kanban_funnel_id:
            return None
        cached_id = (lead.attributes.get("crm_kanban_card_id") or "").strip()
        if cached_id:
            return cached_id

        try:
            contact_id = await self.ensure_contact(lead)
            search = await self._request(
                "GET",
                "/opportunities/search",
                lead=lead,
                params={
                    "location_id": self.location_id,
                    "contact_id": contact_id,
                    "pipeline_id": self.kanban_funnel_id,
                },
            )
            opps = search.get("opportunities", []) if isinstance(search, dict) else []
            if isinstance(opps, list) and opps:
                best = max(opps, key=lambda o: (o.get("status") == "open", str(o.get("updatedAt") or "")))
                if isinstance(best, dict) and best.get("id"):
                    opp_id = str(best["id"])
                    lead.attributes["crm_kanban_card_id"] = opp_id
                    existing_stage = str(best.get("pipelineStageId") or "")
                    for k, sid in self.kanban_stage_map.items():
                        if sid == existing_stage:
                            lead.attributes["_crm_kanban_stage_key"] = k
                            break
                    return opp_id

            target_stage_id = (
                self.kanban_stage_map.get(stage_key)
                or self.kanban_stage_map.get("new_lead")
                or next(iter(self.kanban_stage_map.values()), None)
            )
            if not target_stage_id:
                return None

            opp_name = lead.name or format_e164(lead.phone)
            body: dict[str, Any] = {
                "pipelineId": self.kanban_funnel_id,
                "locationId": self.location_id,
                "name": opp_name,
                "pipelineStageId": target_stage_id,
                "status": "open",
                "contactId": contact_id,
                "monetaryValue": 0,
            }
            created = await self._request("POST", "/opportunities/", lead=lead, json=body)
            opp = created.get("opportunity", created) if isinstance(created, dict) else {}
            if not isinstance(opp, dict) or not opp.get("id"):
                return None
            opp_id = str(opp["id"])
            lead.attributes["crm_kanban_card_id"] = opp_id
            if self.kanban_stage_map.get(stage_key) == target_stage_id:
                lead.attributes["_crm_kanban_stage_key"] = stage_key
            lead.attributes["_crm_kanban_card_name"] = opp_name
            return opp_id
        except Exception as exc:  # noqa: BLE001
            logger.warning("GHL ensure_kanban_card falhou (%s) %s", type(exc).__name__, lead.log_context())
            return None

    async def sync_lead_kanban_stage(
        self,
        lead: LeadProfile,
        stage_key: str,
        *,
        lead_status: str | None = None,
        close_reason: str | None = None,
    ) -> bool:
        """Move a Opportunity no pipeline GHL para `stage_key` e atualiza status/nome."""
        if not self._can_write_kanban(lead):
            return False
        target_stage_id = self.kanban_stage_map.get(stage_key)
        if not target_stage_id:
            return False

        try:
            opp_id = await self.ensure_kanban_card(lead, stage_key=stage_key)
            if not opp_id:
                return False

            patch: dict[str, Any] = {}
            if lead.attributes.get("_crm_kanban_stage_key") != stage_key:
                patch["pipelineStageId"] = target_stage_id
            if lead_status in ("open", "won", "lost") and lead.attributes.get("_crm_kanban_lead_status") != lead_status:
                patch["status"] = lead_status
            if close_reason and lead_status == "lost" and lead.attributes.get("_crm_kanban_close_reason") != close_reason:
                patch["lostReason"] = close_reason[:240]
            if lead.name and not lead.attributes.get("_crm_kanban_active_item"):
                if lead.attributes.get("_crm_kanban_card_name") != lead.name:
                    patch["name"] = lead.name

            if patch:
                if self.kanban_funnel_id:
                    patch.setdefault("pipelineId", self.kanban_funnel_id)
                await self._request("PUT", f"/opportunities/{opp_id}", lead=lead, json=patch)
                lead.attributes["_crm_kanban_stage_key"] = stage_key
                if "status" in patch:
                    lead.attributes["_crm_kanban_lead_status"] = str(patch["status"])
                if "lostReason" in patch:
                    lead.attributes["_crm_kanban_close_reason"] = str(patch["lostReason"])
                if "name" in patch:
                    lead.attributes["_crm_kanban_card_name"] = str(patch["name"])
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("GHL sync_lead_kanban_stage(%s) falhou (%s) %s", stage_key, type(exc).__name__, lead.log_context())
            return False

    async def add_card_item(
        self,
        lead: LeadProfile,
        *,
        title: str,
        value_cents: int,
        quantity: int = 1,
        replace_existing: bool = True,
    ) -> None:
        """Atualiza produto/serviço e valor monetário (`monetaryValue`) na Opportunity do GHL (substitui ao trocar)."""
        if not self._can_write_kanban(lead) or not self.sync_items_to_card:
            return
        clean_title = (title or "").strip()[:120]
        if not clean_title or int(value_cents) < 0:
            return
        norm_title = re.sub(r"\s+", " ", clean_title.lower())
        qty = max(1, int(quantity))
        total_cents = int(value_cents) * qty

        prev_active: dict[str, Any] = {}
        try:
            raw_act = lead.attributes.get("_crm_kanban_active_item")
            if raw_act:
                parsed = json.loads(raw_act)
                if isinstance(parsed, dict):
                    prev_active = parsed
        except Exception:  # noqa: BLE001
            prev_active = {}

        if prev_active.get("norm") == norm_title and int(prev_active.get("value_cents") or -1) == total_cents:
            return
        if prev_active and not replace_existing:
            return

        try:
            opp_id = await self.ensure_kanban_card(lead, stage_key="qualifying")
            if not opp_id:
                return
            opp_title = f"{lead.name or format_e164(lead.phone)} — {clean_title}"[:120]
            body: dict[str, Any] = {
                "name": opp_title,
                "monetaryValue": round(total_cents / 100.0, 2),
            }
            if self.kanban_funnel_id:
                body["pipelineId"] = self.kanban_funnel_id
            await self._request("PUT", f"/opportunities/{opp_id}", lead=lead, json=body)
            lead.attributes["_crm_kanban_active_item"] = json.dumps(
                {"title": clean_title, "norm": norm_title, "value_cents": total_cents},
                ensure_ascii=False,
            )
            lead.attributes["_crm_kanban_card_name"] = opp_title
        except Exception as exc:  # noqa: BLE001
            logger.warning("GHL add_card_item falhou (%s) %s", type(exc).__name__, lead.log_context())

    async def create_card_task(
        self,
        lead: LeadProfile,
        *,
        title: str,
        description: str = "",
    ) -> None:
        """Cria tarefa para o atendente/closer no contato do GHL (`POST /contacts/{id}/tasks`)."""
        if not self._can_write_kanban(lead) or not self.create_closer_task_on_handoff:
            return
        clean_title = (title or "Follow-up comercial").strip()[:160]
        clean_desc = (description or "").strip()[:1000]
        try:
            contact_id = await self.ensure_contact(lead)
            body: dict[str, Any] = {
                "title": clean_title,
                "body": clean_desc,
                "dueDate": (utcnow() + timedelta(hours=2)).isoformat(),
                "completed": False,
            }
            if self.handoff_user_id:
                body["assignedTo"] = self.handoff_user_id
            await self._request("POST", f"/contacts/{contact_id}/tasks", lead=lead, json=body)
        except Exception as exc:  # noqa: BLE001
            logger.warning("GHL create_card_task falhou (%s) %s", type(exc).__name__, lead.log_context())

    async def enroll_in_sequence(self, lead: LeadProfile, sequence_id: str | int) -> None:
        """Inscreve o contato em um workflow de nutrição do GHL (`POST /contacts/{id}/workflow/{wf}`)."""
        wf_id = str(sequence_id or "").strip()
        if not self._can_write_kanban(lead) or not wf_id:
            return
        try:
            raw_seqs = lead.attributes.get("_crm_kanban_sequences")
            enrolled: list[str] = [str(x) for x in (json.loads(raw_seqs) if raw_seqs else [])]
        except Exception:  # noqa: BLE001
            enrolled = []
        if wf_id in enrolled:
            return
        try:
            contact_id = await self.ensure_contact(lead)
            await self._request("POST", f"/contacts/{contact_id}/workflow/{wf_id}", lead=lead, json={})
            enrolled.append(wf_id)
            lead.attributes["_crm_kanban_sequences"] = json.dumps(enrolled[-20:])
        except Exception as exc:  # noqa: BLE001
            logger.warning("GHL enroll_in_sequence(%s) falhou (%s) %s", wf_id, type(exc).__name__, lead.log_context())

