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

from typing import Any, ClassVar

import httpx
from pydantic import SecretStr

from src.core.exceptions import CRMError
from src.core.schemas import (
    CRMProvider,
    LeadProfile,
    StandardTag,
    normalize_phone,
    validate_human_name,
)
from src.crm.base import CRMConnector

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
        return StandardTag.HUMAN_HANDOFF.value in tags

    async def escalate_to_human(self, lead: LeadProfile, note: str) -> None:
        await super().escalate_to_human(lead, note)
        if self.handoff_user_id:
            contact_id = await self.ensure_contact(lead)
            await self._request(
                "PUT", f"/contacts/{contact_id}", lead=lead, json={"assignedTo": self.handoff_user_id}
            )

