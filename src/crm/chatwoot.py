"""Conector Chatwoot (Application API v1) — ChatCRM / Astrachat.

Endpoints (prefixo `/api/v1/accounts/{account_id}`; header `api_access_token`):
- GET  /contacts/search?q=            localizar contato pelo telefone
- POST /contacts                      criar contato
- GET  /contacts/{id}/conversations   conversas do contato
- POST /contacts/{id}/contact_inboxes + POST /conversations   criar conversa (inbox API)
- POST /conversations/{id}/messages   nota privada (`private: true`)
- GET/POST /conversations/{id}/labels tags (o POST SUBSTITUI a lista → fazemos merge)
- POST /conversations/{id}/toggle_status   reabrir (`open`) no handoff
- POST /conversations/{id}/assignments     atribuir time/agente no handoff
- GET  /conversations/{id}            atribuição atual (detecção de humano ativo)
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, ClassVar

import httpx
from pydantic import SecretStr

from src.core.exceptions import CRMError
from src.core.schemas import CRMProvider, LeadProfile, StandardTag, validate_human_name
from src.crm.base import CRMConnector

logger = logging.getLogger("lobo.crm.chatwoot")
_DIGITS = re.compile(r"\D")


def _payload(resp: Any) -> Any:
    return resp.get("payload", resp) if isinstance(resp, dict) else resp


def _kanban_data(resp: Any) -> Any:
    if isinstance(resp, dict):
        if "data" in resp:
            return resp["data"]
        if "payload" in resp:
            return resp["payload"]
    return resp


class ChatwootConnector(CRMConnector):
    provider: ClassVar[CRMProvider] = CRMProvider.CHATWOOT

    def __init__(
        self,
        base_url: str,
        api_token: SecretStr | str,
        *,
        account_id: int,
        inbox_id: int | None = None,
        handoff_team_id: int | None = None,
        handoff_assignee_id: int | None = None,
        bot_agent_ids: list[int] | None = None,
        assignee_means_human: bool = True,
        create_missing: bool = True,
        kanban_enabled: bool = False,
        kanban_funnel_id: int | None = None,
        kanban_stage_map: dict[str, int] | None = None,
        nurturing_sequence_id: int | None = None,
        sync_items_to_card: bool = True,
        create_closer_task_on_handoff: bool = True,
        allow_crm_in_sandbox: bool = False,
        timeout: float = 15.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(base_url, timeout=timeout, client=client)
        self._token = api_token.get_secret_value() if isinstance(api_token, SecretStr) else api_token
        self.account_id = account_id
        self.inbox_id = inbox_id
        self.handoff_team_id = handoff_team_id
        self.handoff_assignee_id = handoff_assignee_id
        self.bot_agent_ids = set(bot_agent_ids or [])
        self.assignee_means_human = assignee_means_human
        self.create_missing = create_missing
        self.kanban_enabled = bool(kanban_enabled)
        self.kanban_funnel_id = kanban_funnel_id
        self.kanban_stage_map: dict[str, int] = {
            str(k): int(v) for k, v in (kanban_stage_map or {}).items() if v is not None and int(v) >= 1
        }
        self.nurturing_sequence_id = nurturing_sequence_id
        self.sync_items_to_card = bool(sync_items_to_card)
        self.create_closer_task_on_handoff = bool(create_closer_task_on_handoff)
        self.allow_crm_in_sandbox = bool(allow_crm_in_sandbox)

    def _headers(self) -> dict[str, str]:
        return {"api_access_token": self._token}

    def _p(self, path: str) -> str:
        return f"/api/v1/accounts/{self.account_id}{path}"

    # ------------------------------------------------------------------ #
    # Contato & conversa
    # ------------------------------------------------------------------ #
    async def ensure_contact(self, lead: LeadProfile) -> str:
        if lead.crm_contact_id:
            return lead.crm_contact_id
        found = _payload(await self._request("GET", self._p("/contacts/search"), lead=lead, params={"q": lead.phone}))
        for contact in found if isinstance(found, list) else []:
            if _DIGITS.sub("", str(contact.get("phone_number") or "")) == lead.phone:
                lead.crm_contact_id = str(contact["id"])
                if not lead.name:
                    crm_name = validate_human_name(str(contact.get("name") or ""))
                    if crm_name:
                        lead.name = crm_name
                        lead.attributes["name_confirmed"] = "sim"
                return lead.crm_contact_id
        if not self.create_missing:
            raise CRMError("Chatwoot: contato não encontrado", tenant_id=lead.tenant_id)

        body: dict[str, Any] = {"name": lead.name or f"+{lead.phone}", "phone_number": f"+{lead.phone}"}
        if self.inbox_id:
            body["inbox_id"] = self.inbox_id
        created = _payload(await self._request("POST", self._p("/contacts"), lead=lead, json=body))
        contact = created.get("contact", created) if isinstance(created, dict) else {}
        if not contact.get("id"):
            raise CRMError("Chatwoot: resposta de criação de contato sem id", tenant_id=lead.tenant_id)
        lead.crm_contact_id = str(contact["id"])
        return lead.crm_contact_id

    async def ensure_conversation(self, lead: LeadProfile) -> str:
        if lead.crm_conversation_id:
            return lead.crm_conversation_id
        contact_id = await self.ensure_contact(lead)
        convs = _payload(await self._request("GET", self._p(f"/contacts/{contact_id}/conversations"), lead=lead))
        candidates = [
            c
            for c in (convs if isinstance(convs, list) else [])
            if self.inbox_id is None or c.get("inbox_id") == self.inbox_id
        ]
        if candidates:
            # prefere conversas não resolvidas; entre elas, a mais recente
            best = max(candidates, key=lambda c: (c.get("status") != "resolved", int(c.get("id", 0))))
            lead.crm_conversation_id = str(best["id"])
            return lead.crm_conversation_id

        if not (self.create_missing and self.inbox_id):
            raise CRMError("Chatwoot: conversa não encontrada para o contato", tenant_id=lead.tenant_id)
        ci = await self._request(
            "POST", self._p(f"/contacts/{contact_id}/contact_inboxes"), lead=lead, json={"inbox_id": self.inbox_id}
        )
        source_id = _payload(ci).get("source_id") if isinstance(_payload(ci), dict) else None
        if not source_id:
            raise CRMError("Chatwoot: não foi possível obter source_id do contact_inbox", tenant_id=lead.tenant_id)
        conv = await self._request(
            "POST",
            self._p("/conversations"),
            lead=lead,
            json={"source_id": source_id, "inbox_id": self.inbox_id, "contact_id": int(contact_id), "status": "pending"},
        )
        lead.crm_conversation_id = str(_payload(conv)["id"])
        return lead.crm_conversation_id

    # ------------------------------------------------------------------ #
    # Notas & tags
    # ------------------------------------------------------------------ #
    async def add_private_note(self, lead: LeadProfile, content: str) -> None:
        conv = await self.ensure_conversation(lead)
        await self._request(
            "POST",
            self._p(f"/conversations/{conv}/messages"),
            lead=lead,
            json={"content": content, "message_type": "outgoing", "private": True},
        )

    async def _labels(self, lead: LeadProfile) -> tuple[str, list[str]]:
        conv = await self.ensure_conversation(lead)
        current = _payload(await self._request("GET", self._p(f"/conversations/{conv}/labels"), lead=lead))
        return conv, [str(x) for x in current] if isinstance(current, list) else []

    async def add_tags(self, lead: LeadProfile, tags: list[str]) -> list[str]:
        conv, current = await self._labels(lead)
        merged = list(dict.fromkeys([*current, *self._clean_tags(tags)]))
        if merged != current:
            await self._request("POST", self._p(f"/conversations/{conv}/labels"), lead=lead, json={"labels": merged})
        for t in merged:
            lead.add_tag(t)
        return merged

    async def remove_tags(self, lead: LeadProfile, tags: list[str]) -> None:
        conv, current = await self._labels(lead)
        drop = set(self._clean_tags(tags))
        remaining = [t for t in current if t not in drop]
        if remaining != current:
            await self._request("POST", self._p(f"/conversations/{conv}/labels"), lead=lead, json={"labels": remaining})
        for t in drop:
            lead.remove_tag(t)

    # ------------------------------------------------------------------ #
    # Humano & handoff
    # ------------------------------------------------------------------ #
    async def is_human_active(self, lead: LeadProfile) -> bool:
        conv = await self.ensure_conversation(lead)
        data = await self._request("GET", self._p(f"/conversations/{conv}"), lead=lead)
        if not isinstance(data, dict):
            return False
        if StandardTag.HUMAN_HANDOFF.value in (data.get("labels") or []):
            return True
        if self.assignee_means_human:
            meta_assignee = (data.get("meta") or {}).get("assignee") or {}
            top_assignee = data.get("assignee") if isinstance(data.get("assignee"), dict) else {}
            assignee_id = (
                meta_assignee.get("id")
                if isinstance(meta_assignee, dict) and meta_assignee.get("id") is not None
                else (
                    top_assignee.get("id")
                    if top_assignee.get("id") is not None
                    else data.get("assignee_id")
                )
            )
            if assignee_id is not None and str(assignee_id).isdigit() and int(assignee_id) not in self.bot_agent_ids:
                return True
        return False

    async def escalate_to_human(self, lead: LeadProfile, note: str) -> None:
        await super().escalate_to_human(lead, note)
        conv = await self.ensure_conversation(lead)
        await self._request("POST", self._p(f"/conversations/{conv}/toggle_status"), lead=lead, json={"status": "open"})
        # A API aplica apenas UM dos campos por chamada: time primeiro, depois agente.
        if self.handoff_team_id:
            await self._request(
                "POST", self._p(f"/conversations/{conv}/assignments"), lead=lead, json={"team_id": self.handoff_team_id}
            )
        if self.handoff_assignee_id:
            await self._request(
                "POST",
                self._p(f"/conversations/{conv}/assignments"),
                lead=lead,
                json={"assignee_id": self.handoff_assignee_id},
            )

    # ------------------------------------------------------------------ #
    # AstraChat Kanban REST API v2.0.0 (100% opt-in por tenant)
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
        """Lista funis e etapas configurados na conta AstraChat (`GET /kanban/funnels`)."""
        resp = await self._request("GET", self._p("/kanban/funnels"))
        data = _kanban_data(resp)
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        if isinstance(data, dict) and isinstance(data.get("funnels"), list):
            return [item for item in data["funnels"] if isinstance(item, dict)]
        return []

    async def list_kanban_sequences(self) -> list[dict[str, Any]]:
        """Lista sequências de nutrição/automação da conta AstraChat (`GET /kanban/sequences`)."""
        resp = await self._request("GET", self._p("/kanban/sequences"))
        data = _kanban_data(resp)
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
        if isinstance(data, dict) and isinstance(data.get("sequences"), list):
            return [item for item in data["sequences"] if isinstance(item, dict)]
        return []

    async def get_card_for_conversation(self, conversation_id: str | int) -> dict[str, Any] | None:
        """Localiza o card vinculado a uma conversa (`GET /kanban/cards/for_conversation`)."""
        try:
            resp = await self._request(
                "GET",
                self._p("/kanban/cards/for_conversation"),
                params={"conversation_id": str(conversation_id)},
            )
        except CRMError as exc:
            if exc.context.get("status_code") == 404:
                return None
            raise
        if isinstance(resp, dict) and "data" in resp:
            return resp["data"] if isinstance(resp["data"], dict) else None
        if isinstance(resp, dict) and resp.get("id") is not None:
            return resp
        return None

    async def ensure_kanban_card(self, lead: LeadProfile, *, stage_key: str = "new_lead") -> str | None:
        """Localiza ou cria o card Kanban da conversa do lead (respeitando `kanban_enabled` e Sandbox)."""
        if not self._can_write_kanban(lead):
            return None
        cached_id = (lead.attributes.get("crm_kanban_card_id") or "").strip()
        if cached_id:
            return cached_id

        try:
            conv_id = await self.ensure_conversation(lead)
            existing = await self.get_card_for_conversation(conv_id)
            if existing and existing.get("id") is not None:
                card_id = str(existing["id"])
                lead.attributes["crm_kanban_card_id"] = card_id
                existing_stage = existing.get("stage_id")
                if existing_stage is not None:
                    for k, sid in self.kanban_stage_map.items():
                        if int(sid) == int(existing_stage):
                            lead.attributes["_crm_kanban_stage_key"] = k
                            break
                return card_id

            target_stage_id = (
                self.kanban_stage_map.get(stage_key)
                or self.kanban_stage_map.get("new_lead")
                or next(iter(self.kanban_stage_map.values()), None)
            )
            if target_stage_id is None:
                return None

            contact_id = await self.ensure_contact(lead)
            body: dict[str, Any] = {
                "stage_id": int(target_stage_id),
                "conversation_id": int(conv_id) if str(conv_id).isdigit() else conv_id,
                "contact_id": int(contact_id) if str(contact_id).isdigit() else contact_id,
            }
            if lead.name:
                body["custom_name"] = lead.name

            created = _kanban_data(await self._request("POST", self._p("/kanban/cards"), lead=lead, json=body))
            card_obj = created if isinstance(created, dict) else {}
            if card_obj.get("id") is None:
                return None
            card_id = str(card_obj["id"])
            lead.attributes["crm_kanban_card_id"] = card_id
            if self.kanban_stage_map.get(stage_key) == target_stage_id:
                lead.attributes["_crm_kanban_stage_key"] = stage_key
            if lead.name:
                lead.attributes["_crm_kanban_card_name"] = lead.name
            return card_id
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "AstraChat Kanban ensure_kanban_card falhou (%s) %s",
                type(exc).__name__,
                lead.log_context(),
            )
            return None

    async def sync_lead_kanban_stage(
        self,
        lead: LeadProfile,
        stage_key: str,
        *,
        lead_status: str | None = None,
        close_reason: str | None = None,
    ) -> bool:
        """Move o card do lead para `stage_key` (se mapeado) e sincroniza `custom_name` / `lead_status`."""
        if not self._can_write_kanban(lead):
            return False
        target_stage_id = self.kanban_stage_map.get(stage_key)
        if target_stage_id is None:
            return False

        try:
            card_id = await self.ensure_kanban_card(lead, stage_key=stage_key)
            if not card_id:
                return False

            if lead.attributes.get("_crm_kanban_stage_key") != stage_key:
                await self._request(
                    "PATCH",
                    self._p(f"/kanban/cards/{card_id}/move"),
                    lead=lead,
                    json={"stage_id": int(target_stage_id)},
                )
                lead.attributes["_crm_kanban_stage_key"] = stage_key

            patch: dict[str, Any] = {}
            if lead.name and lead.attributes.get("_crm_kanban_card_name") != lead.name:
                patch["custom_name"] = lead.name
            if lead_status in ("open", "won", "lost") and lead.attributes.get("_crm_kanban_lead_status") != lead_status:
                patch["lead_status"] = lead_status
            if close_reason and lead.attributes.get("_crm_kanban_close_reason") != close_reason:
                patch["close_reason"] = close_reason[:240]

            if patch:
                await self._request(
                    "PATCH",
                    self._p(f"/kanban/cards/{card_id}"),
                    lead=lead,
                    json=patch,
                )
                if "custom_name" in patch:
                    lead.attributes["_crm_kanban_card_name"] = str(patch["custom_name"])
                if "lead_status" in patch:
                    lead.attributes["_crm_kanban_lead_status"] = str(patch["lead_status"])
                if "close_reason" in patch:
                    lead.attributes["_crm_kanban_close_reason"] = str(patch["close_reason"])
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "AstraChat Kanban sync_lead_kanban_stage(%s) falhou (%s) %s",
                stage_key,
                type(exc).__name__,
                lead.log_context(),
            )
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
        """Anexa ou substitui o item de interesse (com valor em centavos) no card Kanban.

        Se o lead escolher outro produto/serviço com certeza, edita (`PATCH`) ou apaga (`DELETE`)
        o item anterior antes de inserir o novo, evitando soma duplicada de itens antigos no card.
        """
        if not self._can_write_kanban(lead) or not self.sync_items_to_card:
            return
        clean_title = (title or "").strip()[:160]
        if not clean_title or int(value_cents) < 0:
            return
        norm_title = re.sub(r"\s+", " ", clean_title.lower())
        qty = max(1, int(quantity))
        val_int = int(value_cents)

        prev_active: dict[str, Any] = {}
        try:
            raw_act = lead.attributes.get("_crm_kanban_active_item")
            if raw_act:
                parsed = json.loads(raw_act)
                if isinstance(parsed, dict):
                    prev_active = parsed
        except Exception:  # noqa: BLE001
            prev_active = {}

        if prev_active.get("norm") == norm_title and int(prev_active.get("value_cents") or -1) == val_int:
            return

        try:
            raw_items = lead.attributes.get("_crm_kanban_items")
            existing_items: list[str] = json.loads(raw_items) if raw_items else []
            if not isinstance(existing_items, list):
                existing_items = []
        except Exception:  # noqa: BLE001
            existing_items = []
        if not replace_existing and norm_title in existing_items:
            return

        try:
            card_id = await self.ensure_kanban_card(lead, stage_key="qualifying")
            if not card_id:
                return

            payload = {"title": clean_title, "value": val_int, "quantity": qty}
            prev_item_id = str(prev_active.get("id") or "").strip()

            # Se havia outro produto/serviço ativo mas o ID não estava em cache, tenta localizar no card
            if replace_existing and prev_active and not prev_item_id and lead.crm_conversation_id:
                try:
                    card_obj = await self.get_card_for_conversation(lead.crm_conversation_id)
                    card_items = (card_obj or {}).get("items") or []
                    for ci in card_items if isinstance(card_items, list) else []:
                        if isinstance(ci, dict) and ci.get("id") is not None:
                            ci_norm = re.sub(r"\s+", " ", str(ci.get("title") or "").strip().lower())
                            if ci_norm == prev_active.get("norm"):
                                prev_item_id = str(ci["id"])
                                break
                except Exception:  # noqa: BLE001
                    prev_item_id = ""

            new_item_id = ""
            updated_in_place = False
            if replace_existing and prev_item_id:
                try:
                    patched = _kanban_data(
                        await self._request(
                            "PATCH",
                            self._p(f"/kanban/cards/{card_id}/items/{prev_item_id}"),
                            lead=lead,
                            json=payload,
                        )
                    )
                    if isinstance(patched, dict) and patched.get("id") is not None:
                        new_item_id = str(patched["id"])
                    else:
                        new_item_id = prev_item_id
                    updated_in_place = True
                except CRMError:
                    # Endpoint sem PATCH -> apaga item anterior e cria o novo logo abaixo
                    try:
                        await self._request(
                            "DELETE",
                            self._p(f"/kanban/cards/{card_id}/items/{prev_item_id}"),
                            lead=lead,
                        )
                    except CRMError:
                        pass

            if not updated_in_place:
                created = _kanban_data(
                    await self._request(
                        "POST",
                        self._p(f"/kanban/cards/{card_id}/items"),
                        lead=lead,
                        json=payload,
                    )
                )
                if isinstance(created, dict) and created.get("id") is not None:
                    new_item_id = str(created["id"])

            lead.attributes["_crm_kanban_active_item"] = json.dumps(
                {"id": new_item_id, "title": clean_title, "norm": norm_title, "value_cents": val_int},
                ensure_ascii=False,
            )
            if norm_title not in existing_items:
                existing_items.append(norm_title)
            lead.attributes["_crm_kanban_items"] = json.dumps(existing_items[-30:], ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "AstraChat Kanban add_card_item falhou (%s) %s",
                type(exc).__name__,
                lead.log_context(),
            )

    async def create_card_task(
        self,
        lead: LeadProfile,
        *,
        title: str,
        description: str = "",
    ) -> None:
        """Cria tarefa para o vendedor/closer humano no card Kanban."""
        if not self._can_write_kanban(lead) or not self.create_closer_task_on_handoff:
            return
        clean_title = (title or "Follow-up comercial").strip()[:160]
        clean_desc = (description or "").strip()[:1000]
        try:
            card_id = await self.ensure_kanban_card(lead, stage_key="hot_closer")
            if not card_id:
                return
            await self._request(
                "POST",
                self._p(f"/kanban/cards/{card_id}/tasks"),
                lead=lead,
                json={"title": clean_title, "description": clean_desc},
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "AstraChat Kanban create_card_task falhou (%s) %s",
                type(exc).__name__,
                lead.log_context(),
            )

    async def enroll_in_sequence(self, lead: LeadProfile, sequence_id: int) -> None:
        """Inscreve o card do lead em uma sequência de nutrição AstraChat (com deduplicação)."""
        if not self._can_write_kanban(lead) or int(sequence_id) < 1:
            return
        seq_int = int(sequence_id)
        try:
            raw_seqs = lead.attributes.get("_crm_kanban_sequences")
            enrolled: list[int] = [int(x) for x in (json.loads(raw_seqs) if raw_seqs else [])]
        except Exception:  # noqa: BLE001
            enrolled = []
        if seq_int in enrolled:
            return

        try:
            card_id = await self.ensure_kanban_card(lead, stage_key="nurturing")
            if not card_id:
                return
            await self._request(
                "POST",
                self._p(f"/kanban/sequences/{seq_int}/enroll"),
                lead=lead,
                json={"card_id": int(card_id) if str(card_id).isdigit() else card_id},
            )
            enrolled.append(seq_int)
            lead.attributes["_crm_kanban_sequences"] = json.dumps(enrolled[-20:])
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "AstraChat Kanban enroll_in_sequence(%s) falhou (%s) %s",
                seq_int,
                type(exc).__name__,
                lead.log_context(),
            )
