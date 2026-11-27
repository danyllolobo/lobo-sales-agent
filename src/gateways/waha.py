"""Conector WAHA (WhatsApp HTTP API — self-hosted).

Referência: https://waha.devlike.pro
- Webhook: eventos `message` / `message.any` no formato `{event, session, payload, ...}`.
- Envio:   POST /api/sendText | sendImage | sendVoice | sendVideo | sendFile
- Presença: POST /api/startTyping | /api/stopTyping
- Leitura:  POST /api/sendSeen
- Auth:     header `X-Api-Key`
- HMAC:     header `X-Webhook-Hmac` (SHA-512 hex do corpo bruto)
"""

from __future__ import annotations

import base64
import json
import logging
from collections.abc import Mapping
from typing import Any, ClassVar
from urllib.parse import quote, unquote, urlsplit

from pydantic import ValidationError

from src.core.exceptions import GatewayError
from src.core.schemas import (
    GeoLocation,
    IncomingMessage,
    MediaAttachment,
    MessageType,
    OutgoingMessage,
    Provider,
    normalize_phone,
    utcnow,
)
from src.gateways.base import (
    ParsedWebhook,
    SendResult,
    WhatsAppGateway,
    dig,
    epoch_to_datetime,
    get_header,
    is_non_contact_jid,
    to_float,
)

logger = logging.getLogger("lobo.gateway.waha")

_SUPPORTED_EVENTS = frozenset({"message", "message.any"})

# `_data.type` do engine WEBJS → tipo neutro
_DATA_TYPE_MAP: dict[str, MessageType] = {
    "chat": MessageType.TEXT,
    "ptt": MessageType.AUDIO,
    "audio": MessageType.AUDIO,
    "image": MessageType.IMAGE,
    "video": MessageType.VIDEO,
    "document": MessageType.DOCUMENT,
    "sticker": MessageType.STICKER,
    "location": MessageType.LOCATION,
}

_SEND_MEDIA_ENDPOINT: dict[MessageType, str] = {
    MessageType.IMAGE: "/api/sendImage",
    MessageType.VIDEO: "/api/sendVideo",
    MessageType.AUDIO: "/api/sendVoice",
    MessageType.DOCUMENT: "/api/sendFile",
}

_CAPTION_TYPES = frozenset({MessageType.IMAGE, MessageType.VIDEO, MessageType.DOCUMENT})


class WahaGateway(WhatsAppGateway):
    provider: ClassVar[Provider] = Provider.WAHA

    # ------------------------------------------------------------------ #
    # Webhook → IncomingMessage
    # ------------------------------------------------------------------ #
    def parse_webhook(self, tenant_id: str, payload: Mapping[str, Any]) -> ParsedWebhook:
        result = ParsedWebhook()
        event = payload.get("event")
        if event not in _SUPPORTED_EVENTS:
            return result.ignore("event_not_supported", event)

        p = payload.get("payload")
        if not isinstance(p, Mapping) or not p.get("id"):
            return result.ignore("invalid_payload", event)
        msg_id = str(p["id"])
        data = p.get("_data") if isinstance(p.get("_data"), Mapping) else {}

        from_me = bool(p.get("fromMe"))
        chat_jid = str((p.get("to") if from_me else p.get("from")) or "")
        if not chat_jid or is_non_contact_jid(chat_jid):
            return result.ignore("not_a_contact", event, msg_id)

        contact_jid = chat_jid
        if chat_jid.endswith("@lid"):
            contact_jid = self._resolve_lid(data, from_me) or ""
            if not contact_jid:
                logger.warning("WAHA: contato @lid sem telefone resolvível (msg ignorada)")
                return result.ignore("lid_unresolved", event, msg_id)

        try:
            phone = normalize_phone(contact_jid)
        except ValueError:
            return result.ignore("invalid_contact", event, msg_id)

        msg_type, media, location = self._classify(p, data, msg_id)
        if msg_type is None:
            return result.ignore("unsupported_message", event, msg_id)

        body = (p.get("body") or "").strip() or None
        ad_metadata = self._extract_ad_metadata(p, data)
        quoted_id, quoted_text, quoted_type = self._extract_quoted(p, data)
        try:
            message = IncomingMessage(
                message_id=msg_id,
                tenant_id=tenant_id,
                provider=self.provider,
                session_id=str(payload.get("session") or self.default_session),
                contact_phone=phone,
                contact_name=None if from_me else self._contact_name(data),
                chat_id=chat_jid,
                type=msg_type,
                text=body if msg_type is MessageType.TEXT else None,
                media=media,
                location=location,
                quoted_message_id=quoted_id,
                quoted_text=quoted_text,
                quoted_type=quoted_type,
                ad_metadata=ad_metadata,
                ad_referral=dict(ad_metadata) if ad_metadata else None,
                from_me=from_me,
                timestamp=epoch_to_datetime(p.get("timestamp")) or utcnow(),
                raw_payload=dict(payload),
            )
        except ValidationError:
            return result.ignore("invalid_payload", event, msg_id)

        result.messages.append(message)
        return result

    @staticmethod
    def _extract_ad_metadata(p: Mapping[str, Any], data: Mapping[str, Any]) -> dict[str, Any]:
        """Extrai metadados de anúncios (CTWA / externalAdReply) de forma estritamente isolada do texto do cliente."""
        ctx = (
            dig(data, "message", "extendedTextMessage", "contextInfo")
            or dig(data, "contextInfo")
            or {}
        )
        ctx = ctx if isinstance(ctx, Mapping) else {}
        ext_ad = ctx.get("externalAdReply") if isinstance(ctx.get("externalAdReply"), Mapping) else {}
        referral = (
            p.get("referral")
            or data.get("referral")
            or data.get("ctwaContext")
            or p.get("ad_metadata")
            or {}
        )
        referral = referral if isinstance(referral, Mapping) else {}

        merged: dict[str, Any] = {}
        for src in (ext_ad, referral):
            if not src:
                continue
            for k, v in src.items():
                if v is not None and v != "":
                    merged[str(k)] = v
        if not merged:
            return {}

        ad_id = merged.get("ad_id") or merged.get("sourceId") or merged.get("adId")
        ad_title = merged.get("ad_title") or merged.get("title") or merged.get("headline")
        ad_body = merged.get("ad_body") or merged.get("body") or merged.get("description")
        ad_url = merged.get("ad_url") or merged.get("sourceUrl") or merged.get("mediaUrl")
        ctwa_clid = merged.get("ctwa_clid") or merged.get("ctwaClid")

        if ad_id:
            merged["ad_id"] = str(ad_id)
            merged.setdefault("sourceId", str(ad_id))
        if ad_title:
            merged["ad_title"] = str(ad_title)
        if ad_body:
            merged["ad_body"] = str(ad_body)
        if ad_url:
            merged["ad_url"] = str(ad_url)
        if ctwa_clid:
            merged["ctwa_clid"] = str(ctwa_clid)
            merged.setdefault("ctwaClid", str(ctwa_clid))
        return merged

    @staticmethod
    def _extract_quoted(p: Mapping[str, Any], data: Mapping[str, Any]) -> tuple[str | None, str | None, str | None]:
        """Extrai `(quoted_id, quoted_text, quoted_type)` da mensagem citada (texto, imagem, vídeo, áudio ou doc)."""
        reply_to = p.get("replyTo") if isinstance(p.get("replyTo"), Mapping) else {}
        reply_to_data = reply_to.get("_data") if isinstance(reply_to.get("_data"), Mapping) else {}
        quoted_msg = data.get("quotedMsg") if isinstance(data.get("quotedMsg"), Mapping) else {}
        ctx_candidates = (
            dig(data, "message", "extendedTextMessage", "contextInfo"),
            dig(data, "message", "imageMessage", "contextInfo"),
            dig(data, "message", "videoMessage", "contextInfo"),
            dig(data, "message", "audioMessage", "contextInfo"),
            dig(data, "message", "documentMessage", "contextInfo"),
            dig(data, "Message", "extendedTextMessage", "contextInfo"),
            dig(data, "Message", "ExtendedTextMessage", "ContextInfo"),
            dig(data, "contextInfo"),
        )
        ctx = next((c for c in ctx_candidates if isinstance(c, Mapping)), {})
        proto_quoted = (
            ctx.get("quotedMessage")
            if isinstance(ctx.get("quotedMessage"), Mapping)
            else (ctx.get("QuotedMessage") if isinstance(ctx.get("QuotedMessage"), Mapping) else {})
        )

        quoted_id_raw = (
            reply_to.get("id")
            or quoted_msg.get("id")
            or data.get("quotedStanzaID")
            or ctx.get("stanzaId")
            or ctx.get("stanzaID")
            or ctx.get("StanzaID")
        )
        if isinstance(quoted_id_raw, Mapping):
            quoted_id_raw = quoted_id_raw.get("_serialized") or quoted_id_raw.get("id")
        quoted_id = str(quoted_id_raw).strip() if quoted_id_raw else None

        candidates = (
            reply_to.get("body"),
            reply_to.get("text"),
            reply_to.get("caption"),
            reply_to_data.get("body"),
            reply_to_data.get("caption"),
            quoted_msg.get("body"),
            quoted_msg.get("caption"),
            quoted_msg.get("text"),
            quoted_msg.get("conversation"),
            proto_quoted.get("conversation"),
            proto_quoted.get("Conversation"),
            dig(proto_quoted, "extendedTextMessage", "text"),
            dig(proto_quoted, "ExtendedTextMessage", "Text"),
            dig(proto_quoted, "imageMessage", "caption"),
            dig(proto_quoted, "ImageMessage", "Caption"),
            dig(proto_quoted, "videoMessage", "caption"),
            dig(proto_quoted, "VideoMessage", "Caption"),
            dig(proto_quoted, "documentMessage", "caption"),
        )
        quoted_text = next(
            (str(c).strip() for c in candidates if isinstance(c, str) and c.strip()),
            None,
        )

        quoted_type: str | None = None
        raw_qtype = str(
            reply_to.get("type")
            or reply_to_data.get("type")
            or quoted_msg.get("type")
            or ""
        ).strip().lower()
        if raw_qtype in ("image", "photo"):
            quoted_type = "image"
        elif raw_qtype in ("video", "ptv"):
            quoted_type = "video"
        elif raw_qtype in ("audio", "ptt"):
            quoted_type = "audio"
        elif raw_qtype in ("document", "file"):
            quoted_type = "document"
        elif raw_qtype in ("chat", "text"):
            quoted_type = "text"

        if quoted_type is None:
            if proto_quoted.get("imageMessage") or proto_quoted.get("ImageMessage"):
                quoted_type = "image"
            elif proto_quoted.get("videoMessage") or proto_quoted.get("VideoMessage") or proto_quoted.get("ptvMessage"):
                quoted_type = "video"
            elif proto_quoted.get("audioMessage") or proto_quoted.get("AudioMessage"):
                quoted_type = "audio"
            elif proto_quoted.get("documentMessage") or proto_quoted.get("DocumentMessage"):
                quoted_type = "document"
            else:
                q_mime = str(
                    reply_to.get("mimetype")
                    or dig(reply_to, "media", "mimetype")
                    or reply_to_data.get("mimetype")
                    or quoted_msg.get("mimetype")
                    or ""
                ).lower()
                if q_mime.startswith("image/"):
                    quoted_type = "image"
                elif q_mime.startswith("video/"):
                    quoted_type = "video"
                elif q_mime.startswith("audio/"):
                    quoted_type = "audio"
                elif q_mime:
                    quoted_type = "document"
                elif quoted_text:
                    quoted_type = "text"

        return quoted_id, quoted_text, quoted_type

    @staticmethod
    def _resolve_lid(data: Mapping[str, Any], from_me: bool) -> str | None:
        """Tenta achar o telefone real de um chat `@lid` nos campos dos engines NOWEB/GOWS."""
        candidates = [
            dig(data, "key", "remoteJidAlt"),
            dig(data, "key", "senderPn"),
            dig(data, "Info", "RecipientAlt" if from_me else "SenderAlt"),
            dig(data, "Info", "ChatAlt"),
        ]
        for c in candidates:
            if isinstance(c, str) and c.endswith(("@s.whatsapp.net", "@c.us")):
                return c
        return None

    @staticmethod
    def _contact_name(data: Mapping[str, Any]) -> str | None:
        for value in (data.get("notifyName"), data.get("pushName"), dig(data, "Info", "PushName")):
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    @staticmethod
    def _classify(
        p: Mapping[str, Any], data: Mapping[str, Any], msg_id: str
    ) -> tuple[MessageType | None, MediaAttachment | None, GeoLocation | None]:
        location = p.get("location")
        if isinstance(location, Mapping) and location.get("latitude") is not None:
            try:
                return (
                    MessageType.LOCATION,
                    None,
                    GeoLocation(
                        latitude=float(location["latitude"]),
                        longitude=float(location["longitude"]),
                        name=location.get("name"),
                        address=location.get("description") or location.get("address"),
                    ),
                )
            except (KeyError, TypeError, ValueError, ValidationError):
                return None, None, None

        if p.get("hasMedia"):
            info = p.get("media") if isinstance(p.get("media"), Mapping) else {}
            mimetype = info.get("mimetype") or data.get("mimetype")
            data_type = _DATA_TYPE_MAP.get(str(data.get("type") or ""))
            if data_type in (None, MessageType.TEXT, MessageType.LOCATION):
                mt = (mimetype or "").lower()
                if mt.startswith("audio/"):
                    data_type = MessageType.AUDIO
                elif mt.startswith("image/"):
                    data_type = MessageType.STICKER if mt == "image/webp" else MessageType.IMAGE
                elif mt.startswith("video/"):
                    data_type = MessageType.VIDEO
                else:
                    data_type = MessageType.DOCUMENT
            caption = (p.get("body") or "").strip() or None
            raw_b64 = info.get("data_base64") or info.get("data")
            data_b64 = str(raw_b64).strip() if isinstance(raw_b64, str) and str(raw_b64).strip() else None
            media = MediaAttachment(
                url=info.get("url") or None,
                data_base64=data_b64,
                provider_media_id=msg_id,
                mimetype=mimetype,
                filename=info.get("filename") or data.get("filename"),
                caption=caption if data_type in _CAPTION_TYPES else None,
                duration_seconds=to_float(data.get("duration")),
            )
            return data_type, media, None

        if (p.get("body") or "").strip():
            return MessageType.TEXT, None, None
        return None, None, None  # reações, revogações, notificações de sistema...

    # ------------------------------------------------------------------ #
    # Assinatura
    # ------------------------------------------------------------------ #
    def verify_signature(self, body: bytes, headers: Mapping[str, str]) -> bool:
        return self._hmac_matches(self._webhook_secret, body, get_header(headers, "X-Webhook-Hmac"), "sha512")

    # ------------------------------------------------------------------ #
    # Saída
    # ------------------------------------------------------------------ #
    @staticmethod
    def chat_id_for(to: str) -> str:
        """Telefone puro → `<telefone>@c.us`; JIDs nativos são mantidos."""
        if "@" in to:
            return to.replace("@s.whatsapp.net", "@c.us")
        return f"{normalize_phone(to)}@c.us"

    def _auth_headers(self) -> dict[str, str]:
        return {"X-Api-Key": self._api_key} if self._api_key else {}

    async def set_typing(self, session_id: str, to: str, typing: bool = True) -> None:
        path = "/api/startTyping" if typing else "/api/stopTyping"
        await self._request(
            "POST", path, json={"session": session_id, "chatId": self.chat_id_for(to)}, log_contact=to
        )

    async def mark_seen(self, session_id: str, to: str, message_ids: list[str]) -> None:
        body: dict[str, Any] = {"session": session_id, "chatId": self.chat_id_for(to)}
        if message_ids:
            body["messageIds"] = message_ids
        await self._request("POST", "/api/sendSeen", json=body, log_contact=to)

    async def mark_played(self, session_id: str, to: str, message_ids: list[str]) -> None:
        """Microfone azul (ack=PLAYED): `POST /api/sendSeen` com `type: "played"` (engines GOWS/NOWEB).

        Versões/engines do WAHA sem suporte recusam o campo: cai para a leitura comum (blue ticks).
        """
        if not message_ids:
            await self.mark_seen(session_id, to, message_ids)
            return
        body: dict[str, Any] = {
            "session": session_id,
            "chatId": self.chat_id_for(to),
            "messageIds": message_ids,
            "type": "played",
        }
        try:
            await self._request("POST", "/api/sendSeen", json=body, log_contact=to)
        except GatewayError as exc:
            logger.info("WAHA sem suporte a recibo 'played' (%s); usando leitura comum", exc.message)
            await self.mark_seen(session_id, to, message_ids)

    async def react(self, session_id: str, chat_id: str, message_id: str, emoji: str) -> None:
        await self._request(
            "POST",
            "/api/sendReaction",
            json={"session": session_id, "chatId": self.chat_id_for(chat_id), "messageId": message_id, "text": emoji},
            log_contact=chat_id,
        )

    async def send_message(self, message: OutgoingMessage) -> SendResult:
        to = self.destination(message)
        body: dict[str, Any] = {"session": message.session_id, "chatId": self.chat_id_for(to)}
        if message.reply_to_message_id:
            body["reply_to"] = message.reply_to_message_id

        if message.type is MessageType.TEXT:
            path = "/api/sendText"
            body["text"] = message.text
        else:
            path = _SEND_MEDIA_ENDPOINT[message.type]
            media = message.media
            assert media is not None  # garantido pelo schema
            file: dict[str, Any] = {"mimetype": media.mimetype, "filename": media.filename}
            if media.url:
                file["url"] = media.url
            elif media.data_base64:
                file["data"] = media.data_base64
            else:
                raise GatewayError("WAHA: mídia de saída exige url ou base64")
            body["file"] = {k: v for k, v in file.items() if v is not None}
            if message.type in _CAPTION_TYPES and message.text:
                body["caption"] = message.text
            if message.type is MessageType.AUDIO:
                body["convert"] = True  # WAHA converte para OGG/Opus (nota de voz)

        resp = await self._request("POST", path, json=body, log_contact=to)
        return SendResult(provider=self.provider, message_id=self._extract_id(resp), raw=resp or {})

    @staticmethod
    def _extract_id(resp: Any) -> str | None:
        if not isinstance(resp, Mapping):
            return None
        mid = resp.get("id")
        if isinstance(mid, Mapping):  # WEBJS: {"_serialized": "...", "id": "..."}
            mid = mid.get("_serialized") or mid.get("id")
        if mid is None:
            mid = dig(resp, "key", "id")
        return str(mid) if mid else None

    @staticmethod
    def _is_safe_media_path(path: str) -> bool:
        """Valida caminhos de mídia para impedir Path Traversal (`..`) ou chamada de rotas administrativas."""
        if not path or not path.startswith("/"):
            return False
        decoded = unquote(path)
        if ".." in decoded or "\\" in decoded or "//" in decoded:
            return False
        return decoded.startswith("/api/files/") or (
            decoded.startswith("/api/") and ("/messages/" in decoded or "/files/" in decoded)
        )

    @staticmethod
    def _is_safe_storage_url(url: str) -> bool:
        """Valida URLs pré-assinadas de Object Storage (MinIO / S3 do WAHA) bloqueando SSRF e Path Traversal."""
        if not url or not isinstance(url, str):
            return False
        parts = urlsplit(url.strip())
        if parts.scheme.lower() not in ("https", "http") or not parts.hostname:
            return False
        host = parts.hostname.lower()
        if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1", "169.254.169.254") or host.startswith(
            ("127.", "169.254.")
        ):
            return False
        decoded_path = unquote(parts.path or "")
        if not decoded_path.startswith("/") or ".." in decoded_path or "\\" in decoded_path or "//" in decoded_path:
            return False
        if decoded_path.startswith("/api/"):
            return False
        query_lower = (parts.query or "").lower()
        has_presigned_sig = any(
            k in query_lower for k in ("x-amz-signature", "x-amz-algorithm", "x-amz-credential", "signature=", "token=")
        )
        has_media_path = decoded_path.startswith(("/waha/", "/files/", "/media/", "/storage/")) or decoded_path.lower().endswith(
            (".oga", ".ogg", ".opus", ".mp3", ".m4a", ".wav", ".aac", ".webm", ".mp4", ".jpg", ".jpeg", ".png", ".webp", ".pdf")
        )
        return has_presigned_sig or has_media_path

    async def download_media(self, message: IncomingMessage) -> bytes:
        media = message.media
        if media is None:
            raise GatewayError("WAHA: mensagem sem mídia", tenant_id=message.tenant_id)
        if media.data_base64:
            return base64.b64decode(media.data_base64.split(",", 1)[-1])

        raw_b64 = dig(message.raw_payload, "payload", "media", "data_base64") or dig(
            message.raw_payload, "payload", "media", "data"
        )
        if isinstance(raw_b64, str) and raw_b64.strip():
            return base64.b64decode(raw_b64.strip().split(",", 1)[-1])

        # Candidatos de download autenticados na base_url do WAHA ou S3/MinIO pré-assinado:
        # 1) media.url (reescrita para self.base_url se /api/files/, ou direta sem X-Api-Key se MinIO/S3)
        # 2) /api/files/{filename} (se filename estiver presente e sem traversal)
        # 3) /api/{session}/chats/{chatId}/messages/{messageId}/media
        # 4) /api/{session}/chats/{chatId}/messages/{messageId}?downloadMedia=true
        # 5) /api/{session}/chats/{chatId}/messages?limit=5&downloadMedia=true (fallback GOWS/@lid)
        candidates: list[tuple[str, str, bool]] = []
        seen_urls: set[str] = set()

        def _add(path_label: str, full_url: str, include_auth: bool = True) -> None:
            if full_url not in seen_urls:
                seen_urls.add(full_url)
                candidates.append((path_label, full_url, include_auth))

        raw_media_url = media.url or dig(message.raw_payload, "payload", "media", "url")
        if isinstance(raw_media_url, str) and raw_media_url.strip():
            clean_url = raw_media_url.strip()
            parts = urlsplit(clean_url)
            path_q = parts.path + (f"?{parts.query}" if parts.query else "")
            if self._is_safe_media_path(parts.path):
                _add(parts.path, f"{self.base_url}{path_q}", True)
            elif self._is_safe_storage_url(clean_url):
                _add(parts.path, clean_url, False)
            else:
                logger.warning("WAHA: caminho de mídia ignorado por segurança: %s", parts.path)

        if media.filename:
            clean_fn = media.filename.lstrip("/")
            if ".." not in unquote(clean_fn) and "\\" not in clean_fn:
                fn_path = f"/api/files/{quote(clean_fn, safe='/')}"
                if self._is_safe_media_path(fn_path):
                    _add(fn_path, f"{self.base_url}{fn_path}", True)

        session = quote(message.session_id or self.default_session, safe="")
        chat_candidates: list[str] = []
        for raw_chat in (message.chat_id, message.contact_phone):
            if raw_chat:
                cid = quote(self.chat_id_for(raw_chat), safe="@.")
                if cid not in chat_candidates:
                    chat_candidates.append(cid)

        target_msg_id = media.provider_media_id or message.message_id
        msg_id = quote(target_msg_id, safe="@._-") if target_msg_id else ""
        if msg_id:
            for chat_id in chat_candidates:
                msg_media_path = f"/api/{session}/chats/{chat_id}/messages/{msg_id}/media"
                _add(msg_media_path, f"{self.base_url}{msg_media_path}", True)
                msg_dl_path = f"/api/{session}/chats/{chat_id}/messages/{msg_id}"
                _add(msg_dl_path, f"{self.base_url}{msg_dl_path}?downloadMedia=true", True)
            for chat_id in chat_candidates:
                list_dl_path = f"/api/{session}/chats/{chat_id}/messages"
                _add(list_dl_path, f"{self.base_url}{list_dl_path}?limit=5&downloadMedia=true", True)

        if not candidates:
            raise GatewayError(
                "WAHA: mídia sem URL ou message_id para download",
                tenant_id=message.tenant_id,
            )

        last_err: GatewayError | None = None
        for path_label, full_url, include_auth in candidates:
            try:
                raw_bytes: bytes = await self._request(
                    "GET",
                    path_label,
                    absolute_url=full_url,
                    headers={"Accept": "*/*"},
                    expect_json=False,
                    include_auth=include_auth,
                    log_contact=message.contact_phone,
                )
                resolved = await self._unwrap_media_response(
                    raw_bytes,
                    target_message_id=target_msg_id,
                    log_contact=message.contact_phone,
                )
                if resolved:
                    return resolved
            except GatewayError as exc:
                last_err = exc
                logger.warning("WAHA: falha ao baixar mídia em %s (%s), tentando fallback", path_label, exc.message)

        if last_err is not None:
            raise last_err
        raise GatewayError("WAHA: não foi possível baixar a mídia", tenant_id=message.tenant_id)

    async def _unwrap_media_response(
        self,
        raw_bytes: bytes,
        *,
        target_message_id: str | None = None,
        log_contact: str | None,
    ) -> bytes:
        """Se o endpoint retornar JSON (dict ou lista de mensagens) com `media.data`/`media.url`, extrai os bytes."""
        stripped = raw_bytes.lstrip()
        if stripped.startswith((b"{", b"[")):
            try:
                parsed = json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                return raw_bytes

            obj: Mapping[str, Any] | None = None
            if isinstance(parsed, Mapping):
                obj = parsed
            elif isinstance(parsed, list):
                # Procura a mensagem pelo ID exato ou a mais recente com mídia
                for item in parsed:
                    if isinstance(item, Mapping) and target_message_id and str(item.get("id") or "") == target_message_id:
                        obj = item
                        break
                if obj is None:
                    for item in parsed:
                        if isinstance(item, Mapping) and (item.get("hasMedia") or isinstance(item.get("media"), Mapping)):
                            obj = item
                            break
                if obj is None:
                    return b""

            if isinstance(obj, Mapping):
                b64 = (
                    obj.get("data_base64")
                    or obj.get("data")
                    or dig(obj, "media", "data_base64")
                    or dig(obj, "media", "data")
                )
                if isinstance(b64, str) and b64.strip():
                    return base64.b64decode(b64.strip().split(",", 1)[-1])
                nested_url = obj.get("url") or dig(obj, "media", "url")
                if isinstance(nested_url, str) and nested_url.strip():
                    clean_nested = nested_url.strip()
                    parts = urlsplit(clean_nested)
                    if self._is_safe_media_path(parts.path):
                        path_q = parts.path + (f"?{parts.query}" if parts.query else "")
                        return await self._request(
                            "GET",
                            parts.path,
                            absolute_url=f"{self.base_url}{path_q}",
                            headers={"Accept": "*/*"},
                            expect_json=False,
                            include_auth=True,
                            log_contact=log_contact,
                        )
                    if self._is_safe_storage_url(clean_nested):
                        return await self._request(
                            "GET",
                            parts.path,
                            absolute_url=clean_nested,
                            headers={"Accept": "*/*"},
                            expect_json=False,
                            include_auth=False,
                            log_contact=log_contact,
                        )
                return b""
        return raw_bytes
