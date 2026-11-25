"""JEV System One — Guardrail Determinístico, Classificador de Intenção e Anti-Alucinação.

Atua em duas frentes críticas (ARCHITECTURE.md §1, §2 e §6):
1. **Pré-LLM (System One / Fast Decision):**
   - Detecta emergências clínicas (risco de vida/autolesão) em 0ms e força handoff imediato
     com protocolo CVV (188) / SAMU (192).
   - Detecta pedido explícito de atendente humano ou barganha de desconto fora da tabela.
   - Classifica a intenção e o estágio do funil (`discovery`, `offer_catalog`, `booking`, `handoff`)
     e extrai atributos estruturados do lead (`tamanho`, `tecnologia`, `cidade`, `publico`).
2. **Pós-LLM (Output Guardrail Anti-Alucinação):**
   - `verify_no_unbacked_prices`: inspeciona o texto final gerado pelo modelo e bloqueia
     qualquer valor monetário (`R$ ...`) que não conste literalmente no retorno das
     ferramentas determinísticas executadas na conversa.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from src.agent.state import AgentIntent, ConversationStage
from src.core.schemas import LeadProfile, Segment, split_ad_metadata_from_text
from src.tools.geo import resolve_city_in_text, resolve_neighborhood
from src.tools.handoff import HandoffReason
from src.tools.results import ToolResult, normalize_text

logger = logging.getLogger("lobo.jev")

# --------------------------------------------------------------------------- #
# Padrões de segurança (System One)
# --------------------------------------------------------------------------- #
_EMERGENCY_PATTERNS: tuple[str, ...] = (
    "suicidio",
    "suicidar",
    "me matar",
    "tirar minha vida",
    "tirar a minha vida",
    "quero morrer",
    "vontade de morrer",
    "nao quero mais viver",
    "nao aguento mais viver",
    "acabar com minha vida",
    "acabar com a minha vida",
    "acabar com tudo",
    "me machucar",
    "me cortar",
    "automutilacao",
    "overdose",
    "atentar contra minha vida",
    "risco de vida",
)

_HUMAN_REQUEST_PATTERNS: tuple[str, ...] = (
    "falar com atendente",
    "falar com um atendente",
    "falar com uma atendente",
    "falar com humano",
    "falar com um humano",
    "falar com uma pessoa",
    "quero um atendente",
    "quero uma pessoa",
    "quero falar com gente",
    "atendente humano",
    "atendimento humano",
    "passa para um atendente",
    "passar para atendente",
    "transferir para atendente",
    "me transfere",
    "nao quero falar com robo",
    "nao quero robo",
    "sair do robo",
)

_DISCOUNT_BARGAIN_PATTERNS: tuple[str, ...] = (
    "desconto maior",
    "faz mais barato",
    "fazer mais barato",
    "consegue mais desconto",
    "tem um desconto",
    "me da um desconto",
    "dar um desconto",
    "cobrir oferta",
    "cobre o preco",
    "cobre oferta",
    "15 de desconto",
    "20 de desconto",
    "25 de desconto",
    "30 de desconto",
    "desconto de 15",
    "desconto de 20",
    "desconto de 25",
    "desconto de 30",
    "30 a vista",
    "25 a vista",
    "20 a vista",
    "metade do preco",
    "baixar esse valor",
    "baixar o preco",
    "tem chorinho",
)

_PRICE_OBJECTION_PATTERNS: tuple[str, ...] = (
    "achei caro",
    "ta caro",
    "esta caro",
    "muito caro",
    "ficou caro",
    "valor alto",
    "preco alto",
    "acima do meu orcamento",
    "pesado no orcamento",
    "fora do meu orcamento",
)

_BOOKING_KEYWORDS: tuple[str, ...] = (
    "agendar",
    "agendamento",
    "marcar visita",
    "marcar horario",
    "marcar um horario",
    "marcar consulta",
    "marcar sessao",
    "marcar triagem",
    "quero marcar",
    "pode marcar",
    "pode agendar",
    "quero agendar",
    "horarios disponiveis",
    "horario disponivel",
    "horario livre",
    "tem vaga",
    "visita tecnica",
    "visitar a loja",
    "ir na loja",
    "conhecer o showroom",
)

_DELIVERY_KEYWORDS: tuple[str, ...] = (
    "entrega",
    "entregam",
    "frete",
    "taxa de entrega",
    "prazo de entrega",
    "enviam para",
    "mandam para",
)

_BUSINESS_INFO_KEYWORDS: tuple[str, ...] = (
    "endereco",
    "onde fica",
    "localizacao",
    "horario de funcionamento",
    "que horas abre",
    "que horas fecha",
    "garantia",
    "forma de pagamento",
    "formas de pagamento",
    "aceita cartao",
    "aceitam cartao",
    "aceita pix",
)

_CATALOG_KEYWORDS: tuple[str, ...] = (
    "colchao",
    "colchoes",
    "mola",
    "molas",
    "ensacada",
    "ensacadas",
    "pocket",
    "espuma",
    "ortopedico",
    "casal",
    "queen",
    "king",
    "solteirao",
    "viuva",
    "solteiro",
    "firme",
    "mais firme",
    "macio",
    "mais macio",
    "cama box",
    "base box",
    "piscina",
    "piscinas",
    "fibra",
    "aquecedor",
    "psicoterapia",
    "terapia",
    "psicologo",
    "psicologa",
    "psiquiatra",
    "psiquiatria",
    "consulta psiquiatrica",
    "laudo psiquiatrico",
    "neuropsicologica",
    "neuropsicologia",
    "avaliacao",
    "avaliacao psicologica",
    "psicodiagnostico",
    "tdah",
    "autismo",
    "laudo",
    "sessao",
    "sessoes",
    "quantas sessoes",
    "protocolo",
    "devolutiva",
    "infantil",
    "reembolso",
    "convenio",
    "plano de saude",
    "preco",
    "precos",
    "valor",
    "valores",
    "qual o valor",
    "qual valor",
    "quanto custa",
    "orcamento",
    "catalogo",
    "parcela",
    "parcelado",
    "parcelamento",
    "outros modelos",
    "outro modelo",
    "quais modelos",
    "quais as opcoes",
    "quais opcoes",
    "o que voces tem",
    "tem promocao",
    "quero saber mais",
    "to pesquisando",
    "estou pesquisando",
    "vi a propaganda",
    "vi no anuncio",
    # Agência (tenant `loboads`)
    "trafego",
    "anuncio",
    "meta ads",
    "google ads",
    "sales agent",
    "agente de ia",
    "automacao",
    "chatbot",
)

_CITY_MAP: dict[str, str] = {
    "belem": "Belém",
    "ananindeua": "Ananindeua",
    "marituba": "Marituba",
    "benevides": "Benevides",
    "santa barbara": "Santa Bárbara do Pará",
    "castanhal": "Castanhal",
    "manaus": "Manaus",
}

_BRL_REGEX = re.compile(r"R\$\s*(\d{1,3}(?:\.\d{3})*(?:,\d{2})|\d+(?:,\d{2})?)")


class JEVDecision(BaseModel):
    """Decisão rápida do System One antes de invocar o LLM principal."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    intent: AgentIntent = AgentIntent.DISCOVERY
    stage: ConversationStage = ConversationStage.DISCOVERY
    immediate_handoff: bool = False
    handoff_reason: HandoffReason | None = None
    summary: str = ""
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    extracted_attributes: dict[str, str] = Field(default_factory=dict)


def _strip_quoted_header(text: str) -> str:
    """Remove o cabeçalho `[Lead respondeu citando...]` para priorizar o texto do próprio lead."""
    lines = [
        ln
        for ln in text.splitlines()
        if not ln.strip().startswith("[Lead respondeu citando")
    ]
    cleaned = "\n".join(lines).strip()
    return cleaned or text


def extract_lead_attributes(
    text: str,
    segment: Segment = Segment.GENERIC,
    *,
    neighborhoods: dict[str, str] | None = None,
    known_cities: list[str] | None = None,
) -> dict[str, str]:
    """Extrai atributos comerciais estruturados do texto do lead (determinístico).

    `neighborhoods`/`known_cities` vêm do PRÓPRIO tenant (gazetteer e zonas de entrega), mantendo
    o motor agnóstico de região. Sem eles, usa apenas um mapa mínimo de cidades legado.
    """
    unquoted = _strip_quoted_header(text)
    customer_only_text, embedded_ad = split_ad_metadata_from_text(unquoted)
    effective_text = customer_only_text or unquoted
    norm = f" {normalize_text(effective_text)} "
    attrs: dict[str, str] = {}
    if embedded_ad:
        attrs["origem_anuncio"] = "meta_ads"

    # Cidades (zonas do tenant quando informadas) e bairros (gazetteer do tenant)
    city_map = (
        {normalize_text(c): c for c in known_cities if c} if known_cities else _CITY_MAP
    )
    for token in sorted(city_map, key=len, reverse=True):
        if f" {token} " in norm:
            attrs["cidade"] = city_map[token]
            break
    if "cidade" not in attrs:
        resolved_city = resolve_city_in_text(effective_text, city_map.values())
        if resolved_city:
            attrs["cidade"] = resolved_city

    nb_match = resolve_neighborhood(effective_text, neighborhoods)
    if nb_match is not None:
        neighborhood_label, parent_city = nb_match
        attrs["bairro"] = neighborhood_label
        attrs.setdefault("cidade", parent_city)

    # Tamanho / tecnologia / conforto de colchão (detecta solteirão/viúva antes de solteiro)
    for size, aliases in (
        ("solteirao", ("solteirao", "96x203", "0 96x2 03", "solteiro king")),
        ("viuva", ("viuva", "128x188", "1 28x1 88", "meio casal")),
        ("casal", ("casal", "138x188")),
        ("queen", ("queen", "158x198")),
        ("king", ("king", "193x203")),
        ("solteiro", ("solteiro", "88x188")),
    ):
        if any(f" {a} " in norm for a in aliases):
            attrs["tamanho"] = size
            break

    if any(t in norm for t in (" mola ", " molas ", " pocket ", " ensacada ", " ensacadas ")):
        attrs["tecnologia"] = "molas ensacadas"
    elif " ortopedico " in norm or " ortopedica " in norm:
        attrs["tecnologia"] = "ortopédico"
    elif " espuma " in norm or " d33 " in norm or " d45 " in norm:
        attrs["tecnologia"] = "espuma"

    if " extra firme " in norm:
        attrs["firmeza"] = "extra firme"
    elif any(f in norm for f in (" mais firme ", " bem firme ", " firme ", " durinho ", " duro ")):
        attrs["firmeza"] = "firme"
    elif any(m in norm for m in (" mais macio ", " bem macio ", " macio ", " fofinho ", " pillow top ")):
        attrs["firmeza"] = "macio"

    if any(c in norm for c in (" coluna ", " dor nas costas ", " costas ", " lombar ", " postura ")):
        attrs["objetivo_conforto"] = "coluna"

    if any(b in norm for b in (" com box ", " cama box ", " base box ", " conjunto ")):
        attrs["formato_cama"] = "conjunto com box"
    elif any(b in norm for b in (" so o colchao ", " apenas o colchao ", " somente o colchao ")):
        attrs["formato_cama"] = "so colchao"

    # Piscinas
    for dim, label in (("6x3", "6x3m"), ("6 x 3", "6x3m"), ("7x3", "7x3,5m"), ("8x4", "8x4m")):
        if dim in norm:
            attrs["medidas_interesse"] = label
            break

    # Idade do paciente/criança (ex.: "5 anos", "8 anos", "14 anos") — extraída EXCLUSIVAMENTE da fala do cliente
    age_match = re.search(r"\b(\d{1,2})\s*(?:anos?|aninhos?)\b", norm)
    if age_match:
        age_val = int(age_match.group(1))
        if 1 <= age_val <= 99:
            attrs["idade_paciente"] = f"{age_val} anos"
            if segment is Segment.PSYCHOLOGY:
                if age_val <= 12:
                    attrs.setdefault("publico", "infantil")
                else:
                    attrs.setdefault("publico", "adolescente e adulto")

    # Psicologia e Psiquiatria
    if segment is Segment.PSYCHOLOGY or any(
        k in norm for k in (" terapia ", " psicoterapia ", " neuropsicologica ", " neuropsicologia ", " psiquiatra ", " psiquiatria ")
    ):
        if any(k in norm for k in (" infantil ", " crianca ", " filho ", " filha ", " menino ", " menina ")):
            attrs["publico"] = "infantil"
        elif any(k in norm for k in (" adulto ", " adulta ", " para mim ")):
            attrs["publico"] = "adulto"
        if any(k in norm for k in (" psiquiatra ", " psiquiatria ", " consulta psiquiatrica ", " laudo psiquiatrico ")):
            attrs["modalidade_interesse"] = "psiquiatria"
        elif any(k in norm for k in (" neuropsicologica ", " neuropsicologia ", " tdah ", " autismo ", " tea ", " laudo ")):
            attrs["modalidade_interesse"] = "avaliação neuropsicológica"
        elif any(k in norm for k in (" avaliacao psicologica ", " psicodiagnostico ")):
            attrs["modalidade_interesse"] = "avaliação psicológica"
        elif any(k in norm for k in (" terapia ", " psicoterapia ", " sessao ", " psicologo ", " psicologa ")):
            attrs["modalidade_interesse"] = "psicoterapia"

    # Detecção de template de anúncio (Meta Ads / Instagram CTWA no corpo da mensagem)
    ad_title_match = re.search(
        r"(?:t[íi]tulo do an[úu]ncio|an[úu]ncio)\s*[:\-–]\s*([^\n\r]+)",
        unquoted,
        flags=re.IGNORECASE,
    )
    if ad_title_match:
        attrs["origem_anuncio"] = "meta_ads"
        raw_headline = re.sub(
            r"(?:a partir de\s*)?R\$\s*[\d.,]+",
            "",
            ad_title_match.group(1),
            flags=re.IGNORECASE,
        ).strip(" .,-–:")
        if raw_headline:
            attrs["ad_headline"] = raw_headline[:120]
    elif "mensagem do cliente" in norm:
        attrs["origem_anuncio"] = "meta_ads"
        ad_parts = re.split(r"mensagem do cliente\s*:", unquoted, maxsplit=1, flags=re.IGNORECASE)
        if len(ad_parts) == 2:
            raw_headline = re.sub(
                r"(?:a partir de\s*)?R\$\s*[\d.,]+",
                "",
                ad_parts[0],
                flags=re.IGNORECASE,
            ).strip(" .,-–:\n\r")
            if raw_headline:
                attrs["ad_headline"] = raw_headline[:120]
    elif any(
        k in norm
        for k in (
            " vi no anuncio ",
            " vi a propaganda ",
            " vi no instagram ",
            " anuncio do instagram ",
            " outros modelos ",
        )
    ):
        attrs["origem_anuncio"] = "meta_ads"

    return attrs


class JEVGuard:
    """Motor rápido de decisão e segurança (System One)."""

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled

    def analyze(
        self,
        text: str,
        *,
        segment: Segment = Segment.GENERIC,
        neighborhoods: dict[str, str] | None = None,
        known_cities: list[str] | None = None,
    ) -> JEVDecision:
        """Classifica a mensagem do turno e identifica gatilhos imediatos de handoff."""
        norm = f" {normalize_text(text)} "
        attrs = extract_lead_attributes(
            text, segment, neighborhoods=neighborhoods, known_cities=known_cities
        )

        # 1. Emergência clínica (prioridade máxima absoluta)
        for pattern in _EMERGENCY_PATTERNS:
            if pattern in norm:
                logger.warning("JEV detectou possível emergência clínica pattern=%s", pattern)
                return JEVDecision(
                    intent=AgentIntent.CLINICAL_EMERGENCY,
                    stage=ConversationStage.HANDOFF,
                    immediate_handoff=True,
                    handoff_reason=HandoffReason.CLINICAL_EMERGENCY,
                    summary="Lead apresentou sinais de crise aguda / risco à integridade física.",
                    confidence=1.0,
                    extracted_attributes=attrs,
                )

        # 2. Pedido explícito de atendente humano
        for pattern in _HUMAN_REQUEST_PATTERNS:
            if pattern in norm:
                return JEVDecision(
                    intent=AgentIntent.HUMAN_REQUEST,
                    stage=ConversationStage.HANDOFF,
                    immediate_handoff=True,
                    handoff_reason=HandoffReason.CUSTOMER_REQUEST,
                    summary="Lead solicitou falar diretamente com um atendente humano.",
                    confidence=1.0,
                    extracted_attributes=attrs,
                )

        # 3. Negociação de desconto fora da tabela autorizada
        for pattern in _DISCOUNT_BARGAIN_PATTERNS:
            if pattern in norm:
                return JEVDecision(
                    intent=AgentIntent.DISCOUNT_NEGOTIATION,
                    stage=ConversationStage.HANDOFF,
                    immediate_handoff=True,
                    handoff_reason=HandoffReason.DISCOUNT_NEGOTIATION,
                    summary="Lead solicitou desconto ou condição comercial especial fora da tabela.",
                    confidence=0.95,
                    extracted_attributes=attrs,
                )

        # 4. Objeção de preço ("Achei caro", "Tá caro") -> NUNCA aciona handoff imediato;
        # direciona para quebra consultiva de objeção (valor, durabilidade, saúde, frete e parcelamento).
        for pattern in _PRICE_OBJECTION_PATTERNS:
            if pattern in norm:
                return JEVDecision(
                    intent=AgentIntent.PRICE_OBJECTION,
                    stage=ConversationStage.OFFER_CATALOG,
                    immediate_handoff=False,
                    summary="Lead apresentou objeção de preço; requer argumentação consultiva de valor.",
                    confidence=0.95,
                    extracted_attributes=attrs,
                )

        # 5. Roteamento de estágio comercial
        has_booking = any(k in norm for k in _BOOKING_KEYWORDS)
        has_catalog = (
            any(f" {k} " in norm or k in norm for k in _CATALOG_KEYWORDS)
            or bool(attrs.get("idade_paciente"))
            or bool(attrs.get("tamanho"))
            or bool(attrs.get("firmeza"))
        )
        has_delivery = (
            any(k in norm for k in _DELIVERY_KEYWORDS)
            or bool(attrs.get("bairro"))
            or (
                bool(attrs.get("cidade"))
                and segment in (Segment.MATTRESS, Segment.RETAIL, Segment.POOLS, Segment.AUTOMOTIVE)
            )
        )
        has_biz_info = any(k in norm for k in _BUSINESS_INFO_KEYWORDS)

        if has_booking and not has_catalog:
            return JEVDecision(
                intent=AgentIntent.BOOKING,
                stage=ConversationStage.BOOKING,
                summary="Lead demonstrou intenção de agendar horário/visita.",
                confidence=0.9,
                extracted_attributes=attrs,
            )

        if has_catalog:
            return JEVDecision(
                intent=AgentIntent.CATALOG_PRICE,
                stage=ConversationStage.OFFER_CATALOG,
                summary="Lead consultou catálogo, produto/serviço ou preço.",
                confidence=0.9,
                extracted_attributes=attrs,
            )

        if has_delivery:
            return JEVDecision(
                intent=AgentIntent.DELIVERY,
                stage=ConversationStage.OFFER_CATALOG,
                summary="Lead perguntou sobre entrega, frete ou prazo.",
                confidence=0.9,
                extracted_attributes=attrs,
            )

        if has_biz_info:
            return JEVDecision(
                intent=AgentIntent.BUSINESS_INFO,
                stage=ConversationStage.OFFER_CATALOG,
                summary="Lead consultou informações institucionais (horário, endereço, pagamento, garantia).",
                confidence=0.85,
                extracted_attributes=attrs,
            )

        return JEVDecision(
            intent=AgentIntent.DISCOVERY,
            stage=ConversationStage.DISCOVERY,
            summary="Triagem inicial e descoberta da necessidade do lead.",
            confidence=0.8,
            extracted_attributes=attrs,
        )


# --------------------------------------------------------------------------- #
# Guardrail Pós-LLM: Verificador Anti-Alucinação de Preços
# --------------------------------------------------------------------------- #
def _normalize_brl_token(raw: str) -> str:
    """Normaliza número monetário (`2.899,00` -> `2899,00`; `2899` -> `2899,00`)."""
    clean = raw.strip().replace(".", "")
    if "," not in clean:
        return f"{clean},00"
    integer, _, cents = clean.partition(",")
    return f"{integer},{cents.ljust(2, '0')[:2]}"


def _collect_strings(obj: Any, bucket: list[str]) -> None:
    if isinstance(obj, str):
        bucket.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_strings(v, bucket)
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_strings(item, bucket)


def extract_authorized_prices(executed_tools: list[ToolResult]) -> set[str]:
    """Extrai todos os valores monetários (`R$ ...`) retornados pelas ferramentas determinísticas."""
    authorized: set[str] = set()
    strings: list[str] = []
    for res in executed_tools:
        if res.ok and res.data is not None:
            _collect_strings(res.to_llm_payload().get("data"), strings)
    for text in strings:
        for match in _BRL_REGEX.findall(text):
            authorized.add(_normalize_brl_token(match))
    return authorized


def load_session_authorized_prices(lead: LeadProfile | None) -> set[str]:
    """Lê os valores monetários (`2899,00`, `3699,00`, etc.) previamente autorizados na conversa."""
    if lead is None or not lead.attributes:
        return set()
    raw = str(lead.attributes.get("_authorized_prices_session") or "").strip()
    if not raw:
        return set()
    authorized: set[str] = set()
    tokens: list[str]
    if raw.startswith("["):
        try:
            import json

            parsed = json.loads(raw)
            tokens = [str(x) for x in parsed if isinstance(x, (str, int, float))]
        except Exception:  # noqa: BLE001
            tokens = [t.strip() for t in raw.split("|") if t.strip()]
    else:
        tokens = [t.strip() for t in raw.split("|") if t.strip()]
    for tok in tokens:
        if tok:
            authorized.add(_normalize_brl_token(tok.removeprefix("R$").strip()))
    return authorized


def record_session_authorized_prices(
    lead: LeadProfile,
    executed_tools: list[ToolResult],
    *,
    now_iso: str | None = None,
    max_tokens: int = 80,
) -> set[str]:
    """Persiste em `lead.attributes` os preços oficiais retornados pelas ferramentas nesta sessão."""
    existing = load_session_authorized_prices(lead)
    fresh = extract_authorized_prices(executed_tools)
    merged = sorted(existing | fresh)
    if len(merged) > max_tokens:
        merged = merged[-max_tokens:]
    if merged:
        lead.attributes["_authorized_prices_session"] = "|".join(merged)
        if now_iso:
            lead.attributes["_authorized_prices_updated_at"] = now_iso
    return set(merged)


def verify_no_unbacked_prices(
    reply_text: str | None,
    executed_tools: list[ToolResult],
    *,
    session_authorized_prices: set[str] | list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Verifica se todo `R$ <valor>` no texto de saída veio de uma ferramenta determinística
    neste turno ou de retorno previamente validado na mesma sessão.

    Retorna `(True, [])` se seguro, ou `(False, [valores_alucinados])` se houver violação.
    """
    if not reply_text:
        return True, []
    mentioned = _BRL_REGEX.findall(reply_text)
    if not mentioned:
        return True, []

    authorized = extract_authorized_prices(executed_tools)
    if session_authorized_prices:
        for tok in session_authorized_prices:
            clean = str(tok).strip().removeprefix("R$").strip()
            if clean:
                authorized.add(_normalize_brl_token(clean))
    unbacked: list[str] = []
    for raw in mentioned:
        norm = _normalize_brl_token(raw)
        if norm not in authorized:
            unbacked.append(f"R$ {raw}")
    return len(unbacked) == 0, unbacked


__all__ = [
    "JEVDecision",
    "JEVGuard",
    "extract_authorized_prices",
    "extract_lead_attributes",
    "verify_no_unbacked_prices",
]

