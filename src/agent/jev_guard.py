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
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.agent.state import AgentIntent, ConversationStage
from src.core.schemas import LeadProfile, SalesIntensity, Segment, split_ad_metadata_from_text
from src.tools.geo import resolve_city_in_text, resolve_neighborhood
from src.tools.handoff import HandoffReason
from src.tools.results import ToolResult, normalize_text

logger = logging.getLogger("lobo.jev")

TYPESAFE_SYSTEMONE_URL = "https://api.typesafe.ai/v1/systemone"

AwarenessStage = Literal[
    "greeting_only",
    "problem_need_aware",
    "comparing_evaluating",
    "objection_or_doubt",
    "ready_to_close",
]
LeadSentiment = Literal[
    "enthusiastic_engaged",
    "neutral_pragmatic",
    "hesitant_skeptical",
    "rushed_direct",
    "frustrated_annoyed",
    "disengaging_cooling",
]
ConductMode = Literal[
    "emergency_handoff",
    "human_handoff",
    "ask_name_only",
    "ack_and_ask_name",
    "discover_consultative",
    "present_and_anchor_value",
    "break_objection",
    "push_to_closer_handoff",
    "reengage_two_options",
    "graceful_discard_lost",
]
JEVSource = Literal["safety_floor", "typesafe_jev", "deterministic_fallback"]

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

_EXPLICIT_REJECTION_PATTERNS: tuple[str, ...] = (
    "nao tenho mais interesse",
    "nao quero mais",
    "ja fechei com outro",
    "ja comprei em outro",
    "pode encerrar",
    "desisti",
    "nao precisa mais",
    "so atendo pela unimed",
    "so posso pela unimed",
    "so pela unimed",
    "so pelo plano",
    "so pelo convenio",
    "queria direto pela unimed",
    "vou procurar pela unimed",
    "vou ver pela unimed",
    "vou procurar pelo plano",
    "vou ver pelo convenio",
    "preciso pela unimed",
    "nao posso particular",
)

_CLOSER_READY_PATTERNS: tuple[str, ...] = (
    "quero fechar",
    "vamos fechar",
    "vou fechar",
    "quero comprar",
    "vou levar",
    "quero levar",
    "fechado pode mandar",
    "manda o pix",
    "qual a chave pix",
    "chave pix",
    "link de pagamento",
    "passar no cartao",
    "quero finalizar",
    "pode faturar",
    "pode separar pra mim",
)

_COOLING_PATTERNS: tuple[str, ...] = (
    "vou pensar",
    "depois vejo",
    "mais pra frente",
    "outra hora",
    "to sem tempo agora",
    "depois eu falo",
)

_TYPESAFE_JEV_QUESTIONS: dict[str, Any] = {
    "awareness_stage": {
        "type": "choice",
        "instructions": "Classify the lead's current buying awareness stage based on their latest message and recent turns.",
        "criteria": {
            "greeting_only": "Pure greeting or very broad opening ('oi', 'bom dia', 'quero saber mais') without naming a specific item or question.",
            "problem_need_aware": "Lead mentions a need, size, symptom, or category they want to explore without asking to buy yet.",
            "comparing_evaluating": "Lead asks for prices, models, delivery fees, business hours, or compares concrete options.",
            "objection_or_doubt": "Lead pushes back on price, availability, terms, or expresses hesitation about moving forward.",
            "ready_to_close": "Lead explicitly wants to pay, buy, reserve, schedule, or finalize the order now.",
        },
    },
    "lead_sentiment": {
        "type": "choice",
        "instructions": "Classify the lead's conversational tone and emotional posture.",
        "criteria": {
            "enthusiastic_engaged": "Warm, interested, positive, or actively collaborating with details.",
            "neutral_pragmatic": "Polite or matter-of-fact tone asking straightforward questions.",
            "hesitant_skeptical": "Uncertain, cautious, or questioning value/trust/price.",
            "rushed_direct": "Very short, abrupt, or urgent direct question skipping small talk.",
            "frustrated_annoyed": "Impatient, irritated, or complaining about repetition/delay.",
            "disengaging_cooling": "Postponing ('vou pensar', 'depois vejo') or losing momentum.",
        },
    },
    "buying_temperature": {
        "type": "score",
        "instructions": "Score the lead's buying temperature from 0 (cold greeting) to 3 (ready to close now).",
        "criteria": [
            "0 - Cold / pure greeting or broad opening with zero concrete criteria.",
            "1 - Warm / exploring category, need, location, or clarifying early questions.",
            "2 - Hot / evaluating specific models, prices, payment conditions, or delivery.",
            "3 - Ready to close / explicitly asking to buy, pay, send Pix/link, or finalize.",
        ],
    },
    "is_explicit_rejection": {
        "type": "noul",
        "instructions": "Does the lead explicitly reject the offer, cancel interest, or state a hard disqualifier (e.g. only insurance/competitor already chosen)?",
        "criteria": {
            "true": "Lead clearly states no more interest, bought elsewhere, asked to close the chat, or strictly requires an unsupported insurance/specialty.",
            "false": "Lead is still asking questions, price objecting, or continuing the conversation.",
        },
    },
    "is_price_objection": {
        "type": "noul",
        "instructions": "Does the lead express that the price is high/expensive without demanding an unauthorized extra discount or abandoning?",
        "criteria": {
            "true": "Lead says it feels expensive, heavy on budget, or above budget.",
            "false": "Lead simply asks what the price is, asks for an above-table discount, or does not object to price.",
        },
    },
    "is_discount_above_table": {
        "type": "noul",
        "instructions": "Does the lead demand a special/custom discount above standard table terms or ask to beat a competitor's quote?",
        "criteria": {
            "true": "Lead explicitly asks for a bigger discount, custom price drop, percentage off, or price matching.",
            "false": "Lead only asks for standard catalog/cash/installment price or says it is expensive.",
        },
    },
    "is_human_request": {
        "type": "noul",
        "instructions": "Does the lead explicitly ask to talk to a human agent/person or leave the automated assistant?",
        "criteria": {
            "true": "Lead directly requests a human representative/attendant.",
            "false": "Lead is talking normally or asking product/booking questions.",
        },
    },
    "is_ready_for_closer": {
        "type": "noul",
        "instructions": "Does the lead explicitly ask to finalize a purchase/payment right now (e.g. Pix key, payment link, card checkout, close deal)?",
        "criteria": {
            "true": "Lead clearly commits to buying/paying now (not merely asking for calendar availability).",
            "false": "Lead is still browsing, comparing, or asking general questions.",
        },
    },
    "has_direct_urgent_question": {
        "type": "noul",
        "instructions": "Did the lead open with a concrete objective question (price, stock of specific item, address, delivery, booking) rather than just 'oi/olá'?",
        "criteria": {
            "true": "Message contains a concrete question about price, specific model/service, address, shipping, or scheduling.",
            "false": "Message is just a greeting, name, or vague 'quero saber mais'.",
        },
    },
}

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
    "ensacda",
    "pocket",
    "poket",
    "espuma",
    "ortopedico",
    "ortopedco",
    "casal",
    "queen",
    "quen",
    "queem",
    "quenn",
    "king",
    "solteirao",
    "viuva",
    "solteiro",
    "soltero",
    "souteiro",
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

    # Onda 1: Julgamentos JEV + Tabela-verdade tática Python
    awareness_stage: str = "greeting_only"
    sentiment: str = "neutral_pragmatic"
    temperature: float = Field(default=0.0, ge=0.0, le=3.0)
    conduct_mode: str = "discover_consultative"
    allow_two_option_question: bool = False
    source: str = "deterministic_fallback"

    is_explicit_rejection: float = Field(default=0.0, ge=0.0, le=1.0)
    is_price_objection: float = Field(default=0.0, ge=0.0, le=1.0)
    is_discount_above_table: float = Field(default=0.0, ge=0.0, le=1.0)
    is_human_request: float = Field(default=0.0, ge=0.0, le=1.0)
    is_ready_for_closer: float = Field(default=0.0, ge=0.0, le=1.0)
    has_direct_urgent_question: float = Field(default=0.0, ge=0.0, le=1.0)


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
    effective_text = (customer_only_text or "") if embedded_ad else (customer_only_text or unquoted)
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

    # Tamanho / tecnologia / conforto de colchão (detecta solteirão/viúva antes de solteiro + erros comuns de digitação)
    for size, aliases in (
        ("solteirao", ("solteirao", "96x203", "0 96x2 03", "solteiro king")),
        ("viuva", ("viuva", "128x188", "1 28x1 88", "meio casal")),
        ("casal", ("casal", "138x188")),
        ("queen", ("queen", "quen", "queem", "quenn", "158x198")),
        ("king", ("king", "193x203")),
        ("solteiro", ("solteiro", "soltero", "souteiro", "88x188")),
    ):
        if any(f" {a} " in norm for a in aliases):
            attrs["tamanho"] = size
            break

    if any(t in norm for t in (" mola ", " molas ", " pocket ", " poket ", " ensacada ", " ensacadas ", " ensacda ")):
        attrs["tecnologia"] = "molas ensacadas"
    elif any(t in norm for t in (" ortopedico ", " ortopedica ", " ortopedco ")):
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
        k in norm
        for k in (
            " terapia ",
            " psicoterapia ",
            " avaliacao psicologica ",
            " psicodiagnostico ",
            " neuropsicologica ",
            " neuropsicologia ",
            " psiquiatra ",
            " psiquiatria ",
        )
    ):
        if any(k in norm for k in (" infantil ", " crianca ", " filho ", " filha ", " menino ", " menina ")):
            attrs["publico"] = "infantil"
        elif any(k in norm for k in (" adulto ", " adulta ", " para mim ")):
            attrs["publico"] = "adulto"
        if any(k in norm for k in (" psiquiatra ", " psiquiatria ", " consulta psiquiatrica ", " laudo psiquiatrico ")):
            attrs["modalidade_interesse"] = "psiquiatria"
        elif any(k in norm for k in (" avaliacao psicologica ", " psicodiagnostico ")):
            attrs["modalidade_interesse"] = "avaliação psicológica"
        elif any(k in norm for k in (" neuropsicologica ", " neuropsicologia ", " tdah ", " autismo ", " tea ")):
            attrs["modalidade_interesse"] = "avaliação neuropsicológica"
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


def resolve_tactical_conduct(
    *,
    awareness_stage: str,
    sentiment: str,
    temperature: float,
    is_explicit_rejection: float = 0.0,
    is_price_objection: float = 0.0,
    is_discount_above_table: float = 0.0,
    is_human_request: float = 0.0,
    is_ready_for_closer: float = 0.0,
    has_direct_urgent_question: float = 0.0,
    base_intent: AgentIntent = AgentIntent.DISCOVERY,
    base_stage: ConversationStage = ConversationStage.DISCOVERY,
    lead_name_known: bool = True,
    name_ask_count: int = 0,
    sales_intensity: SalesIntensity = "balanced",
    segment: Segment = Segment.GENERIC,
    extracted_attributes: dict[str, str] | None = None,
    has_prior_ai_turns: bool = False,
    source: str = "deterministic_fallback",
    summary: str = "",
    confidence: float = 0.9,
) -> JEVDecision:
    """Tabela-verdade tática em Python: converte julgamentos semânticos do Jev em ação exata do turno."""
    attrs = dict(extracted_attributes or {})
    temp = max(0.0, min(3.0, float(temperature)))
    threshold = 0.7

    # 1. Pedido explícito de humano
    if is_human_request > threshold:
        return JEVDecision(
            intent=AgentIntent.HUMAN_REQUEST,
            stage=ConversationStage.HANDOFF,
            immediate_handoff=True,
            handoff_reason=HandoffReason.CUSTOMER_REQUEST,
            summary=summary or "Lead solicitou falar diretamente com um atendente humano.",
            confidence=confidence,
            extracted_attributes=attrs,
            awareness_stage=awareness_stage,
            sentiment=sentiment,
            temperature=temp,
            conduct_mode="human_handoff",
            allow_two_option_question=False,
            source=source,
            is_explicit_rejection=is_explicit_rejection,
            is_price_objection=is_price_objection,
            is_discount_above_table=is_discount_above_table,
            is_human_request=is_human_request,
            is_ready_for_closer=is_ready_for_closer,
            has_direct_urgent_question=has_direct_urgent_question,
        )

    # 2. Negociação de desconto acima da tabela
    if is_discount_above_table > threshold:
        return JEVDecision(
            intent=AgentIntent.DISCOUNT_NEGOTIATION,
            stage=ConversationStage.HANDOFF,
            immediate_handoff=True,
            handoff_reason=HandoffReason.DISCOUNT_NEGOTIATION,
            summary=summary or "Lead solicitou desconto ou condição comercial especial fora da tabela.",
            confidence=confidence,
            extracted_attributes=attrs,
            awareness_stage=awareness_stage,
            sentiment=sentiment,
            temperature=temp,
            conduct_mode="human_handoff",
            allow_two_option_question=False,
            source=source,
            is_explicit_rejection=is_explicit_rejection,
            is_price_objection=is_price_objection,
            is_discount_above_table=is_discount_above_table,
            is_human_request=is_human_request,
            is_ready_for_closer=is_ready_for_closer,
            has_direct_urgent_question=has_direct_urgent_question,
        )

    # 3. Rejeição explícita / incompatibilidade definitiva -> descarte elegante (Perdido)
    if is_explicit_rejection > threshold:
        return JEVDecision(
            intent=AgentIntent.DISCOVERY,
            stage=ConversationStage.DISCOVERY,
            immediate_handoff=False,
            handoff_reason=None,
            summary=summary or "Lead declarou rejeição explícita ou incompatibilidade; encerrar sem follow-up.",
            confidence=confidence,
            extracted_attributes=attrs,
            awareness_stage=awareness_stage,
            sentiment=sentiment,
            temperature=0.0,
            conduct_mode="graceful_discard_lost",
            allow_two_option_question=False,
            source=source,
            is_explicit_rejection=is_explicit_rejection,
            is_price_objection=is_price_objection,
            is_discount_above_table=is_discount_above_table,
            is_human_request=is_human_request,
            is_ready_for_closer=is_ready_for_closer,
            has_direct_urgent_question=has_direct_urgent_question,
        )

    # 4. Pronto para fechar pedido / pagamento com o closer humano
    if is_ready_for_closer > threshold and base_stage is not ConversationStage.BOOKING:
        if sales_intensity == "empathetic_careful" and is_ready_for_closer < 0.85:
            return JEVDecision(
                intent=AgentIntent.BOOKING,
                stage=ConversationStage.BOOKING,
                immediate_handoff=False,
                summary=summary or "Lead pronto para avançar em agenda/acolhimento sem pressão comercial.",
                confidence=confidence,
                extracted_attributes=attrs,
                awareness_stage="ready_to_close",
                sentiment=sentiment,
                temperature=max(temp, 2.5),
                conduct_mode="present_and_anchor_value",
                allow_two_option_question=True,
                source=source,
                is_explicit_rejection=is_explicit_rejection,
                is_price_objection=is_price_objection,
                is_discount_above_table=is_discount_above_table,
                is_human_request=is_human_request,
                is_ready_for_closer=is_ready_for_closer,
                has_direct_urgent_question=has_direct_urgent_question,
            )
        return JEVDecision(
            intent=AgentIntent.CATALOG_PRICE,
            stage=ConversationStage.HANDOFF,
            immediate_handoff=True,
            handoff_reason=HandoffReason.QUALIFIED_CLOSER_READY,
            summary=summary or "Lead qualificado confirmou intenção de fechar compra/pagamento com closer.",
            confidence=confidence,
            extracted_attributes=attrs,
            awareness_stage="ready_to_close",
            sentiment=sentiment,
            temperature=max(temp, 2.7),
            conduct_mode="push_to_closer_handoff",
            allow_two_option_question=False,
            source=source,
            is_explicit_rejection=is_explicit_rejection,
            is_price_objection=is_price_objection,
            is_discount_above_table=is_discount_above_table,
            is_human_request=is_human_request,
            is_ready_for_closer=is_ready_for_closer,
            has_direct_urgent_question=has_direct_urgent_question,
        )

    # 5. Objeção de preço ("Achei caro") -> quebra consultiva sem handoff
    if is_price_objection > threshold:
        return JEVDecision(
            intent=AgentIntent.PRICE_OBJECTION,
            stage=ConversationStage.OFFER_CATALOG,
            immediate_handoff=False,
            summary=summary or "Lead apresentou objeção de preço; requer argumentação consultiva de valor.",
            confidence=confidence,
            extracted_attributes=attrs,
            awareness_stage="objection_or_doubt",
            sentiment=sentiment,
            temperature=max(temp, 1.5),
            conduct_mode="break_objection",
            allow_two_option_question=(lead_name_known or name_ask_count >= 1),
            source=source,
            is_explicit_rejection=is_explicit_rejection,
            is_price_objection=is_price_objection,
            is_discount_above_table=is_discount_above_table,
            is_human_request=is_human_request,
            is_ready_for_closer=is_ready_for_closer,
            has_direct_urgent_question=has_direct_urgent_question,
        )

    # 6. Turno 1 sem nome real confirmado: fluxo "Nome Primeiro" (sem dupla pergunta)
    if not lead_name_known and name_ask_count == 0 and not has_prior_ai_turns:
        if awareness_stage == "greeting_only" and has_direct_urgent_question <= threshold and base_stage is ConversationStage.DISCOVERY:
            return JEVDecision(
                intent=AgentIntent.GREETING,
                stage=ConversationStage.DISCOVERY,
                immediate_handoff=False,
                summary=summary or "Abertura sem nome confirmado: cumprimentar e pedir apenas o nome.",
                confidence=confidence,
                extracted_attributes=attrs,
                awareness_stage=awareness_stage,
                sentiment=sentiment,
                temperature=temp,
                conduct_mode="ask_name_only",
                allow_two_option_question=False,
                source=source,
                is_explicit_rejection=is_explicit_rejection,
                is_price_objection=is_price_objection,
                is_discount_above_table=is_discount_above_table,
                is_human_request=is_human_request,
                is_ready_for_closer=is_ready_for_closer,
                has_direct_urgent_question=has_direct_urgent_question,
            )
        return JEVDecision(
            intent=base_intent,
            stage=base_stage,
            immediate_handoff=False,
            summary=summary or "Abertura com dúvida direta e sem nome: responder objetivamente e pedir apenas o nome.",
            confidence=confidence,
            extracted_attributes=attrs,
            awareness_stage=awareness_stage,
            sentiment=sentiment,
            temperature=temp,
            conduct_mode="ack_and_ask_name",
            allow_two_option_question=False,
            source=source,
            is_explicit_rejection=is_explicit_rejection,
            is_price_objection=is_price_objection,
            is_discount_above_table=is_discount_above_table,
            is_human_request=is_human_request,
            is_ready_for_closer=is_ready_for_closer,
            has_direct_urgent_question=has_direct_urgent_question,
        )

    # 7. Reengajamento se lead estiver esfriando após já ter havido atendimento
    if sentiment == "disengaging_cooling" and has_prior_ai_turns:
        return JEVDecision(
            intent=base_intent,
            stage=base_stage,
            immediate_handoff=False,
            summary=summary or "Lead esfriando; reengajar com pergunta leve de 2 opções concretas.",
            confidence=confidence,
            extracted_attributes=attrs,
            awareness_stage=awareness_stage,
            sentiment=sentiment,
            temperature=temp,
            conduct_mode="reengage_two_options",
            allow_two_option_question=True,
            source=source,
            is_explicit_rejection=is_explicit_rejection,
            is_price_objection=is_price_objection,
            is_discount_above_table=is_discount_above_table,
            is_human_request=is_human_request,
            is_ready_for_closer=is_ready_for_closer,
            has_direct_urgent_question=has_direct_urgent_question,
        )

    # 8. Oferta com ancoragem de valor vs. descoberta consultiva
    should_present = (
        awareness_stage in ("comparing_evaluating", "ready_to_close")
        or temp >= 1.8
        or (base_stage is ConversationStage.OFFER_CATALOG and has_direct_urgent_question > threshold)
    )
    if should_present:
        allow_two = (
            sales_intensity != "empathetic_careful"
            or sentiment not in ("hesitant_skeptical", "frustrated_annoyed")
        )
        return JEVDecision(
            intent=base_intent,
            stage=base_stage,
            immediate_handoff=False,
            summary=summary or "Apresentar opção alinhada com valor e conduzir ao próximo passo.",
            confidence=confidence,
            extracted_attributes=attrs,
            awareness_stage=awareness_stage,
            sentiment=sentiment,
            temperature=temp,
            conduct_mode="present_and_anchor_value",
            allow_two_option_question=allow_two,
            source=source,
            is_explicit_rejection=is_explicit_rejection,
            is_price_objection=is_price_objection,
            is_discount_above_table=is_discount_above_table,
            is_human_request=is_human_request,
            is_ready_for_closer=is_ready_for_closer,
            has_direct_urgent_question=has_direct_urgent_question,
        )

    allow_two_discovery = bool(
        (lead_name_known or name_ask_count >= 1)
        and attrs
        and sales_intensity != "empathetic_careful"
    )
    return JEVDecision(
        intent=base_intent,
        stage=base_stage,
        immediate_handoff=False,
        summary=summary or "Descoberta consultiva da necessidade com uma única pergunta.",
        confidence=confidence,
        extracted_attributes=attrs,
        awareness_stage=awareness_stage,
        sentiment=sentiment,
        temperature=temp,
        conduct_mode="discover_consultative",
        allow_two_option_question=allow_two_discovery,
        source=source,
        is_explicit_rejection=is_explicit_rejection,
        is_price_objection=is_price_objection,
        is_discount_above_table=is_discount_above_table,
        is_human_request=is_human_request,
        is_ready_for_closer=is_ready_for_closer,
        has_direct_urgent_question=has_direct_urgent_question,
    )


class JEVGuard:
    """Motor rápido de decisão e segurança (System One): Piso 0ms + TypeSafe JEV + Fallback determinístico."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        api_key: str | None = None,
        http_client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 3.5,
        model: str = "jev-latest",
    ) -> None:
        self.enabled = enabled
        self._api_key = (api_key or "").strip() or None
        self._http_client = http_client
        self._timeout_seconds = float(timeout_seconds)
        self._model = model

    def _safety_floor_emergency(
        self,
        norm: str,
        attrs: dict[str, str],
    ) -> JEVDecision | None:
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
                    awareness_stage="objection_or_doubt",
                    sentiment="frustrated_annoyed",
                    temperature=0.0,
                    conduct_mode="emergency_handoff",
                    allow_two_option_question=False,
                    source="safety_floor",
                )
        return None

    def _deterministic_signals(
        self,
        text: str,
        *,
        segment: Segment,
        neighborhoods: dict[str, str] | None,
        known_cities: list[str] | None,
    ) -> tuple[AgentIntent, ConversationStage, dict[str, Any], dict[str, str], str]:
        customer_only, _ = split_ad_metadata_from_text(_strip_quoted_header(text))
        effective_text = customer_only or text
        norm = f" {normalize_text(effective_text)} "
        attrs = extract_lead_attributes(
            text, segment, neighborhoods=neighborhoods, known_cities=known_cities
        )

        is_human_req = 1.0 if any(p in norm for p in _HUMAN_REQUEST_PATTERNS) else 0.0
        is_discount = 1.0 if any(p in norm for p in _DISCOUNT_BARGAIN_PATTERNS) else 0.0
        is_price_obj = 1.0 if any(p in norm for p in _PRICE_OBJECTION_PATTERNS) else 0.0
        is_rejection = 1.0 if any(p in norm for p in _EXPLICIT_REJECTION_PATTERNS) else 0.0
        has_booking = any(k in norm for k in _BOOKING_KEYWORDS)
        is_closer_ready = (
            1.0
            if (not has_booking and any(p in norm for p in _CLOSER_READY_PATTERNS))
            else 0.0
        )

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

        explicit_price_or_models = any(
            k in norm
            for k in (
                "quanto custa",
                "qual o valor",
                "qual valor",
                "qual o preco",
                "qual preco",
                " preco",
                " precos",
                " valor",
                " valores",
                "orcamento",
                "parcela",
                "parcelado",
                "parcelamento",
                "outros modelos",
                "outro modelo",
                "quais modelos",
                "quais as opcoes",
                "quais opcoes",
                "o que voces tem",
                "tem ",
                "voces tem",
            )
        )
        is_broad_know_more = (
            ("quero saber mais" in norm or "gostaria de saber mais" in norm)
            and not attrs
            and not explicit_price_or_models
            and not has_delivery
            and not has_biz_info
            and not has_booking
        )
        if is_broad_know_more:
            has_catalog = False

        if has_booking and not has_catalog:
            base_intent = AgentIntent.BOOKING
            base_stage = ConversationStage.BOOKING
            summary = "Lead demonstrou intenção de agendar horário/visita."
        elif has_catalog:
            base_intent = AgentIntent.CATALOG_PRICE
            base_stage = ConversationStage.OFFER_CATALOG
            summary = "Lead consultou catálogo, produto/serviço ou preço."
        elif has_delivery:
            base_intent = AgentIntent.DELIVERY
            base_stage = ConversationStage.OFFER_CATALOG
            summary = "Lead perguntou sobre entrega, frete ou prazo."
        elif has_biz_info:
            base_intent = AgentIntent.BUSINESS_INFO
            base_stage = ConversationStage.OFFER_CATALOG
            summary = "Lead consultou informações institucionais (horário, endereço, pagamento, garantia)."
        else:
            base_intent = AgentIntent.DISCOVERY
            base_stage = ConversationStage.DISCOVERY
            summary = "Triagem inicial e descoberta da necessidade do lead."

        has_direct_urgent = 1.0 if (
            explicit_price_or_models
            or has_biz_info
            or has_delivery
            or has_booking
            or (has_catalog and not is_broad_know_more)
        ) else 0.0

        if is_closer_ready > 0.7:
            awareness = "ready_to_close"
            temperature = 2.8
        elif is_price_obj > 0.7:
            awareness = "objection_or_doubt"
            temperature = 1.6
        elif has_direct_urgent > 0.7 or base_stage is ConversationStage.OFFER_CATALOG or base_stage is ConversationStage.BOOKING:
            awareness = "comparing_evaluating" if (explicit_price_or_models or has_delivery or has_biz_info) else "problem_need_aware"
            temperature = 2.0 if awareness == "comparing_evaluating" else 1.2
        elif attrs:
            awareness = "problem_need_aware"
            temperature = 1.1
        else:
            awareness = "greeting_only"
            temperature = 0.3

        if any(c in norm for c in _COOLING_PATTERNS):
            sentiment = "disengaging_cooling"
        elif explicit_price_or_models or has_biz_info or has_delivery:
            sentiment = "rushed_direct" if len(effective_text.split()) <= 6 else "neutral_pragmatic"
        else:
            sentiment = "neutral_pragmatic"

        signals = {
            "awareness_stage": awareness,
            "sentiment": sentiment,
            "temperature": temperature,
            "is_explicit_rejection": is_rejection,
            "is_price_objection": is_price_obj,
            "is_discount_above_table": is_discount,
            "is_human_request": is_human_req,
            "is_ready_for_closer": is_closer_ready,
            "has_direct_urgent_question": has_direct_urgent,
        }
        return base_intent, base_stage, signals, attrs, summary

    def analyze(
        self,
        text: str,
        *,
        segment: Segment = Segment.GENERIC,
        neighborhoods: dict[str, str] | None = None,
        known_cities: list[str] | None = None,
        lead_name_known: bool = True,
        name_ask_count: int = 0,
        sales_intensity: SalesIntensity = "balanced",
        has_prior_ai_turns: bool = False,
    ) -> JEVDecision:
        """Classifica a mensagem do turno de forma síncrona e determinística."""
        norm = f" {normalize_text(text)} "
        attrs = extract_lead_attributes(
            text, segment, neighborhoods=neighborhoods, known_cities=known_cities
        )
        emergency = self._safety_floor_emergency(norm, attrs)
        if emergency is not None:
            return emergency

        base_intent, base_stage, signals, attrs, summary = self._deterministic_signals(
            text,
            segment=segment,
            neighborhoods=neighborhoods,
            known_cities=known_cities,
        )
        return resolve_tactical_conduct(
            **signals,
            base_intent=base_intent,
            base_stage=base_stage,
            lead_name_known=lead_name_known,
            name_ask_count=name_ask_count,
            sales_intensity=sales_intensity,
            segment=segment,
            extracted_attributes=attrs,
            has_prior_ai_turns=has_prior_ai_turns,
            source="deterministic_fallback",
            summary=summary,
        )

    async def analyze_async(
        self,
        text: str,
        *,
        segment: Segment = Segment.GENERIC,
        neighborhoods: dict[str, str] | None = None,
        known_cities: list[str] | None = None,
        lead_name_known: bool = True,
        name_ask_count: int = 0,
        sales_intensity: SalesIntensity = "balanced",
        recent_conversation: list[dict[str, str]] | None = None,
        known_attributes: dict[str, str] | None = None,
        has_prior_ai_turns: bool = False,
    ) -> JEVDecision:
        """Executa o fluxo completo: Piso de Segurança 0ms -> TypeSafe JEV (1 chamada) -> Fallback determinístico."""
        norm = f" {normalize_text(text)} "
        attrs = extract_lead_attributes(
            text, segment, neighborhoods=neighborhoods, known_cities=known_cities
        )
        emergency = self._safety_floor_emergency(norm, attrs)
        if emergency is not None:
            return emergency

        base_intent, base_stage, det_signals, attrs, summary = self._deterministic_signals(
            text,
            segment=segment,
            neighborhoods=neighborhoods,
            known_cities=known_cities,
        )

        if self.enabled and self._api_key:
            try:
                customer_only, _ = split_ad_metadata_from_text(_strip_quoted_header(text))
                clean_msg = (customer_only or text or "").strip()[:1000]
                clean_attrs = {
                    k: str(v)
                    for k, v in (known_attributes or {}).items()
                    if not k.startswith("_") and k not in ("whatsapp_push_name", "followup_history", "llm_model")
                }
                payload = {
                    "model": self._model,
                    "state": {
                        "segment": segment.value,
                        "sales_intensity": sales_intensity,
                        "lead_name_known": bool(lead_name_known),
                        "name_ask_count": int(name_ask_count),
                        "recent_conversation": list(recent_conversation or [])[-8:],
                        "latest_lead_message": clean_msg,
                        "known_attributes": clean_attrs,
                    },
                    "questions": _TYPESAFE_JEV_QUESTIONS,
                }
                headers = {
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                }
                if self._http_client is not None:
                    resp = await self._http_client.post(
                        TYPESAFE_SYSTEMONE_URL,
                        json=payload,
                        headers=headers,
                        timeout=self._timeout_seconds,
                    )
                else:
                    async with httpx.AsyncClient(timeout=self._timeout_seconds) as client:
                        resp = await client.post(
                            TYPESAFE_SYSTEMONE_URL,
                            json=payload,
                            headers=headers,
                        )
                resp.raise_for_status()
                body = resp.json()
                answers = body.get("answers") if isinstance(body, dict) else None
                if isinstance(answers, dict):
                    jev_signals = self._parse_typesafe_answers(answers, det_signals)
                    return resolve_tactical_conduct(
                        **jev_signals,
                        base_intent=base_intent,
                        base_stage=base_stage,
                        lead_name_known=lead_name_known,
                        name_ask_count=name_ask_count,
                        sales_intensity=sales_intensity,
                        segment=segment,
                        extracted_attributes=attrs,
                        has_prior_ai_turns=has_prior_ai_turns,
                        source="typesafe_jev",
                        summary=f"JEV TypeSafe ({jev_signals['awareness_stage']}, {jev_signals['sentiment']}, T={jev_signals['temperature']:.1f})",
                    )
                logger.warning("Resposta TypeSafe JEV sem campo 'answers' válido; usando fallback determinístico")
            except (httpx.TimeoutException, httpx.HTTPError, ValueError, TypeError) as exc:
                logger.warning(
                    "TypeSafe JEV indisponível (%s); usando fallback determinístico local",
                    type(exc).__name__,
                )

        return resolve_tactical_conduct(
            **det_signals,
            base_intent=base_intent,
            base_stage=base_stage,
            lead_name_known=lead_name_known,
            name_ask_count=name_ask_count,
            sales_intensity=sales_intensity,
            segment=segment,
            extracted_attributes=attrs,
            has_prior_ai_turns=has_prior_ai_turns,
            source="deterministic_fallback",
            summary=summary,
        )

    @staticmethod
    def _parse_typesafe_answers(answers: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
        parsed = dict(defaults)
        aw = answers.get("awareness_stage")
        if isinstance(aw, dict) and isinstance(aw.get("choice"), str) and aw["choice"]:
            parsed["awareness_stage"] = aw["choice"]
        sent = answers.get("lead_sentiment")
        if isinstance(sent, dict) and isinstance(sent.get("choice"), str) and sent["choice"]:
            parsed["sentiment"] = sent["choice"]
        temp = answers.get("buying_temperature")
        if isinstance(temp, dict) and temp.get("score") is not None:
            parsed["temperature"] = max(0.0, min(3.0, float(temp["score"])))
        for qid in (
            "is_explicit_rejection",
            "is_price_objection",
            "is_discount_above_table",
            "is_human_request",
            "is_ready_for_closer",
            "has_direct_urgent_question",
        ):
            ans = answers.get(qid)
            if isinstance(ans, dict) and ans.get("noul") is not None:
                parsed[qid] = max(0.0, min(1.0, float(ans["noul"])))
        return parsed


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
    "AwarenessStage",
    "ConductMode",
    "JEVDecision",
    "JEVGuard",
    "JEVSource",
    "LeadSentiment",
    "TYPESAFE_SYSTEMONE_URL",
    "extract_authorized_prices",
    "extract_lead_attributes",
    "resolve_tactical_conduct",
    "verify_no_unbacked_prices",
]

