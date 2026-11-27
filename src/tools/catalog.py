"""Ferramentas determinísticas de catálogo, preço, entrega e informações do negócio.

Regra inviolável: o LLM NUNCA calcula nem "lembra" preço. Todo valor exibido ao
cliente sai daqui, já formatado (`R$ 2.899,00`) e com parcelamento calculado em
`Decimal`. Sem preço válido → `requires_human=True` + instrução de não informar valor.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Optional

from pydantic import BaseModel, Field

from src.core.schemas import Segment, TenantId, utcnow
from src.tools.geo import (
    GeoLookup,
    GeoResolution,
    extract_cep,
    extract_coordinates,
    resolve_city_in_text,
    resolve_neighborhood,
)
from src.tools.results import (
    CENT,
    NO_PRICE_INSTRUCTION,
    ToolResult,
    ToolStatus,
    format_brl,
    normalize_text,
    tool_guard,
)
from src.tools.tenant_data import (
    BusinessInfoType,
    CatalogConfig,
    CatalogItem,
    DeliveryConfig,
    DeliveryZone,
    ItemVariant,
    PriceInfo,
    ResolvedCardStyle,
    TenantDataStore,
    effective_card_style,
)

# Palavras sem valor de busca em PT-BR (após normalização/singularização)
_STOPWORDS = frozenset(
    "a o e de da do das dos em no na nos nas um uma uns umas com sem para pra por que qual quais "
    "quanto quanta custa custo preco valor tem ter queria quero gostaria ver saber voce voces "
    "me meu minha seu sua ola oi bom boa dia tarde noite favor modelo tipo algum alguma "
    "mais menos muito entao ai la aqui isso esse essa este esta vcs vc tb tambem".split()
)

_UFS = frozenset(
    "ac al ap am ba ce df es go ma mt ms mg pa pb pr pe pi rj rn rs ro rr sc sp se to".split()
)

_KNOWN_SIZES = frozenset({"solteiro", "casal", "queen", "king"})
_NON_STANDARD_SIZES: dict[str, str] = {
    "solteirao": "solteirão (0,96x2,03m)",
    "viuva": "viúva (1,28x1,88m)",
}
_DEMO_PREFIX_RE = re.compile(r"\[DEMO\]\s*", re.IGNORECASE)


def _clean_demo_prefix(val: str | None) -> str | None:
    if not val:
        return val
    return _DEMO_PREFIX_RE.sub("", val).strip() or None


def _catalog_sizes(catalog: CatalogConfig) -> frozenset[str]:
    """Variantes de tamanho declaradas no PRÓPRIO catálogo (atributo `tamanho`), agnóstico de nicho.

    Ex.: colchões (solteiro/casal/queen/king), roupas (p/m/g), piscinas (6x3/8x4)…
    Mantém `_KNOWN_SIZES` como base para catálogos legados sem o atributo.
    """
    sizes = {
        normalize_text(item.attributes.get("tamanho", ""))
        for item in catalog.items
        if item.attributes.get("tamanho")
    }
    return frozenset(s for s in sizes if s) or _KNOWN_SIZES

PRICE_SHOW_INSTRUCTION = (
    "Use EXATAMENTE os valores formatados retornados (campos *_formatted). "
    "Não arredonde, não some, não ofereça descontos além do retornado. "
    "Apresente apenas os itens retornados que correspondem à variante pedida pelo cliente "
    "(tamanho, modelo, modalidade etc.) e que estão disponíveis. "
    "REGRA VISUAL OBRIGATÓRIA DE CARD: quando o item em estoque trouxer `formatted_card` (seja 1 item ou até 2 itens "
    "comparados), COPIE EXATAMENTE o conteúdo de `formatted_card` no corpo da resposta (mantendo `*Título*`, subtítulo, "
    "emojis ✅/☑️/❄️, combo 👉, preços 💵/💳 e parcelamento 👉), sem reescrever o item em texto corrido. "
    "Mantenha cada card inteiro separado por linha em branco da introdução e da pergunta final. "
    "NUNCA invente preços ou descontos fora da tabela."
)

OUT_OF_STOCK_INSTRUCTION = (
    "AVISO DE DISPONIBILIDADE: o item/variante pesquisado está sem pronta-entrega hoje na loja (in_stock=False). "
    "Conduta de vendedor humano: "
    "1. NUNCA diga 'cadastrado', 'no sistema', 'na linha de' ou 'no momento estamos temporariamente sem unidades'. "
    "Fale de forma direta e natural que acabou na pronta-entrega da loja hoje. "
    "2. Só informe preço oficial se o item for EXATAMENTE da medida que o cliente pediu; se for outro tamanho, não mostre card/preço de produto esgotado. "
    "3. NÃO acione o handoff por causa de estoque. "
    "4. Em uma pergunta simples, ofereça ver prazo de encomenda na fábrica ou mostrar opções em estoque de outro tamanho."
)

DELIVERY_OK_INSTRUCTION = (
    "Informe a taxa (fee_formatted) e o prazo (lead_time_formatted) EXATAMENTE como retornados. "
    "Se houver `neighborhood`, cite o bairro do cliente com naturalidade."
)

LOCATION_UNRESOLVED_INSTRUCTION = (
    "Não foi possível identificar a cidade a partir do que o cliente disse. NÃO acione o handoff e NÃO prometa entrega. "
    "Pergunte de forma leve, em UMA frase, a cidade/município (ou o CEP, ou que ele envie a localização pelo WhatsApp) "
    "e, se ajudar, cite as cidades atendidas listadas em `served_cities`."
)

OUTSIDE_AREA_INSTRUCTION = (
    "A cidade do cliente foi identificada, mas NÃO consta na área de entrega cadastrada. NÃO invente frete nem prazo "
    "e NÃO acione o handoff automaticamente. Seja honesto e acolhedor: diga que a entrega padrão atende as cidades em "
    "`served_cities`; se `pickup_available` for true, ofereça a retirada na loja (`store_location`). Pergunte se ele "
    "quer seguir assim ou se prefere que você verifique uma entrega especial. Só acione `trigger_human_handoff` "
    "(reason='customer_request') se o cliente pedir essa cotação especial."
)

BUSINESS_INFO_MISSING_INSTRUCTION = (
    "Essa informação não está cadastrada. NÃO invente e NÃO acione o handoff por isso. Responda com naturalidade que "
    "vai confirmar esse detalhe, siga conduzindo a conversa e só transfira se o cliente insistir ou se for decisivo "
    "para fechar."
)

FEATURED_FALLBACK_INSTRUCTION = (
    "Itens mais procurados e populares do catálogo retornados. "
    "Apresente brevemente as opções principais e faça uma pergunta consultiva "
    "para identificar a real necessidade do cliente."
)


# --------------------------------------------------------------------------- #
# Contratos de entrada (ARCHITECTURE.md §5). `tenant_id` é injetado pelo
# orquestrador a partir do contexto da conversa — nunca escolhido pelo LLM.
# --------------------------------------------------------------------------- #
class BusinessInfoInput(BaseModel):
    tenant_id: TenantId
    info_type: BusinessInfoType


class CatalogSearchInput(BaseModel):
    tenant_id: TenantId
    category: Optional[str] = None
    keywords: list[str] = Field(default_factory=list)


class PriceQueryInput(BaseModel):
    tenant_id: TenantId
    item_id: str = Field(min_length=1)
    variant: Optional[str] = None


class DeliveryQueryInput(BaseModel):
    tenant_id: TenantId
    city: str = Field(min_length=2)


# Tolerância determinística a erros comuns de digitação em WhatsApp
_COMMON_TYPO_ALIASES: dict[str, str] = {
    "quen": "queen",
    "queem": "queen",
    "quenn": "queen",
    "soltero": "solteiro",
    "souteiro": "solteiro",
    "ortopedco": "ortopedico",
    "ortopediko": "ortopedico",
    "ensacda": "ensacada",
    "ensacdas": "ensacada",
    "poket": "pocket",
    "avalicao": "avaliacao",
    "psicoterpia": "psicoterapia",
}


# --------------------------------------------------------------------------- #
# Busca textual determinística
# --------------------------------------------------------------------------- #
def tokenize(text: str) -> list[str]:
    """Normaliza, corrige erros comuns de digitação, singulariza plurais simples e remove stopwords."""
    tokens = []
    for tok in normalize_text(text).split():
        tok = _COMMON_TYPO_ALIASES.get(tok, tok)
        if tok in _STOPWORDS:
            continue
        if len(tok) > 3 and tok.endswith("s"):
            tok = tok[:-1]
            tok = _COMMON_TYPO_ALIASES.get(tok, tok)
        if tok not in _STOPWORDS:
            tokens.append(tok)
    return tokens


def _derive_card_specs(item: CatalogItem, *, max_specs: int = 8) -> list[str]:
    """Extrai bullets curtos para card visual a partir de `item.specs` ou atributos/descrição."""
    if item.specs:
        return [s.strip() for s in item.specs if s.strip()][:max_specs]

    bullets: list[str] = []
    attrs = item.attributes or {}
    skip_keys = {"tamanho", "size", "marca", "brand", "idade", "faixa_etaria", "publico"}
    for key, val in attrs.items():
        clean_val = (val or "").strip()
        if not clean_val or key.lower() in skip_keys:
            continue
        label = key.replace("_", " ").strip().capitalize()
        if key.lower() in {"altura", "suporte", "molas", "tecnologia", "conforto", "sessoes", "sessões", "laudo", "devolutiva"}:
            if clean_val.lower().startswith(("até", "inclui", "suporta", "mola", "espuma")):
                bullets.append(clean_val)
            elif key.lower() in {"sessoes", "sessões"} and clean_val.isdigit():
                bullets.append(f"{clean_val} sessões")
            else:
                bullets.append(f"{label}: {clean_val}")
        else:
            bullets.append(f"{label}: {clean_val}")

    if not bullets and item.description:
        for seg in re.split(r"[.;\n]+", item.description):
            part = _DEMO_PREFIX_RE.sub("", seg).strip(" -•")
            if 6 <= len(part) <= 90:
                bullets.append(part)
            if len(bullets) >= max_specs:
                break
    return bullets[:max_specs]


def _retail_bullet_icon(spec: str) -> str:
    low = normalize_text(spec)
    if any(k in low for k in ("malha", "fria", "gel", "fresh", "termic", "respir")):
        return "❄️"
    if any(k in low for k in ("conforto", "macio", "antialerg", "antifung", "acaro")):
        return "☑️"
    return "✅"


def format_product_card(
    item: CatalogItem,
    *,
    style: ResolvedCardStyle,
    variant: ItemVariant | None = None,
) -> str | None:
    """Formata um card visual no padrão oficial do nicho, preservando estritamente a verdade de juros."""
    if style == "conversational":
        return None

    price = variant.price if variant is not None else item.price
    if price.amount is None:
        return None

    n = price.max_installments
    installment = (price.amount / n).quantize(CENT, rounding=ROUND_HALF_UP)
    card_formatted = format_brl(price.amount)
    cash_formatted = format_brl(price.cash_amount) if price.cash_amount is not None else card_formatted
    specs = _derive_card_specs(item)

    if style == "retail_showcase":
        sub_parts: list[str] = []
        raw_sub = (variant.subtitle if variant and variant.subtitle else None) or item.subtitle
        if raw_sub:
            sub_parts.append(raw_sub.upper())
        else:
            size_attr = (variant.name if variant else None) or item.attributes.get("tamanho") or item.attributes.get("medida")
            if size_attr:
                sub_parts.append(size_attr.upper())
            brand = (item.brand or item.attributes.get("marca") or "").strip()
            if brand and brand.upper() not in " ".join(sub_parts):
                sub_parts.append(brand.upper())
        blocks: list[str] = [f"*{item.name}*"]
        if sub_parts:
            blocks.append(" | ".join(sub_parts))
        if specs:
            blocks.append("\n".join(f"{_retail_bullet_icon(s)} {s}" for s in specs))
        combo = (variant.combo_label if variant and variant.combo_label else None) or item.combo_label
        if combo:
            blocks.append(f"👉 *{combo}*")

        if price.cash_amount is not None and price.cash_amount != price.amount:
            price_lines = [
                f"💵 *À vista:* {cash_formatted}",
                f"💳 *No cartão:* {card_formatted}",
            ]
        else:
            price_lines = [f"💵 *Valor:* {card_formatted}"]
        blocks.append("\n".join(price_lines))

        if n > 1:
            if price.interest_free:
                blocks.append(f"👉 *Até {n}x de {format_brl(installment)} no cartão de crédito sem juros*")
            else:
                blocks.append(f"👉 *Parcelamento:* em até {n}x no cartão (com juros da operadora)")
        return "\n\n".join(blocks)

    # style == "service_clean"
    raw_sub = (variant.subtitle if variant and variant.subtitle else None) or item.subtitle
    if raw_sub:
        header = f"*{item.name}*\n{raw_sub}"
    else:
        sub_bits = [
            b
            for b in (
                item.attributes.get("idade") or item.attributes.get("faixa_etaria"),
                item.attributes.get("modalidade") or item.attributes.get("formato"),
            )
            if b
        ]
        header = f"*{item.name}*\n{' | '.join(sub_bits)}" if sub_bits else f"*{item.name}*"

    clean_blocks: list[str] = [header]
    if specs:
        clean_blocks.append("\n".join(f"• {s}" for s in specs))

    inv_lines = [f"Investimento: {card_formatted}"]
    if price.cash_amount is not None and price.cash_amount != price.amount:
        inv_lines.append(f"À vista: {cash_formatted}")
    if n > 1:
        if price.interest_free:
            inv_lines.append(f"Parcelamento: em até {n}x de {format_brl(installment)} no cartão sem juros")
        else:
            inv_lines.append(f"Parcelamento: em até {n}x no cartão com juros da operadora")
    clean_blocks.append("\n".join(inv_lines))
    return "\n\n".join(clean_blocks)


def _synonym_map(catalog: CatalogConfig) -> dict[str, str]:
    """sinônimo (tokenizado) → termo canônico (tokenizado)."""
    mapping: dict[str, str] = {}
    for canonical, aliases in catalog.synonyms.items():
        canon = " ".join(tokenize(canonical))
        for alias in [canonical, *aliases]:
            key = " ".join(tokenize(alias))
            if key:
                mapping[key] = canon
    return mapping


def _expand(tokens: list[str], synonyms: dict[str, str]) -> set[str]:
    """Adiciona os termos canônicos de sinônimos (inclusive de 2 palavras: "molas pocket")."""
    expanded = set(tokens)
    grams = tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
    for g in grams:
        if g in synonyms:
            expanded.update(synonyms[g].split())
    return expanded


def _item_fields(item: CatalogItem) -> dict[str, set[str]]:
    strong = tokenize(" ".join([item.name, *item.tags, *item.attributes.values()]))
    return {
        "strong": set(strong),
        "category": set(tokenize(item.category)),
        "weak": set(tokenize(item.description)),
    }


def _extract_query_age(text: str) -> int | None:
    """Extrai a idade numérica do paciente/criança quando mencionada no texto (ex.: '8 anos', '5 aninhos')."""
    if not text:
        return None
    norm = normalize_text(text)
    m = re.search(r"\b(\d{1,2})\s*(?:anos?|aninhos?)\b", norm)
    if m:
        age = int(m.group(1))
        if 1 <= age <= 99:
            return age
    return None


def _item_age_spec(item: CatalogItem) -> str | None:
    """Retorna a especificação de faixa etária restritiva do item (em `attributes['idade']` ou `attributes['publico']`)."""
    idade = item.attributes.get("idade")
    if idade:
        if normalize_text(idade) in ("todas as idades", "qualquer idade", "livre"):
            return None
        return idade
    publico = item.attributes.get("publico") or ""
    if "anos" in normalize_text(publico) and normalize_text(publico) not in ("todas as idades",):
        return publico
    return None


def _match_age_attribute(item_age_str: str | None, query_age: int) -> bool:
    """Verifica se `query_age` está dentro da faixa etária declarada em `attributes['idade']`."""
    if not item_age_str:
        return False
    norm = normalize_text(item_age_str)
    # Faixa "6 a 12 anos" ou "6 ate 12 anos"
    m_range = re.search(r"\b(\d{1,2})\s*(?:a|ate)\s*(\d{1,2})\s*anos?\b", norm)
    if m_range:
        low, high = int(m_range.group(1)), int(m_range.group(2))
        return low <= query_age <= high
    # "a partir de 13 anos", "acima de 13 anos", "13+ anos"
    m_min = re.search(r"(?:a partir de|acima de|mais de)\s*(\d{1,2})\s*anos?\b|\b(\d{1,2})\+\s*anos?", norm)
    if m_min:
        min_age = int(m_min.group(1) or m_min.group(2))
        return query_age >= min_age
    # "ate 5 anos"
    m_max = re.search(r"\bate\s*(\d{1,2})\s*anos?\b", norm)
    if m_max:
        return query_age <= int(m_max.group(1))
    # Idade exata "5 anos"
    m_exact = re.search(r"\b(\d{1,2})\s*anos?\b", norm)
    if m_exact:
        return query_age == int(m_exact.group(1))
    return False


DISAMBIGUATION_INSTRUCTION = (
    "ATENÇÃO — MÚLTIPLAS MODALIDADES POR FAIXA ETÁRIA: Existem protocolos diferentes conforme a idade "
    "(veja `disambiguation_options`). "
    "1. Se a idade do paciente/criança JÁ foi informada na conversa, apresente APENAS o valor formatado "
    "(`price_formatted` / `installments_formatted` / `cash_price_formatted`) e os detalhes (`sessões`, `modalidade`) "
    "do protocolo correspondente à idade informada. "
    "2. Se a idade AINDA NÃO foi informada, NÃO acione handoff e NÃO escolha um protocolo no escuro: "
    "cumprimente o cliente com simpatia (usando o nome se já informado), explique que o protocolo varia "
    "conforme a faixa etária da criança/paciente e pergunte quantos anos ele(a) tem."
)


def score_item(item: CatalogItem, query_terms: set[str], synonyms: dict[str, str]) -> int:
    fields = _item_fields(item)
    strong = _expand(sorted(fields["strong"]), synonyms)
    score = 0
    for term in query_terms:
        if term in strong:
            score += 3
        elif term in fields["category"]:
            score += 2
        elif term in fields["weak"]:
            score += 1
    return score


# --------------------------------------------------------------------------- #
# Serviço
# --------------------------------------------------------------------------- #
class CatalogService:
    def __init__(
        self,
        store: TenantDataStore,
        *,
        clock: Callable[[], datetime] = utcnow,
        geo: GeoLookup | None = None,
    ) -> None:
        self._store = store
        self._clock = clock
        self._geo = geo

    # -------------------------------------------------------------- busca
    @tool_guard("search_catalog")
    async def search_catalog(
        self,
        tenant_id: str,
        query: str | None = None,
        *,
        category: str | None = None,
        keywords: list[str] | None = None,
        limit: int = 5,
    ) -> ToolResult:
        tool = "search_catalog"
        data = self._store.get(tenant_id)
        catalog = data.catalog
        segment = data.tenant.segment
        text = " ".join(filter(None, [query, *(keywords or [])])).strip()
        if not text and not category:
            return ToolResult.invalid(tool, tenant_id, "informe uma busca (query/keywords) ou categoria")

        tokens = tokenize(text)
        synonyms = _synonym_map(catalog)
        terms = _expand(tokens, synonyms)
        wanted_category = normalize_text(category) if category else None
        catalog_sizes = _catalog_sizes(catalog)
        known_sizes = catalog_sizes | frozenset(_NON_STANDARD_SIZES.keys())
        requested_sizes = terms & known_sizes
        query_age = _extract_query_age(text)

        # Tamanho fora do padrão (ex.: "solteirão" / "viúva") sem item correspondente no catálogo:
        # não confunde com "solteiro" padrão nem despeja card de item esgotado diferente do pedido.
        for req_sz in sorted(requested_sizes):
            has_exact_size_item = any(
                it.active and normalize_text(it.attributes.get("tamanho", "")) == req_sz
                for it in catalog.items
            )
            if not has_exact_size_item and req_sz in _NON_STANDARD_SIZES:
                available_sizes = sorted(
                    {
                        normalize_text(it.attributes.get("tamanho", ""))
                        for it in catalog.items
                        if it.active and it.in_stock and it.attributes.get("tamanho")
                    }
                )
                return ToolResult.success(
                    tool,
                    tenant_id,
                    {
                        "results": [],
                        "total": 0,
                        "has_in_stock": False,
                        "requested_size_unavailable": req_sz,
                        "requested_size_label": _NON_STANDARD_SIZES[req_sz],
                        "available_in_stock_sizes": available_sizes,
                    },
                    instruction=(
                        f"Não temos pronta-entrega hoje para a medida {_NON_STANDARD_SIZES[req_sz]}. "
                        "NUNCA diga 'cadastrado', 'no sistema' ou mostre ficha/preço de outro tamanho esgotado "
                        "como se fosse essa medida. Avise em 2 linhas naturais que hoje está sem pronta-entrega "
                        "nessa medida, diga que pode ver prazo de fábrica ou mostrar tamanho em estoque "
                        f"({', '.join(available_sizes)}) e faça 1 pergunta simples."
                    ),
                )

        # Verifica se algum item ativo possui atributo de faixa etária compatível com `query_age`
        has_any_age_match = False
        if query_age is not None:
            has_any_age_match = any(
                it.active and _match_age_attribute(_item_age_spec(it), query_age)
                for it in catalog.items
            )

        ranked: list[tuple[int, CatalogItem]] = []
        if terms or wanted_category or query_age is not None:
            for item in catalog.items:
                if not item.active:
                    continue
                if wanted_category and normalize_text(item.category) != wanted_category:
                    continue
                if requested_sizes:
                    item_size = normalize_text(item.attributes.get("tamanho", ""))
                    if item_size in known_sizes and item_size not in requested_sizes:
                        continue
                score = score_item(item, terms, synonyms) if terms else 1
                item_age = _item_age_spec(item)
                if query_age is not None and item_age:
                    if _match_age_attribute(item_age, query_age):
                        score += 6
                    elif has_any_age_match:
                        # Filtra protocolo de outra faixa etária quando existe protocolo exato para a idade informada
                        continue
                # Se for Combo Duplo (ex.: Psicologia/Neuro + Psiquiatra) e a busca não pediu combo/duplo
                # nem combinou avaliação + psiquiatra explicitamente, prioriza o protocolo individual.
                wants_combo_duplo = bool(terms & {"duplo", "combo"}) or (
                    bool(terms & {"psiquiatra", "psiquiatria", "psiquiatrica"})
                    and bool(terms & {"avaliacao", "neuropsicologica", "neuro", "psicologica"})
                )
                if (
                    score > 0
                    and ("combo duplo" in normalize_text(item.name) or item.item_id.startswith("VZ-COMBO-"))
                    and not wants_combo_duplo
                ):
                    score = max(1, score - 6)
                if score > 0:
                    ranked.append((score, item))
            # Se o cliente pediu um tamanho específico e existem itens em estoque desse tamanho,
            # remove itens sem estoque para o agente jamais enviar produto esgotado contraditório.
            if requested_sizes and any(it.in_stock for _, it in ranked):
                ranked = [(sc, it) for sc, it in ranked if it.in_stock]
            # Ordem determinística: relevância ↓, em estoque primeiro, item_id ↑
            ranked.sort(key=lambda p: (-p[0], not p[1].in_stock, p[1].item_id))

        if not ranked:
            # REGRA INVIOLÁVEL: search_catalog NUNCA retorna requires_human=True por falta de match exato.
            # Se a busca continha apenas termos genéricos de preço/consulta ("quanto custa", "qual o valor"),
            # retorna até `limit` itens ativos para que nenhum protocolo (mesmo featured=False) fique oculto.
            fallback_limit = max(limit, len(catalog.items)) if not tokens else min(3, limit)
            fallback_items = self._select_featured_items(catalog, wanted_category, limit=fallback_limit)
            if not fallback_items:
                return ToolResult(
                    tool=tool,
                    tenant_id=tenant_id,
                    status=ToolStatus.NOT_FOUND,
                    requires_human=False,
                    reason="empty_catalog",
                    data={"results": [], "total": 0},
                    agent_instruction=FEATURED_FALLBACK_INSTRUCTION,
                )
            results = [self._item_summary(catalog, item, 1, segment=segment) for item in fallback_items]
            return ToolResult.success(
                tool,
                tenant_id,
                {"results": results, "total": len(results), "featured_fallback": True},
                instruction=FEATURED_FALLBACK_INSTRUCTION,
            )

        has_in_stock = any(item.in_stock for _, item in ranked)
        instruction = PRICE_SHOW_INSTRUCTION if has_in_stock else OUT_OF_STOCK_INSTRUCTION
        results = [self._item_summary(catalog, item, score, segment=segment) for score, item in ranked[:limit]]

        # Detecta quando múltiplos protocolos empatam no topo e exigem qualificação de idade
        payload_data: dict[str, Any] = {
            "results": results,
            "total": len(ranked),
            "has_in_stock": has_in_stock,
        }
        if query_age is None and len(ranked) >= 2 and _item_age_spec(ranked[0][1]) is not None:
            top_score = ranked[0][0]
            top_age_items = [
                it
                for sc, it in ranked[:limit]
                if sc == top_score and _item_age_spec(it)
            ]
            distinct_ages = {normalize_text(_item_age_spec(it) or "") for it in top_age_items}
            if len(top_age_items) >= 2 and len(distinct_ages) >= 2:
                payload_data["disambiguation_needed"] = True
                payload_data["disambiguation_field"] = "idade"
                payload_data["disambiguation_options"] = [
                    {
                        "item_id": it.item_id,
                        "name": it.name,
                        "idade": _item_age_spec(it),
                        "publico": it.attributes.get("publico"),
                        "modalidade": it.attributes.get("modalidade"),
                        "sessoes": it.attributes.get("sessões") or it.attributes.get("sessoes") or it.description,
                        "price_formatted": format_brl(it.price.amount) if it.price.amount is not None else None,
                    }
                    for it in top_age_items
                ]
                instruction = f"{DISAMBIGUATION_INSTRUCTION} {instruction}"

        return ToolResult.success(
            tool,
            tenant_id,
            payload_data,
            instruction=instruction,
        )

    # -------------------------------------------------------------- preço
    @tool_guard("get_realtime_price")
    async def get_realtime_price(self, tenant_id: str, item_code: str, variant: str | None = None) -> ToolResult:
        tool = "get_realtime_price"
        tenant_data = self._store.get(tenant_id)
        catalog = tenant_data.catalog
        segment = tenant_data.tenant.segment
        item = catalog.get(item_code)
        if item is None:
            return ToolResult(
                tool=tool,
                tenant_id=tenant_id,
                status=ToolStatus.NOT_FOUND,
                requires_human=False,
                reason="item_not_found",
                data={"requested_item_id": item_code},
                agent_instruction=(
                    "Código de item não encontrado. NÃO informe nenhum valor inventado, NÃO cite códigos internos "
                    "ao cliente e NÃO acione handoff: use search_catalog para consultar os itens disponíveis."
                ),
            )
        price, in_stock, variant_name = item.price, item.in_stock, None
        variant_obj: ItemVariant | None = None
        if variant:
            v = item.variant(variant)
            if v is None:
                return ToolResult(
                    tool=tool,
                    tenant_id=tenant_id,
                    status=ToolStatus.NOT_FOUND,
                    requires_human=False,
                    reason="variant_not_found",
                    data={
                        "item_id": item.item_id,
                        "name": item.name,
                        "available_variants": [x.code for x in item.variants],
                        "available_variant_names": [x.name for x in item.variants],
                    },
                    agent_instruction=(
                        "Variante não encontrada para este item. NÃO informe nenhum valor inventado e NÃO acione handoff: "
                        "informe naturalmente as opções disponíveis ou consulte search_catalog."
                    ),
                )
            price, in_stock, variant_name = v.price, v.in_stock, v.name
            variant_obj = v

        problem = self._price_problem(catalog, price)
        if problem:
            return ToolResult.needs_human(
                tool,
                tenant_id,
                ToolStatus.UNAVAILABLE,
                problem,
                instruction=NO_PRICE_INSTRUCTION,
                data={"item_id": item.item_id, "name": item.name},
            )
        style = effective_card_style(catalog, segment)
        formatted_card = format_product_card(item, style=style, variant=variant_obj)
        images = list(variant_obj.images) if (variant_obj and variant_obj.images) else list(item.images)
        videos = list(variant_obj.videos) if (variant_obj and variant_obj.videos) else list(item.videos)
        payload: dict[str, Any] = {
            "item_id": item.item_id,
            "name": item.name,
            "category": item.category,
            "description": item.description or None,
            "brand": item.brand,
            "subtitle": (variant_obj.subtitle if variant_obj and variant_obj.subtitle else None) or item.subtitle,
            "specs": item.specs or None,
            "combo_label": (variant_obj.combo_label if variant_obj and variant_obj.combo_label else None)
            or item.combo_label,
            "card_style": style,
            "formatted_card": formatted_card,
            "images": images or None,
            "videos": videos or None,
            "video_wait_seconds": item.video_wait_seconds if videos else None,
            "attributes": item.attributes or None,
            "tags": item.tags or None,
            "variant": variant_name,
            "in_stock": in_stock,
            "price_available": True,
            **self._price_payload(price),
        }
        payload = {k: v for k, v in payload.items() if v is not None}
        instruction = PRICE_SHOW_INSTRUCTION
        if not in_stock:
            instruction += " O item está SEM ESTOQUE: informe isso e ofereça alternativas do catálogo."
        return ToolResult.success(tool, tenant_id, payload, instruction=instruction)

    # -------------------------------------------------------------- entrega
    @staticmethod
    def _zone_for_city(delivery: DeliveryConfig, city: str) -> tuple[DeliveryZone, str] | None:
        """Zona cuja cidade cadastrada coincide integralmente (normalizada) com `city`."""
        wanted = normalize_text(city)
        parts = wanted.split()
        if len(parts) > 1 and parts[-1] in _UFS:
            wanted = " ".join(parts[:-1])
        for zone in delivery.zones:
            for c in zone.cities:
                if normalize_text(c) == wanted:
                    return zone, c
        return None

    @staticmethod
    def _zone_city_in_text(delivery: DeliveryConfig, text: str) -> tuple[DeliveryZone, str] | None:
        """Cidade cadastrada citada em qualquer parte do texto ("bairro X, Marituba"), a mais longa primeiro."""
        norm = f" {normalize_text(text)} "
        candidates = [(normalize_text(c), c, zone) for zone in delivery.zones for c in zone.cities]
        for key, original, zone in sorted(candidates, key=lambda x: len(x[0]), reverse=True):
            if key and f" {key} " in norm:
                return zone, original
        all_cities = [c for zone in delivery.zones for c in zone.cities]
        fuzzy_city = resolve_city_in_text(text, all_cities)
        if fuzzy_city:
            for zone in delivery.zones:
                if fuzzy_city in zone.cities:
                    return zone, fuzzy_city
        return None

    @staticmethod
    def _served_cities(delivery: DeliveryConfig) -> list[str]:
        seen: list[str] = []
        for zone in delivery.zones:
            for c in zone.cities:
                if c not in seen:
                    seen.append(c)
        return seen

    async def _resolve_location(self, delivery: DeliveryConfig, text: str) -> GeoResolution | None:
        """Cadeia genérica: cidade no texto -> gazetteer do tenant -> CEP -> coordenadas -> geocodificação."""
        nb = resolve_neighborhood(text, delivery.neighborhoods)
        direct = self._zone_city_in_text(delivery, text)
        if direct is not None:
            return GeoResolution(city=direct[1], neighborhood=nb[0] if nb else None, source="zone_text")
        if nb is not None:
            return GeoResolution(city=nb[1], neighborhood=nb[0], source="tenant_gazetteer")
        if self._geo is None:
            return None
        cep = extract_cep(text)
        if cep:
            res = await self._geo.lookup_cep(cep)
            if res is not None:
                return res
        coords = extract_coordinates(text)
        if coords:
            res = await self._geo.reverse(*coords)
            if res is not None:
                return res
        return await self._geo.lookup_text(text, region_hint=delivery.region_hint)

    @tool_guard("get_delivery_info")
    async def get_delivery_info(self, tenant_id: str, city: str) -> ToolResult:
        """Frete/prazo para o local citado (cidade, bairro, ponto de referência, CEP ou coordenadas).

        REGRA: local desconhecido ou fora da área NUNCA gera `requires_human=True`; o agente pergunta
        a cidade/CEP ou oferece alternativas (retirada), mantendo a conversa com o cliente.
        """
        tool = "get_delivery_info"
        tenant_data = self._store.get(tenant_id)
        delivery = tenant_data.delivery
        raw = (city or "").strip()
        served = self._served_cities(delivery)
        store_location = _clean_demo_prefix(tenant_data.business_info.get("location"))

        resolution: GeoResolution | None = None
        match = self._zone_for_city(delivery, raw)
        if match is not None:
            resolution = GeoResolution(city=match[1], source="zone_exact")
        else:
            resolution = await self._resolve_location(delivery, raw)
            if resolution is not None:
                match = self._zone_for_city(delivery, resolution.city)

        if match is not None and resolution is not None:
            zone, zone_city = match
            unit = "dias úteis" if zone.business_days else "dias"
            lead = (
                f"{zone.lead_time_days_min} {unit}"
                if zone.lead_time_days_min == zone.lead_time_days_max
                else f"{zone.lead_time_days_min} a {zone.lead_time_days_max} {unit}"
            )
            payload: dict[str, Any] = {
                "city": resolution.neighborhood or zone_city,
                "delivers": True,
                "fee": zone.fee,
                "fee_formatted": "Grátis" if zone.fee == 0 else format_brl(zone.fee),
                "lead_time_days_min": zone.lead_time_days_min,
                "lead_time_days_max": zone.lead_time_days_max,
                "lead_time_formatted": lead,
                "notes": zone.notes,
                "resolution_source": resolution.source,
            }
            if resolution.neighborhood:
                payload["neighborhood"] = resolution.neighborhood
                payload["parent_city"] = zone_city
                if store_location:
                    payload["store_reference"] = store_location
            return ToolResult.success(tool, tenant_id, payload, instruction=DELIVERY_OK_INSTRUCTION)

        base: dict[str, Any] = {
            "query": raw,
            "delivers": False,
            "served_cities": served,
            "pickup_available": delivery.pickup_available,
        }
        if store_location:
            base["store_location"] = store_location

        if resolution is not None:
            return ToolResult(
                tool=tool,
                tenant_id=tenant_id,
                status=ToolStatus.NOT_FOUND,
                requires_human=False,
                reason="outside_delivery_area",
                data={**base, **resolution.as_dict()},
                agent_instruction=OUTSIDE_AREA_INSTRUCTION,
            )
        return ToolResult(
            tool=tool,
            tenant_id=tenant_id,
            status=ToolStatus.NOT_FOUND,
            requires_human=False,
            reason="location_unresolved",
            data=base,
            agent_instruction=LOCATION_UNRESOLVED_INSTRUCTION,
        )

    # -------------------------------------------------------------- negócio
    @tool_guard("get_business_info")
    async def get_business_info(self, tenant_id: str, info_type: BusinessInfoType) -> ToolResult:
        tool = "get_business_info"
        info = _clean_demo_prefix(self._store.get(tenant_id).business_info.get(info_type))
        if not info:
            return ToolResult(
                tool=tool,
                tenant_id=tenant_id,
                status=ToolStatus.NOT_FOUND,
                requires_human=False,
                reason=f"business_info_missing:{info_type}",
                agent_instruction=BUSINESS_INFO_MISSING_INSTRUCTION,
            )
        return ToolResult.success(tool, tenant_id, {"info_type": info_type, "content": info})

    # -------------------------------------------------------------- helpers
    def _price_problem(self, catalog: CatalogConfig, price: PriceInfo) -> str | None:
        if price.amount is None:
            return "price_on_request"
        if catalog.price_max_age_days is not None:
            if price.updated_at is None:
                return "price_without_update_date"
            if self._clock() - price.updated_at > timedelta(days=catalog.price_max_age_days):
                return "price_outdated"
        return None

    @staticmethod
    def _price_payload(price: PriceInfo) -> dict[str, Any]:
        assert price.amount is not None
        n = price.max_installments
        installment = (price.amount / n).quantize(CENT, rounding=ROUND_HALF_UP)
        if n > 1:
            if price.interest_free:
                installments_formatted: str | None = f"{n}x de {format_brl(installment)} sem juros"
            else:
                installments_formatted = f"em até {n}x no cartão com juros da operadora"
        else:
            installments_formatted = None

        payload: dict[str, Any] = {
            "price": price.amount,
            "price_formatted": format_brl(price.amount),
            "max_installments": n,
            "interest_free": price.interest_free,
            "installment_value": installment if price.interest_free else None,
            "installments_formatted": installments_formatted,
            "cash_price": price.cash_amount,
            "cash_price_formatted": format_brl(price.cash_amount) if price.cash_amount is not None else None,
            "price_note": _clean_demo_prefix(price.note),
            "price_updated_at": price.updated_at,
        }
        return {k: v for k, v in payload.items() if v is not None}

    def _select_featured_items(
        self,
        catalog: CatalogConfig,
        wanted_category: str | None,
        *,
        limit: int = 3,
    ) -> list[CatalogItem]:
        """Seleciona os carros-chefes (featured=True ou em estoque com maior margem/procura)."""
        candidates = [
            item
            for item in catalog.items
            if item.active and (not wanted_category or normalize_text(item.category) == wanted_category)
        ]
        if not candidates and wanted_category:
            candidates = [item for item in catalog.items if item.active]
        candidates.sort(
            key=lambda it: (
                not it.featured,
                not it.in_stock,
                self._price_problem(catalog, it.price) is not None,
                -(it.price.amount or Decimal(0)),
                it.item_id,
            )
        )
        return candidates[: max(1, limit)]

    def _item_summary(
        self,
        catalog: CatalogConfig,
        item: CatalogItem,
        score: int,
        *,
        segment: Segment = Segment.GENERIC,
    ) -> dict[str, Any]:
        style = effective_card_style(catalog, segment)
        formatted_card = format_product_card(item, style=style)
        summary: dict[str, Any] = {
            "item_id": item.item_id,
            "name": item.name,
            "category": item.category,
            "description": item.description or None,
            "brand": item.brand,
            "subtitle": item.subtitle,
            "specs": item.specs or None,
            "combo_label": item.combo_label,
            "card_style": style,
            "formatted_card": formatted_card,
            "images": item.images or None,
            "videos": item.videos or None,
            "video_wait_seconds": item.video_wait_seconds if item.videos else None,
            "featured": item.featured,
            "attributes": item.attributes,
            "tags": item.tags or None,
            "in_stock": item.in_stock,
            "relevance": score,
            "variants": [{"code": v.code, "name": v.name, "in_stock": v.in_stock} for v in item.variants] or None,
        }
        problem = self._price_problem(catalog, item.price)
        if problem:
            summary["price_available"] = False
            summary["price_unavailable_reason"] = problem
        else:
            summary["price_available"] = True
            summary.update(self._price_payload(item.price))
        return {k: v for k, v in summary.items() if v is not None}


__all__ = [
    "BusinessInfoInput",
    "CatalogSearchInput",
    "CatalogService",
    "DeliveryQueryInput",
    "FEATURED_FALLBACK_INSTRUCTION",
    "PriceQueryInput",
    "format_product_card",
    "resolve_neighborhood",
    "tokenize",
]
