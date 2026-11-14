"""Inteligência geográfica genérica (agnóstica de cliente/região) para entrega e frete.

Cadeia de resolução usada por `CatalogService.get_delivery_info`:

1. Cidade cadastrada nas zonas de entrega do tenant citada no texto ("Cidade Nova, Ananindeua").
2. Gazetteer de bairros do PRÓPRIO tenant (`delivery.neighborhoods`: bairro -> cidade).
3. CEP no texto -> ViaCEP (gratuito, sem chave).
4. Geocodificação aberta (OpenStreetMap/Nominatim, gratuita, sem chave) com viés regional
   do tenant (`delivery.region_hint`, ex.: "Belém, Pará").
5. Localização compartilhada no WhatsApp (lat/lng) -> geocodificação reversa.

Nenhuma etapa é obrigatória: falhas de rede/timeout retornam `None` e o agente apenas
pergunta a cidade/CEP ao cliente (NUNCA transfere para humano por isso).
"""

from __future__ import annotations

import asyncio
import difflib
import logging
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from src.tools.results import normalize_text

logger = logging.getLogger("lobo.geo")

_CEP_RE = re.compile(r"\b(\d{5})-?(\d{3})\b")
_COORD_RE = re.compile(r"(-?\d{1,2}\.\d{3,})\s*[,; ]\s*(-?\d{1,3}\.\d{3,})")

_PLACE_CATEGORIES = frozenset({"place", "boundary", "landuse"})
_PLACE_TYPES = frozenset({
    "city", "town", "village", "municipality", "hamlet", "suburb", "neighbourhood", "quarter",
    "city_district", "district", "borough", "residential", "locality", "isolated_dwelling",
    "administrative", "county", "state_district", "postcode",
})

_UF_BY_STATE = {
    "acre": "AC", "alagoas": "AL", "amapa": "AP", "amazonas": "AM", "bahia": "BA", "ceara": "CE",
    "distrito federal": "DF", "espirito santo": "ES", "goias": "GO", "maranhao": "MA",
    "mato grosso": "MT", "mato grosso do sul": "MS", "minas gerais": "MG", "para": "PA",
    "paraiba": "PB", "parana": "PR", "pernambuco": "PE", "piaui": "PI", "rio de janeiro": "RJ",
    "rio grande do norte": "RN", "rio grande do sul": "RS", "rondonia": "RO", "roraima": "RR",
    "santa catarina": "SC", "sao paulo": "SP", "sergipe": "SE", "tocantins": "TO",
}


@dataclass(frozen=True, slots=True)
class GeoResolution:
    """Resultado normalizado de uma resolução geográfica."""

    city: str
    state: str | None = None
    neighborhood: str | None = None
    source: str = "unknown"  # zone_text | tenant_gazetteer | cep | geocoder | reverse

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in {
            "resolved_city": self.city,
            "resolved_state": self.state,
            "resolved_neighborhood": self.neighborhood,
            "resolution_source": self.source,
        }.items() if v}


class GeoLookup(Protocol):
    async def lookup_text(self, text: str, *, region_hint: str | None = None) -> GeoResolution | None: ...

    async def lookup_cep(self, cep: str) -> GeoResolution | None: ...

    async def reverse(self, latitude: float, longitude: float) -> GeoResolution | None: ...


def extract_cep(text: str) -> str | None:
    m = _CEP_RE.search(text or "")
    return f"{m.group(1)}{m.group(2)}" if m else None


def extract_coordinates(text: str) -> tuple[float, float] | None:
    m = _COORD_RE.search(text or "")
    if not m:
        return None
    lat, lng = float(m.group(1)), float(m.group(2))
    if -90 <= lat <= 90 and -180 <= lng <= 180:
        return lat, lng
    return None


_GENERIC_PLACE_WORDS = frozenset({
    "bairro", "conjunto", "residencial", "condominio", "jardim", "parque", "vila",
    "rua", "avenida", "travessa", "passagem", "alameda", "estrada", "rodovia",
    "santa", "santo", "sao", "nossa", "senhora", "dom", "novo", "nova", "bom", "boa",
    "alto", "alta", "centro", "setor", "quadra", "lote", "bloco", "ilha", "praia",
    "moro", "fica", "entrega", "entregam", "frete", "para", "aqui", "loja", "casa",
})

_COLLAPSE_REPEAT_RE = re.compile(r"([a-z])\1+")


def _phonetic_token_pt(word: str) -> str:
    """Normaliza variações ortográficas e fonéticas comuns do português brasileiro em topônimos."""
    w = word.strip().lower()
    if len(w) <= 2:
        return w
    # Ditongos nasais e plurais frequentemente escritos como soam ("cães" <-> "cans", "ão" <-> "am")
    w = re.sub(r"caes$", "cans", w)
    w = re.sub(r"aes$", "ans", w)
    w = re.sub(r"oes$", "ons", w)
    w = re.sub(r"aos$", "ans", w)
    w = re.sub(r"ao$", "am", w)
    # Consoantes mudas ou equivalentes fonéticos em PT-BR
    if w.startswith("h") and len(w) > 3:
        w = w[1:]
    w = (
        w.replace("ph", "f")
        .replace("th", "t")
        .replace("y", "i")
        .replace("w", "v")
        .replace("ch", "x")
        .replace("sh", "x")
        .replace("sce", "se")
        .replace("sci", "si")
        .replace("xc", "s")
        .replace("ss", "s")
        .replace("nb", "mb")
        .replace("np", "mp")
        .replace("gue", "ge")
        .replace("gui", "gi")
        .replace("que", "ke")
        .replace("qui", "ki")
        .replace("ce", "se")
        .replace("ci", "si")
        .replace("ca", "ka")
        .replace("co", "ko")
        .replace("cu", "ku")
    )
    if w.endswith("z"):
        w = w[:-1] + "s"
    elif w.endswith("m") and len(w) > 3:
        w = w[:-1] + "n"
    elif w.endswith("l") and len(w) >= 4:
        w = w[:-1] + "u"
    return _COLLAPSE_REPEAT_RE.sub(r"\1", w)


def _phonetic_pt(text: str) -> str:
    norm = normalize_text(text)
    if not norm:
        return ""
    return " ".join(_phonetic_token_pt(tok) for tok in norm.split() if tok)


def resolve_neighborhood(raw_text: str, neighborhoods: dict[str, str] | None) -> tuple[str, str] | None:
    """Procura no texto um bairro do gazetteer do tenant. Retorna `(Bairro, Cidade)`.

    Tolerante a erros ortográficos e variações fonéticas do português brasileiro:
    1. Match exato normalizado (sem acentos/hífens, chaves mais longas primeiro).
    2. Match fonético PT-BR (ex.: "Val de cans" -> "Val-de-Cães", "Umarisau" -> "Umarizal").
    3. Match aproximado (fuzzy por janela de tokens) para erros de digitação.
    """
    if not raw_text or not neighborhoods:
        return None
    norm_text = normalize_text(raw_text)
    if not norm_text:
        return None
    norm = f" {norm_text} "
    index = {normalize_text(name): (name, city) for name, city in neighborhoods.items() if name and city}
    sorted_keys = sorted(index, key=len, reverse=True)

    # 1) Match exato normalizado
    for token in sorted_keys:
        if token and f" {token} " in norm:
            return index[token]

    # 2) Match fonético PT-BR
    phon_text = f" {_phonetic_pt(norm_text)} "
    phon_index: dict[str, tuple[str, str]] = {}
    for token in sorted_keys:
        p_key = _phonetic_pt(token)
        if p_key and p_key not in phon_index:
            phon_index[p_key] = index[token]
    for p_key in sorted(phon_index, key=len, reverse=True):
        if len(p_key) >= 4 and f" {p_key} " in phon_text:
            return phon_index[p_key]

    # 3) Match aproximado (fuzzy por janela de tokens) para erros de digitação
    text_tokens = norm_text.split()
    if not text_tokens:
        return None
    best_match: tuple[str, str] | None = None
    best_score = 0.0

    for token in sorted_keys:
        if len(token) < 5:
            continue
        nb_tokens = token.split()
        k = len(nb_tokens)
        if k > len(text_tokens):
            continue
        # Exige que exista ao menos uma palavra distintiva (não genérica) no bairro
        distinctive_indices = [
            idx for idx, t in enumerate(nb_tokens) if t not in _GENERIC_PLACE_WORDS and len(t) >= 4
        ]
        if not distinctive_indices:
            continue

        for i in range(len(text_tokens) - k + 1):
            win = text_tokens[i : i + k]
            # Cada palavra distintiva da janela precisa ter inicial compatível e alta similaridade
            tokens_ok = True
            for idx in distinctive_indices:
                w_tok = win[idx]
                n_tok = nb_tokens[idx]
                if w_tok in _GENERIC_PLACE_WORDS or len(w_tok) < 3:
                    tokens_ok = False
                    break
                p_w = _phonetic_token_pt(w_tok)
                p_n = _phonetic_token_pt(n_tok)
                if w_tok[0] != n_tok[0] and p_w[:1] != p_n[:1]:
                    tokens_ok = False
                    break
                tok_ratio = max(
                    difflib.SequenceMatcher(None, w_tok, n_tok).ratio(),
                    difflib.SequenceMatcher(None, p_w, p_n).ratio(),
                )
                if tok_ratio < 0.80:
                    tokens_ok = False
                    break
            if not tokens_ok:
                continue

            win_str = " ".join(win)
            full_ratio = max(
                difflib.SequenceMatcher(None, win_str, token).ratio(),
                difflib.SequenceMatcher(None, _phonetic_pt(win_str), _phonetic_pt(token)).ratio(),
            )
            if full_ratio >= 0.84 and full_ratio > best_score:
                best_score = full_ratio
                best_match = index[token]

    return best_match


def resolve_city_in_text(raw_text: str, known_cities: Iterable[str]) -> str | None:
    """Localiza cidade no texto com tolerância a acentuação, fonética e pequenos erros de digitação."""
    if not raw_text:
        return None
    norm_text = normalize_text(raw_text)
    if not norm_text:
        return None
    city_map = {normalize_text(c): c for c in known_cities if c and normalize_text(c)}
    if not city_map:
        return None
    sorted_keys = sorted(city_map, key=len, reverse=True)
    padded = f" {norm_text} "

    # 1) Exato normalizado
    for key in sorted_keys:
        if f" {key} " in padded:
            return city_map[key]

    # 2) Fonético PT-BR (ex.: "Belen" -> "Belém", "Castanhau" -> "Castanhal")
    phon_padded = f" {_phonetic_pt(norm_text)} "
    for key in sorted_keys:
        p_key = _phonetic_pt(key)
        if len(p_key) >= 4 and f" {p_key} " in phon_padded:
            return city_map[key]

    # 3) Fuzzy por janela de palavras (ex.: "Ananideua" -> "Ananindeua")
    text_tokens = norm_text.split()
    best_city: str | None = None
    best_score = 0.0
    for key in sorted_keys:
        if len(key) < 5:
            continue
        c_tokens = key.split()
        k = len(c_tokens)
        if k > len(text_tokens):
            continue
        for i in range(len(text_tokens) - k + 1):
            win = text_tokens[i : i + k]
            if any(w in _GENERIC_PLACE_WORDS or len(w) < 4 for w in win):
                continue
            if win[0][0] != c_tokens[0][0] and _phonetic_token_pt(win[0])[:1] != _phonetic_token_pt(c_tokens[0])[:1]:
                continue
            win_str = " ".join(win)
            ratio = max(
                difflib.SequenceMatcher(None, win_str, key).ratio(),
                difflib.SequenceMatcher(None, _phonetic_pt(win_str), _phonetic_pt(key)).ratio(),
            )
            if ratio >= 0.84 and ratio > best_score:
                best_score = ratio
                best_city = city_map[key]
    return best_city


def _uf(state: str | None) -> str | None:
    if not state:
        return None
    norm = normalize_text(state)
    if len(norm) == 2:
        return norm.upper()
    return _UF_BY_STATE.get(norm)


def _city_from_address(address: dict[str, Any]) -> str | None:
    for key in ("city", "town", "municipality", "village", "city_district"):
        value = address.get(key)
        if value:
            return str(value)
    return None


def _neighborhood_from_address(address: dict[str, Any]) -> str | None:
    for key in ("suburb", "neighbourhood", "quarter", "city_district", "hamlet"):
        value = address.get(key)
        if value:
            return str(value)
    return None


class OpenGeoLookup:
    """Geocodificação com serviços abertos (ViaCEP + OpenStreetMap Nominatim), com cache e rate-limit.

    Política de uso do Nominatim: no máximo 1 requisição/segundo e User-Agent identificável.
    """

    NOMINATIM_URL = "https://nominatim.openstreetmap.org"
    VIACEP_URL = "https://viacep.com.br/ws"

    def __init__(
        self,
        client: httpx.AsyncClient | None = None,
        *,
        timeout: float = 4.0,
        user_agent: str = "LoboSalesAgent/1.0 (+https://salesagent.loboads.top)",
        cache_size: int = 512,
    ) -> None:
        self._client = client
        self._owns_client = client is None
        self._timeout = timeout
        self._headers = {"User-Agent": user_agent, "Accept-Language": "pt-BR"}
        self._cache: dict[str, GeoResolution | None] = {}
        self._cache_size = cache_size
        self._lock = asyncio.Lock()
        self._last_nominatim = 0.0

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout)
        return self._client

    def _remember(self, key: str, value: GeoResolution | None) -> GeoResolution | None:
        if len(self._cache) >= self._cache_size:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = value
        return value

    async def _get_json(self, url: str, params: dict[str, Any] | None = None, *, nominatim: bool = False) -> Any:
        if nominatim:
            async with self._lock:
                wait = 1.05 - (time.monotonic() - self._last_nominatim)
                if wait > 0:
                    await asyncio.sleep(wait)
                self._last_nominatim = time.monotonic()
        resp = await self._http().get(url, params=params, headers=self._headers, timeout=self._timeout)
        resp.raise_for_status()
        return resp.json()

    async def lookup_cep(self, cep: str) -> GeoResolution | None:
        digits = re.sub(r"\D", "", cep or "")
        if len(digits) != 8:
            return None
        key = f"cep:{digits}"
        if key in self._cache:
            return self._cache[key]
        try:
            data = await self._get_json(f"{self.VIACEP_URL}/{digits}/json/")
        except Exception as exc:  # noqa: BLE001 - geocodificação é best-effort
            logger.info("ViaCEP indisponível (%s)", type(exc).__name__)
            return None
        if not isinstance(data, dict) or data.get("erro") or not data.get("localidade"):
            return self._remember(key, None)
        return self._remember(
            key,
            GeoResolution(
                city=str(data["localidade"]),
                state=str(data.get("uf") or "") or None,
                neighborhood=str(data.get("bairro") or "") or None,
                source="cep",
            ),
        )

    async def lookup_text(self, text: str, *, region_hint: str | None = None) -> GeoResolution | None:
        clean = " ".join((text or "").split())[:160]
        if len(clean) < 3:
            return None
        key = f"txt:{normalize_text(clean)}|{normalize_text(region_hint or '')}"
        if key in self._cache:
            return self._cache[key]
        queries = [f"{clean}, {region_hint}"] if region_hint else []
        queries.append(clean)
        for q in queries:
            try:
                data = await self._get_json(
                    f"{self.NOMINATIM_URL}/search",
                    {"q": q, "format": "jsonv2", "addressdetails": 1, "countrycodes": "br", "limit": 3},
                    nominatim=True,
                )
            except Exception as exc:  # noqa: BLE001
                logger.info("Geocodificação indisponível (%s)", type(exc).__name__)
                return None
            for hit in data or []:
                # Só aceita LUGARES (cidade/bairro/distrito/conjunto). Ruas homônimas ("Travessa Abaetetuba"
                # em Belém, category=highway) não podem sequestrar o nome de um município.
                category = str(hit.get("category") or "").lower()
                kind = str(hit.get("addresstype") or hit.get("type") or "").lower()
                if category and category not in _PLACE_CATEGORIES:
                    continue
                if kind and kind not in _PLACE_TYPES:
                    continue
                address = hit.get("address") or {}
                city = _city_from_address(address)
                if city:
                    return self._remember(
                        key,
                        GeoResolution(
                            city=city,
                            state=_uf(address.get("state")),
                            neighborhood=_neighborhood_from_address(address),
                            source="geocoder",
                        ),
                    )
            # Fallback para marcos/locais públicos (ex.: aeroporto, hospital, shopping, praça) que
            # possuem bairro E cidade explícitos no addressdetails (nunca aplica a ruas/highways).
            for hit in data or []:
                category = str(hit.get("category") or "").lower()
                if category in {"highway", "railway", "waterway", ""}:
                    continue
                address = hit.get("address") or {}
                city = _city_from_address(address)
                neighborhood = _neighborhood_from_address(address)
                if city and neighborhood:
                    return self._remember(
                        key,
                        GeoResolution(
                            city=city,
                            state=_uf(address.get("state")),
                            neighborhood=neighborhood,
                            source="geocoder",
                        ),
                    )
        return self._remember(key, None)

    async def reverse(self, latitude: float, longitude: float) -> GeoResolution | None:
        key = f"rev:{latitude:.4f},{longitude:.4f}"
        if key in self._cache:
            return self._cache[key]
        try:
            data = await self._get_json(
                f"{self.NOMINATIM_URL}/reverse",
                {"lat": latitude, "lon": longitude, "format": "jsonv2", "addressdetails": 1},
                nominatim=True,
            )
        except Exception as exc:  # noqa: BLE001
            logger.info("Geocodificação reversa indisponível (%s)", type(exc).__name__)
            return None
        address = (data or {}).get("address") or {}
        city = _city_from_address(address)
        if not city:
            return self._remember(key, None)
        return self._remember(
            key,
            GeoResolution(
                city=city,
                state=_uf(address.get("state")),
                neighborhood=_neighborhood_from_address(address),
                source="reverse",
            ),
        )

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()


__all__ = [
    "GeoLookup",
    "GeoResolution",
    "OpenGeoLookup",
    "extract_cep",
    "extract_coordinates",
    "resolve_neighborhood",
]

