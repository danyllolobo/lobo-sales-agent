/* Lobo AI Sales Agent — Painel administrativo (JavaScript vanilla, sem build). */
"use strict";
(() => {
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const TOKEN_KEY = "lobo_admin_token";
  const THEME_KEY = "lobo_theme";
  const WEEKDAYS = [["mon", "Seg"], ["tue", "Ter"], ["wed", "Qua"], ["thu", "Qui"], ["fri", "Sex"], ["sat", "Sáb"], ["sun", "Dom"]];
  const SEGMENTS = ["generic", "mattress", "pools", "psychology", "dental", "aesthetics", "clinic", "real_estate", "automotive", "education", "law", "retail"];
  const SEGMENT_OPTIONS = [
    ["generic", "Genérico / B2B / Serviços / Agência"],
    ["mattress", "Loja de Colchões & Estofados"],
    ["pools", "Piscinas & Lazer"],
    ["psychology", "Clínica de Psicologia / Saúde Mental"],
    ["dental", "Odontologia & Harmonização"],
    ["aesthetics", "Estética / Dermatologia / Spa"],
    ["clinic", "Clínica Médica / Fisioterapia / Exames"],
    ["real_estate", "Imobiliária / Construtora / Corretores"],
    ["automotive", "Concessionária / Seminovos / Automotivo"],
    ["education", "Educação / Cursos / Infoprodutos"],
    ["law", "Escritório de Advocacia / Jurídico"],
    ["retail", "Varejo Geral / Móveis / Moda / Ótica"],
  ];
  const PLAN_OPTIONS = [
    ["starter", "Plano Essencial — R$ 790/mês (até 800 conversas · 15 itens)"],
    ["pro", "Plano Pro Vendas — R$ 1.690/mês (até 2.500 conversas · Follow-up + CRM)"],
    ["enterprise", "Escala Enterprise — R$ 2.990/mês (até 6.000 conversas · Multi-Filial + ERP)"],
  ];
  const AGENT_GENDER_OPTIONS = [
    ["neutral", "Neutro / Equipe"],
    ["female", "Feminino (consultora / ela)"],
    ["male", "Masculino (consultor / ele)"],
  ];
  const PLAN_SPECS = {
    starter: {
      name: "Plano Essencial",
      subtitle: "Para consultórios e pequenas lojas",
      price: "R$ 790/mês",
      setup: "Setup: R$ 2.500 (única)",
      max_whatsapp_numbers: 1,
      monthly_turn_limit: 800,
      max_catalog_items: 15,
      followup_allowed: false,
      max_followup_steps: 0,
      crm_allowed: false,
      features: ["1 número de WhatsApp", "Até 800 conversas/mês", "Compreensão de áudios", "Catálogo de até 15 itens", "Horário noturno e fins de semana"],
    },
    pro: {
      name: "Plano Pro Vendas",
      subtitle: "Para varejo, clínicas, colchões e piscinas (Mais Recomendado)",
      price: "R$ 1.690/mês",
      setup: "Setup: R$ 4.500 (única)",
      max_whatsapp_numbers: 2,
      monthly_turn_limit: 2500,
      max_catalog_items: null,
      followup_allowed: true,
      max_followup_steps: 4,
      crm_allowed: true,
      features: ["1 a 2 números de WhatsApp", "Até 2.500 conversas/mês", "Compreensão nativa de áudios", "Catálogo completo ilimitado", "Inteligência de frete por bairro", "Régua de follow-up automático (até 4 etapas)", "Integração CRM (Chatwoot / GHL)"],
    },
    enterprise: {
      name: "Escala Enterprise",
      subtitle: "Para franquias e redes com filiais",
      price: "R$ 2.990/mês",
      setup: "Setup: sob consulta",
      max_whatsapp_numbers: 4,
      monthly_turn_limit: 6000,
      max_catalog_items: null,
      followup_allowed: true,
      max_followup_steps: 6,
      crm_allowed: true,
      features: ["Até 4 números / departamentos", "Até 6.000 conversas/mês", "Catálogo completo ilimitado", "Integração com ERP / Estoque / API Externa", "Régua de follow-up completa (até 6 etapas)", "Suporte VIP e SLA prioritário"],
    },
  };
  const FOLLOWUP_STRATEGIES = [
    ["warm_check", "1º Toque — Retomada Quente (Dúvida / Produto)"],
    ["value_reinforce", "Reforço de Valor / Condição (Parcelamento / Agenda)"],
    ["objection_break", "Quebra de Objeção / Reativação Consultiva"],
    ["breakup", "Encerramento Elegante / Break-up (Sem Pressão)"],
  ];
  const DEFAULT_FOLLOWUP_STEPS = [
    { step: 1, delay_minutes: 120, label: "1º Toque — Mesmo Dia (Retomada Quente)", strategy: "warm_check", custom_message: null },
    { step: 2, delay_minutes: 1440, label: "2º Toque — Dia Seguinte (+1 dia)", strategy: "value_reinforce", custom_message: null },
    { step: 3, delay_minutes: 4320, label: "3º Toque — Reativação Consultiva (+3 dias)", strategy: "objection_break", custom_message: null },
    { step: 4, delay_minutes: 10080, label: "4º Toque — Despedida Sem Pressão (+7 dias)", strategy: "breakup", custom_message: null },
  ];
  const LLM_MODELS = [
    "default",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-pro",
    "gemini-3-pro",
    "gemini-4-hydrogen",
    "gemini-4-argon",
    "gpt-6-luna",
    "gpt-6.1-terra",
    "gpt-6.2-sol",
    "gpt-6.2-astra",
  ];
  const LLM_MODEL_OPTIONS = [
    ["default", "Padrão do Sistema (Global)"],
    ["gemini-3.5-flash-lite", "gemini-3.5-flash-lite (Econômico — Melhor Custo-Benefício Gemini)"],
    ["gemini-3.8-flash", "gemini-3.8-flash (Rápido & Equilibrado · Custo Moderado)"],
    ["gemini-2.5-pro", "gemini-2.5-pro (Raciocínio Avançado · Alto Ticket)"],
    ["gemini-3-pro", "gemini-3-pro (Negociação Complexa · Premium)"],
    ["gemini-4-hydrogen", "gemini-4-hydrogen (Rápido & Agêntico · Intermediário)"],
    ["gemini-4-argon", "gemini-4-argon (Máxima Conversão · Premium)"],
    ["gpt-6-luna", "GPT-6 Luna (OpenAI — Ultra Econômico / Alto Volume)"],
    ["gpt-6.1-terra", "GPT-6.1 Terra (OpenAI — Rápido, Visão & Escrita Natural · Intermediário)"],
    ["gpt-6.2-sol", "GPT-6.2 Sol (OpenAI — Agentes em Escala · Intermediário/Pro)"],
    ["gpt-6.2-astra", "GPT-6.2 Astra (OpenAI — Máxima Capacidade · Premium)"],
  ];
  const SALES_INTENSITY_OPTIONS = [
    ["", "Automático do segmento (Recomendado)"],
    ["consultative_assertive", "Consultivo Assertivo (Varejo / Colchões / Piscinas / Imóveis)"],
    ["balanced", "Equilibrado (Serviços / B2B / Odonto / Estética)"],
    ["empathetic_careful", "Acolhedor & Cuidadoso (Psicologia / Clínicas / Saúde / Jurídico)"],
  ];
  const CARD_STYLE_OPTIONS = [
    ["auto", "Automático por nicho (Recomendado)"],
    ["retail_showcase", "Vitrine Varejo (retail_showcase — emojis, combo e parcelas)"],
    ["service_clean", "Serviço / Clínica (service_clean — limpo e acolhedor)"],
    ["conversational", "Conversacional puro (sem card estruturado)"],
  ];
  const INTEGRATION_ICONS = { gemini: "sparkles", openai: "mic", waha: "message-circle", astracalls: "phone", chatwoot: "messages", ghl: "workflow" };

  const SELECTED_TENANT_KEY = "lobo_selected_tenant";
  const SELECTED_SECTION_KEY = "lobo_selected_section";
  const SERVICE_ONLY_SEGMENTS = new Set(["psychology", "dental", "aesthetics", "clinic", "law", "education", "generic"]);
  const SECTION_MAP = {
    overview: "tn-sec-overview",
    general: "tn-sec-geral",
    geral: "tn-sec-geral",
    settings: "tn-sec-geral",
    prompt: "tn-sec-prompt",
    prompts: "tn-sec-prompt",
    "follow-up": "tn-sec-followup",
    followup: "tn-sec-followup",
    catalog: "tn-sec-catalogo",
    catalogo: "tn-sec-catalogo",
    delivery: "tn-sec-entregas",
    entregas: "tn-sec-entregas",
    business: "tn-sec-negocio",
    negocio: "tn-sec-negocio",
    calendar: "tn-sec-agenda",
    agenda: "tn-sec-agenda",
  };
  const SECTION_CANONICAL = {
    "tn-sec-overview": "overview",
    "tn-sec-geral": "general",
    "tn-sec-prompt": "prompt",
    "tn-sec-followup": "follow-up",
    "tn-sec-catalogo": "catalog",
    "tn-sec-entregas": "delivery",
    "tn-sec-negocio": "business",
    "tn-sec-agenda": "calendar",
  };

  const S = {
    overview: null,
    tenants: [],
    sandbox: null,
    integrations: {},
    tenant: null,
    draft: null,
    promptState: null,
    fuBoard: null,
    kanbanDiscover: {},
    fuFilter: { view: "both", q: "", step: "all", state: "all", sort: "next_exec", page: 1, pageSize: 10 },
    showServiceDelivery: false,
    routeTenantId: null,
    activeSection: "overview",
    dirty: false,
    jsonError: null,
    authPrompted: false,
    pg: { queue: [], firstAt: 0, lastAt: 0, timer: null, busy: false, chats: {} },
    cvTimer: null,
  };

  // ------------------------------------------------------------------ utils
  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const clone = (o) => (o === undefined ? undefined : JSON.parse(JSON.stringify(o)));
  const brl = (v) => (v === null || v === undefined || v === "" ? "—" : Number(v).toLocaleString("pt-BR", { style: "currency", currency: "BRL" }));
  const nowTime = () => new Date().toLocaleTimeString("pt-BR", { hour: "2-digit", minute: "2-digit" });
  const mmss = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(Math.max(0, s % 60)).padStart(2, "0")}`;
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  // Ícone SVG do sprite de index.html (puramente visual; decorativo para leitores de tela)
  const ico = (name, cls = "") => `<svg class="ico${cls ? ` ${cls}` : ""}" aria-hidden="true" focusable="false"><use href="#i-${name}"></use></svg>`;

  function relTime(iso) {
    const diff = (Date.now() - new Date(iso).getTime()) / 1000;
    if (!isFinite(diff)) return "—";
    if (diff < 60) return "agora";
    if (diff < 3600) return `há ${Math.floor(diff / 60)} min`;
    if (diff < 86400) return `há ${Math.floor(diff / 3600)} h`;
    return new Date(iso).toLocaleString("pt-BR", { dateStyle: "short", timeStyle: "short" });
  }

  function md(text) {
    // Escapa primeiro; só então aplica um markdown mínimo (negrito estilo WhatsApp/Markdown, código, quebras).
    return esc(text)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+?)`/g, "<code>$1</code>")
      .replace(/(^|[\s(])\*(?!\s)(.+?)\*(?=[\s).,!?:]|$)/g, "$1<strong>$2</strong>")
      .replace(/\n/g, "<br>");
  }

  function jsonHtml(value) {
    const s = JSON.stringify(value, null, 2) ?? "null";
    const re = /("(?:\\.|[^"\\])*")(\s*:)?|\b(true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g;
    let out = "", last = 0, m;
    while ((m = re.exec(s))) {
      out += esc(s.slice(last, m.index));
      const cls = m[1] ? (m[2] ? "k" : "s") : m[3] ? "b" : "n";
      out += `<span class="${cls}">${esc(m[1] || m[0])}</span>${m[2] ? esc(m[2]) : ""}`;
      last = re.lastIndex;
    }
    return out + esc(s.slice(last));
  }

  function parseMoney(raw) {
    let v = String(raw ?? "").trim().replace(/R\$|\s/g, "");
    if (!v) return null;
    if (v.includes(",")) v = v.replace(/\./g, "").replace(",", ".");
    const n = Number(v);
    return isFinite(n) ? n.toFixed(2) : raw;
  }

  // ------------------------------------------------------------------ toasts
  function toast(kind, title, msg = "", ms = null) {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.innerHTML = `<span class="t-icon">${ico(kind === "ok" ? "check-circle" : "x-circle")}</span>
      <div class="t-body"><div class="t-title">${esc(title)}</div>${msg ? `<div class="t-msg">${esc(msg)}</div>` : ""}</div>
      ${ms !== null ? `<span class="t-ms">${esc(ms)} ms</span>` : ""}`;
    $("#toasts").appendChild(el);
    const ttl = kind === "ok" ? 3800 : 7000;
    setTimeout(() => { el.classList.add("leaving"); setTimeout(() => el.remove(), 260); }, ttl);
    el.addEventListener("click", () => el.remove());
  }

  // ------------------------------------------------------------------ API
  function detailOf(data, status) {
    if (!data) return `HTTP ${status}`;
    const d = data.detail;
    if (typeof d === "string") return d;
    if (Array.isArray(d) && d.length) {
      const e = d[0];
      const loc = (e.loc || []).filter((p) => p !== "body").join(".");
      return `${loc ? loc + ": " : ""}${e.msg || "inválido"}${d.length > 1 ? ` (+${d.length - 1})` : ""}`;
    }
    return `HTTP ${status}`;
  }

  async function api(method, path, body) {
    const t0 = performance.now();
    const headers = { Accept: "application/json" };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    const token = localStorage.getItem(TOKEN_KEY);
    if (token) headers["X-Admin-Token"] = token;
    let res;
    try {
      res = await fetch(path, { method, headers, body: body !== undefined ? JSON.stringify(body) : undefined });
    } catch (e) {
      return { ok: false, status: 0, ms: Math.round(performance.now() - t0), error: "Servidor inacessível (falha de rede)." };
    }
    const ms = Math.round(performance.now() - t0);
    let data = null;
    try { data = await res.json(); } catch (e) { /* corpo vazio */ }
    if (!res.ok) {
      if (res.status === 401 && !S.authPrompted) { S.authPrompted = true; openAuth(); }
      return { ok: false, status: res.status, ms, data, error: detailOf(data, res.status) };
    }
    return { ok: true, status: res.status, ms, data };
  }

  /** Executa uma ação com spinner no botão e toast de sucesso/erro com latência. */
  async function act(btn, okTitle, fn, { okMsg = "", errTitle = null, silentOk = false } = {}) {
    if (btn) { btn.disabled = true; btn.classList.add("loading"); }
    try {
      const r = await fn();
      if (r.ok) { if (!silentOk) toast("ok", okTitle, typeof okMsg === "function" ? okMsg(r.data) : okMsg, r.ms); }
      else toast("err", errTitle || `Erro: ${okTitle.replace(/^[^\wÀ-ú]+/, "")}`, r.error, r.ms);
      return r;
    } finally {
      if (btn) { btn.disabled = false; btn.classList.remove("loading"); }
    }
  }

  // ------------------------------------------------------------------ tema
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem(THEME_KEY, theme);
  }
  $("#btn-theme").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    applyTheme(next);
    toast("ok", next === "dark" ? "Tema escuro ativado" : "Tema claro ativado");
  });

  // ------------------------------------------------------------------ auth
  function openAuth() {
    const dlg = $("#dlg-auth");
    $("input[name=token]", dlg).value = localStorage.getItem(TOKEN_KEY) || "";
    if (!dlg.open) dlg.showModal();
  }
  $("#btn-auth").addEventListener("click", openAuth);
  $("#form-auth").addEventListener("submit", (ev) => {
    const action = ev.submitter?.value;
    if (action === "clear") { localStorage.removeItem(TOKEN_KEY); toast("ok", "Token removido deste navegador"); }
    else if (action === "save") {
      const v = $("#form-auth input[name=token]").value.trim();
      if (v) localStorage.setItem(TOKEN_KEY, v);
      toast("ok", "Token salvo", "Recarregando dados do painel…");
    } else return;
    S.authPrompted = false;
    boot();
  });

  // ------------------------------------------------------------------ abas
  const loaders = {
    sandbox: () => loadSandbox(),
    engine: () => loadEngine(),
    playground: () => renderChat(),
    tenants: (tenantId = null, opts = {}) => {
      const targetId = (tenantId && S.tenants.some((t) => t.tenant_id === tenantId))
        ? tenantId
        : $("#tn-select").value;
      const loadedId = S.tenant?.tenant?.tenant_id;
      if (targetId && (!S.draft || loadedId !== targetId)) {
        return loadTenant(targetId, opts);
      }
      if (opts.section) {
        S.activeSection = opts.section;
        scrollToActiveSection({ instant: !!opts.fromPopState });
      }
      syncBrowserUrl({ push: false });
      return null;
    },
    conversations: () => loadConversations(),
    webhooks: () => loadWebhooks(),
  };

  // ------------------------------------------------------------------ motor global do agente (Kernel + régua)
  const FU_STRATEGY_LABEL = Object.fromEntries(FOLLOWUP_STRATEGIES.map(([k, v]) => [k, v.split(" (")[0]]));
  const FU_SKIP_LABEL = {
    followup_disabled: "régua desligada no cliente",
    waiting_ai_not_lead: "aguardando a IA responder o lead",
    ai_paused: "IA pausada (humano atendendo)",
    max_attempts_reached: "régua concluída (movido p/ Nutrição)",
    moved_to_nurturing: "movido para Nutrição",
    status_nurturing: "em Nutrição (fora do follow-up ativo)",
    plan_not_allowed: "plano sem follow-up",
    tenant_inactive: "cliente inativo",
    send_error: "falha de envio",
  };
  async function loadEngine() {
    if (!S.kernelLoaded) {
      const k = await api("GET", "/api/admin/kernel");
      if (k.ok) {
        S.kernelLoaded = true;
        $("#kn-text").textContent = k.data.kernel;
        $("#kn-meta").textContent = `somente leitura · ${k.data.chars.toLocaleString("pt-BR")} caracteres`;
        $("#kn-blocks").innerHTML = k.data.blocks.map((b) => `<span class="chip">${esc(b)}</span>`).join("");
      } else {
        $("#kn-text").textContent = `Falha ao carregar o Kernel: ${k.error}`;
      }
    }
    await loadFollowupStatus();
  }
  async function loadFollowupStatus(btn) {
    const r = btn ? await act(btn, "Fila de follow-up atualizada", () => api("GET", "/api/admin/followup/status"), { silentOk: true })
      : await api("GET", "/api/admin/followup/status");
    if (!r.ok) { $("#fu-sched-body").textContent = r.error; return; }
    const sc = r.data.scheduler || {};
    const chip = $("#fu-sched-chip");
    chip.className = `chip ${sc.running ? "chip-ok" : "chip-err"}`;
    chip.textContent = sc.running ? `automática · a cada ${Math.round(sc.interval_seconds)}s` : "agendador parado";
    const last = sc.last_run_at ? `${relTime(sc.last_run_at)} (${sc.last_result?.evaluated ?? 0} conversas avaliadas)` : "ainda não rodou";
    const reasons = Object.entries(r.data.skipped_reasons || {}).filter(([k]) => k !== "delay_not_reached")
      .map(([k, n]) => `${n}× ${esc(FU_SKIP_LABEL[k] || k)}`).join(" · ");
    $("#fu-sched-body").innerHTML = `
      <div class="stats">
        <div class="stat"><span class="stat-label">Última varredura</span><strong class="stat-value">${esc(last)}</strong></div>
        <div class="stat"><span class="stat-label">Enviados desde que o servidor subiu</span><strong class="stat-value">${esc(sc.total_sent ?? 0)}</strong></div>
      </div>
      ${sc.last_error ? `<div class="notice notice-warn">${ico("alert")}Último erro: ${esc(sc.last_error)}</div>` : ""}
      ${reasons ? `<p class="muted">Fora da fila agora: ${reasons}</p>` : ""}
      <p class="muted">Cada cliente liga a régua e define as etapas em <a href="#tenants" data-goto-tab="tenants">Clientes &amp; Catálogo</a>. O tempo de cada etapa conta a partir da última mensagem enviada.</p>`;
    const q = r.data.queue || [];
    $("#fu-queue").innerHTML = q.length ? q.map((it) => `
      <div class="list-item">
        <div class="grow"><strong>${esc(it.name || it.phone_masked)}</strong> <span class="muted small mono">${esc(it.tenant_id)}</span>
          <div class="muted small">${esc(it.attempt)}º toque · ${esc(FU_STRATEGY_LABEL[it.strategy] || it.strategy || "")}</div></div>
        <span class="chip ${it.due_in_minutes <= 0 ? "chip-warn" : ""}">${it.due_in_minutes <= 0 ? "envia na próxima varredura" : `${ico("clock")}em ${fmtMinutes(it.due_in_minutes)}`}</span>
      </div>`).join("") : `<div class="empty">${ico("check-circle", "ico-lg")}Nenhum lead aguardando follow-up agora.</div>`;
  }
  function fmtMinutes(m) {
    if (m < 60) return `${Math.ceil(m)} min`;
    if (m < 1440) return `${Math.round(m / 60)} h`;
    return `${Math.round(m / 1440)} dia(s)`;
  }
  function parseRouteFromLocation() {
    const path = window.location.pathname || "/";
    const hashRaw = (window.location.hash || "").replace(/^#/, "");
    // 1. Verifica URL path permanente: /clients/:tenantId/:section? ou /admin/clients/:tenantId/:section?
    const pathMatch = path.match(/^\/(?:admin\/)?clients\/([a-z0-9][a-z0-9_-]*)(?:\/([a-z0-9_-]+))?\/?$/i);
    if (pathMatch) {
      const tId = decodeURIComponent(pathMatch[1]).toLowerCase();
      const rawSec = (pathMatch[2] || "overview").toLowerCase();
      const secDom = SECTION_MAP[rawSec] || "tn-sec-overview";
      return { tab: "tenants", tenantId: tId, section: SECTION_CANONICAL[secDom] || "overview" };
    }
    // 2. Verifica hash estruturado: #clients/:tenantId/:section? ou #tenants/:tenantId/:section?
    const hashMatch = hashRaw.match(/^(?:clients|tenants)\/([a-z0-9][a-z0-9_-]*)(?:\/([a-z0-9_-]+))?$/i);
    if (hashMatch) {
      const tId = decodeURIComponent(hashMatch[1]).toLowerCase();
      const rawSec = (hashMatch[2] || "overview").toLowerCase();
      const secDom = SECTION_MAP[rawSec] || "tn-sec-overview";
      return { tab: "tenants", tenantId: tId, section: SECTION_CANONICAL[secDom] || "overview" };
    }
    // 3. Verifica hash com query string: #tenants?client=vizzu&section=follow-up
    if (hashRaw.startsWith("tenants?") || hashRaw.startsWith("clients?")) {
      const qIdx = hashRaw.indexOf("?");
      const params = new URLSearchParams(hashRaw.slice(qIdx + 1));
      const tId = (params.get("client") || params.get("tenant") || "").trim().toLowerCase() || null;
      const rawSec = (params.get("section") || "overview").toLowerCase();
      const secDom = SECTION_MAP[rawSec] || "tn-sec-overview";
      return { tab: "tenants", tenantId: tId, section: SECTION_CANONICAL[secDom] || "overview" };
    }
    // 4. Aba simples (#sandbox, #engine, #playground, #tenants, #conversations, #webhooks)
    const tabName = loaders[hashRaw] ? hashRaw : "sandbox";
    const savedTenant = localStorage.getItem(SELECTED_TENANT_KEY) || null;
    const savedSec = localStorage.getItem(SELECTED_SECTION_KEY) || "overview";
    return { tab: tabName, tenantId: savedTenant, section: savedSec };
  }

  function updatePermalinkLabel() {
    const lbl = $("#tn-permalink-label");
    if (!lbl) return;
    const tId = S.tenant?.tenant?.tenant_id || $("#tn-select")?.value || S.routeTenantId || "";
    const sec = S.activeSection || "overview";
    lbl.textContent = tId ? `/clients/${tId}/${sec}` : "Link permanente";
  }

  function syncBrowserUrl({ push = false } = {}) {
    const tab = currentTab();
    if (tab === "tenants") {
      const tId = S.tenant?.tenant?.tenant_id || $("#tn-select")?.value || S.routeTenantId;
      const sec = S.activeSection || "overview";
      if (tId) {
        try {
          localStorage.setItem(SELECTED_TENANT_KEY, tId);
          localStorage.setItem(SELECTED_SECTION_KEY, sec);
        } catch (e) { }
        const targetUrl = `/clients/${encodeURIComponent(tId)}/${encodeURIComponent(sec)}`;
        if (window.location.pathname + window.location.hash !== targetUrl) {
          if (push) history.pushState({ tab: "tenants", tenantId: tId, section: sec }, "", targetUrl);
          else history.replaceState({ tab: "tenants", tenantId: tId, section: sec }, "", targetUrl);
        }
        updatePermalinkLabel();
        return;
      }
    }
    const targetHash = `/#${tab}`;
    if (window.location.pathname !== "/" || window.location.hash !== `#${tab}`) {
      if (push) history.pushState({ tab }, "", targetHash);
      else history.replaceState({ tab }, "", targetHash);
    }
  }

  const currentTab = () => ($(".tab.active")?.dataset.tab || "sandbox");

  function activateTab(name, { push = false, tenantId = null, section = null, fromPopState = false } = {}) {
    if (!loaders[name]) name = "sandbox";
    if (name === "tenants") {
      if (tenantId && S.tenants.some((t) => t.tenant_id === tenantId)) {
        S.routeTenantId = tenantId;
        if ($("#tn-select")) $("#tn-select").value = tenantId;
      }
      if (section) S.activeSection = section;
    }
    $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
    $$(".pane").forEach((p) => p.classList.toggle("active", p.id === `tab-${name}`));
    $("#tn-savebar").classList.toggle("show", name === "tenants" && !!S.draft);
    syncBrowserUrl({ push: push && !fromPopState });
    if (name === "tenants") {
      loaders.tenants(S.routeTenantId || $("#tn-select").value, {
        section: S.activeSection,
        pushUrl: false,
        fromPopState,
      });
    } else {
      loaders[name]();
    }
  }
  $$(".tab").forEach((t) => t.addEventListener("click", () => activateTab(t.dataset.tab, { push: true })));

  document.addEventListener("click", (ev) => {
    const a = ev.target.closest("[data-goto-tab]");
    if (a) { ev.preventDefault(); activateTab(a.dataset.gotoTab, { push: true }); }
  });
  $("#fu-sched-refresh").addEventListener("click", (ev) => loadFollowupStatus(ev.currentTarget));

    // ------------------------------------------------------------------ overview
    async function loadOverview() {
      const r = await api("GET", "/api/admin/overview");
      if (!r.ok) { toast("err", "Falha ao carregar o painel", r.error, r.ms); return false; }
      S.overview = r.data;
      S.tenants = r.data.tenants;
      const env = r.data.environment;
      $("#env-badge").className = `badge ${env === "production" ? "badge-ok" : "badge-info"}`;
      $("#env-badge").textContent = `ambiente: ${env}`;
      $("#version-badge").textContent = `v${r.data.version}`;
      $("#auth-warning").classList.toggle("hidden", !!r.data.auth_required);
      setSandboxBadge(r.data.sandbox_active);
      r.data.integrations.forEach((i) => { S.integrations[i.name] = { ...(S.integrations[i.name] || {}), ...i }; });
      fillTenantSelects();
      renderIntegrations();
      return true;
    }

    function setSandboxBadge(active) {
      const b = $("#sandbox-badge");
      b.className = `badge ${active ? "badge-warn" : "badge-ok"}`;
      b.textContent = active ? "Sandbox ativo" : "Produção aberta";
    }

    function fillTenantSelects() {
      const opts = S.tenants.map((t) => `<option value="${esc(t.tenant_id)}">${esc(t.display_name)}${t.active ? "" : " (inativo)"}</option>`).join("");
      const preferredTenant = S.routeTenantId || localStorage.getItem(SELECTED_TENANT_KEY) || "";
      const fallback = S.tenants.find((t) => t.tenant_id === "companhia-dos-sonhos") ? "companhia-dos-sonhos" : S.tenants[0]?.tenant_id;
      $$(".tenant-select").forEach((sel) => {
        const prev = sel.value;
        sel.innerHTML = opts;
        if (sel.id === "tn-select" && S.tenants.some((t) => t.tenant_id === preferredTenant)) {
          sel.value = preferredTenant;
        } else if (S.tenants.some((t) => t.tenant_id === prev)) {
          sel.value = prev;
        } else if (sel.id === "ts-tenant" && S.tenants.some((t) => t.tenant_id === "loboads")) {
          sel.value = "loboads";
        } else {
          sel.value = fallback || "";
        }
      });
      const cv = $("#cv-tenant");
      const prevCv = cv.value;
      cv.innerHTML = `<option value="">Todos os clientes</option>${opts}`;
      cv.value = prevCv;
      syncPlaygroundTenant();
      syncSendTenant();
    }
    const tenantSummary = (id) => S.tenants.find((t) => t.tenant_id === id);

    // ================================================================== ABA 1 — SANDBOX
    async function loadSandbox() {
      const r = await api("GET", "/api/admin/sandbox");
      if (!r.ok) { toast("err", "Falha ao carregar o Sandbox", r.error, r.ms); return; }
      S.sandbox = r.data;
      renderSandbox();
    }

    function renderSandbox() {
      const sb = S.sandbox;
      if (!sb) return;
      const cfg = sb.config;
      setSandboxBadge(sb.active);
      $("#sandbox-enabled").checked = cfg.enabled;
      $("#sandbox-switch-wrap").classList.toggle("forced", sb.forced_by_environment && !cfg.enabled);
      const title = sb.active ? "Modo Sandbox seguro (ativo)" : "Modo Produção aberto (atende todos)";
      $("#sandbox-switch-title").textContent = title;
      $("#sandbox-switch-sub").textContent = sb.active
        ? (!cfg.enabled && sb.forced_by_environment
          ? "Switch desligado, mas a trava segue ativa por estar fora de produção."
          : "A IA só responde números liberados, sessões de teste ou quem enviar a palavra-chave.")
        : "A IA responde QUALQUER contato que escrever para o número conectado.";
      const chip = $("#sandbox-state-chip");
      chip.className = `chip ${sb.active ? "chip-warn" : "chip-ok"}`;
      chip.textContent = sb.active ? "PROTEGIDO" : "ABERTO";
      $("#sandbox-forced").classList.toggle("hidden", !sb.forced_by_environment);
      $("#sandbox-env").textContent = sb.environment;
      if (document.activeElement?.closest?.(".card-hero .form-grid") == null) {
        $("#sandbox-triggers").value = cfg.trigger_keywords.join(", ");
        $("#sandbox-stops").value = cfg.stop_keywords.join(", ");
        $("#sandbox-ttl").value = cfg.session_ttl_minutes;
        const sil = cfg.debounce_silence_seconds ?? S.overview?.debounce?.silence_seconds ?? 8;
        const win = cfg.debounce_max_window_seconds ?? S.overview?.debounce?.max_window_seconds ?? 20;
        const silEl = $("#sandbox-silence");
        const winEl = $("#sandbox-max-window");
        if (silEl) {
          silEl.value = sil;
          const lbl = $("#sandbox-silence-val");
          if (lbl) lbl.textContent = `${sil}s`;
        }
        if (winEl) {
          winEl.value = win;
          const lbl = $("#sandbox-max-window-val");
          if (lbl) lbl.textContent = `${win}s`;
        }
        const splitEl = $("#sandbox-split-messages");
        if (splitEl) splitEl.checked = cfg.split_messages !== false;
        const modelEl = $("#sandbox-llm-model");
        if (modelEl) modelEl.value = cfg.llm_model || S.overview?.gemini_model || "gemini-3.8-flash";
      }
      const phones = cfg.allowed_phones.map((p) => `<span class="chip chip-info">${ico("smartphone")}<span class="mono">${esc(p)}</span><button type="button" data-phone="${esc(p)}" title="Remover" aria-label="Remover ${esc(p)} da whitelist">×</button></span>`);
      const seeds = sb.seed_phones.map((p) => `<span class="chip chip-lock" title="Definido em SANDBOX_ALLOWED_PHONES (.env)"><span class="mono">${esc(p)}</span> · .env</span>`);
      $("#sandbox-phones").innerHTML = phones.concat(seeds).join("") || `<div class="empty">${ico("smartphone", "ico-lg")}Nenhum número liberado ainda.</div>`;
      renderSessions();
    }

    function renderSessions() {
      const sessions = S.sandbox?.sessions || [];
      $("#sandbox-sessions").innerHTML = sessions.length
        ? sessions.map((s, i) => `
        <div class="list-item">
          <span class="chip chip-ok">ATIVA</span>
          <div class="grow"><strong class="mono">${esc(s.phone)}</strong><div class="muted small">${esc(tenantSummary(s.tenant_id)?.display_name || s.tenant_id)}</div></div>
          <span class="mono small countdown" title="Tempo restante">${ico("clock")}<span data-countdown="${i}">${mmss(s.expires_in_seconds)}</span></span>
          <button class="btn btn-danger btn-sm" data-end-session="${i}">${ico("rotate-ccw")}Encerrar / Resetar</button>
        </div>`).join("")
        : `<div class="empty">${ico("clock", "ico-lg")}<span>Nenhuma sessão de teste ativa. Envie <code>${esc(S.sandbox?.config.trigger_keywords[0] || "/lobo")}</code> no WhatsApp para abrir uma.</span></div>`;
    }

    setInterval(() => {
      const sessions = S.sandbox?.sessions;
      if (!sessions?.length) return;
      let expired = false;
      sessions.forEach((s, i) => {
        s.expires_in_seconds -= 1;
        if (s.expires_in_seconds <= 0) expired = true;
        const el = $(`[data-countdown="${i}"]`);
        if (el) el.textContent = mmss(s.expires_in_seconds);
      });
      if (expired) { S.sandbox.sessions = sessions.filter((s) => s.expires_in_seconds > 0); renderSessions(); }
    }, 1000);

    $("#sandbox-enabled").addEventListener("change", async (ev) => {
      const enabled = ev.target.checked;
      if (!enabled && S.sandbox && !S.sandbox.forced_by_environment
        && !confirm("Abrir o atendimento para TODOS os contatos do número conectado?\n\nA IA passará a responder clientes reais.")) {
        ev.target.checked = true;
        return;
      }
      const r = await act(null, enabled ? "Sandbox ativado" : "Modo produção salvo", () => api("PUT", "/api/admin/sandbox", { enabled }),
        { okMsg: (d) => (d.forced_by_environment && !enabled ? "Fora de produção a trava continua ativa." : "") });
      if (r.ok) { S.sandbox = r.data; } else { ev.target.checked = !enabled; }
      renderSandbox();
    });

    $("#sandbox-silence")?.addEventListener("input", (ev) => {
      const v = Number(ev.target.value);
      const lbl = $("#sandbox-silence-val");
      if (lbl) lbl.textContent = `${v}s`;
      const winEl = $("#sandbox-max-window");
      if (winEl && Number(winEl.value) <= v) {
        const next = Math.min(60, v + 5);
        winEl.value = next;
        const wLbl = $("#sandbox-max-window-val");
        if (wLbl) wLbl.textContent = `${next}s`;
      }
    });

    $("#sandbox-max-window")?.addEventListener("input", (ev) => {
      const v = Number(ev.target.value);
      const lbl = $("#sandbox-max-window-val");
      if (lbl) lbl.textContent = `${v}s`;
    });

    $("#btn-save-sandbox").addEventListener("click", async (ev) => {
      const split = (v) => v.split(/[,\s]+/).map((x) => x.trim()).filter(Boolean);
      const sil = Number($("#sandbox-silence")?.value || 8);
      let win = Number($("#sandbox-max-window")?.value || 20);
      if (win <= sil) win = Math.min(60, sil + 2);
      const body = {
        trigger_keywords: split($("#sandbox-triggers").value),
        stop_keywords: split($("#sandbox-stops").value),
        session_ttl_minutes: Number($("#sandbox-ttl").value),
        debounce_silence_seconds: sil,
        debounce_max_window_seconds: win,
        split_messages: $("#sandbox-split-messages") ? $("#sandbox-split-messages").checked : true,
        llm_model: $("#sandbox-llm-model") ? $("#sandbox-llm-model").value : "gemini-3.8-flash",
      };
      const r = await act(ev.currentTarget, "Regras do Sandbox, Debounce e Modelo salvas", () => api("PUT", "/api/admin/sandbox", body));
      if (r.ok) {
        S.sandbox = r.data;
        if (S.overview) {
          if (S.overview.debounce) {
            S.overview.debounce.silence_seconds = sil;
            S.overview.debounce.max_window_seconds = win;
          }
          if (body.llm_model) S.overview.gemini_model = body.llm_model;
        }
        renderSandbox();
        if (S.tenant) renderTenant();
      }
    });

    $("#form-phone").addEventListener("submit", async (ev) => {
      ev.preventDefault();
      const phone = $("#sandbox-phone").value.replace(/\D/g, "");
      if (!phone) { toast("err", "Informe um telefone", "Formato: DDI + DDD + número, ex.: 5591988887777"); return; }
      const r = await act(ev.submitter, "Número liberado na whitelist", () => api("POST", "/api/admin/sandbox/phones", { phone }), { okMsg: phone });
      if (r.ok) { S.sandbox = r.data; $("#sandbox-phone").value = ""; renderSandbox(); }
    });

    $("#sandbox-phones").addEventListener("click", async (ev) => {
      const btn = ev.target.closest("button[data-phone]");
      if (!btn) return;
      const phone = btn.dataset.phone;
      const r = await act(btn, "Número removido da whitelist", () => api("DELETE", `/api/admin/sandbox/phones/${encodeURIComponent(phone)}`), { okMsg: phone });
      if (r.ok) { S.sandbox = r.data; renderSandbox(); }
    });

    $("#sandbox-sessions").addEventListener("click", async (ev) => {
      const btn = ev.target.closest("button[data-end-session]");
      if (!btn) return;
      const s = S.sandbox.sessions[Number(btn.dataset.endSession)];
      const r = await act(btn, "Sessão encerrada e memória resetada",
        () => api("DELETE", `/api/admin/sandbox/sessions/${encodeURIComponent(s.tenant_id)}/${encodeURIComponent(s.phone)}`), { okMsg: s.phone });
      if (r.ok) { S.sandbox = r.data; renderSandbox(); }
    });
    $("#btn-refresh-sandbox").addEventListener("click", async (ev) => {
      await act(ev.currentTarget, "Sandbox atualizado", async () => { const r = await api("GET", "/api/admin/sandbox"); if (r.ok) { S.sandbox = r.data; renderSandbox(); } return r; });
    });

    // ------------------------------------------------------------------ integrações
    function renderIntegrations() {
      const order = ["gemini", "openai", "waha", "astracalls", "chatwoot", "ghl"];
      $("#integrations").innerHTML = order.filter((n) => S.integrations[n]).map((n) => {
        const it = S.integrations[n];
        let badge;
        if (it.status === "ok") badge = `<span class="badge badge-ok">Sucesso · <span class="num">${esc(it.latency_ms)} ms</span></span>`;
        else if (it.status === "error") badge = `<span class="badge badge-err">Erro</span>`;
        else if (!it.configured) badge = `<span class="badge badge-ghost">Não configurado</span>`;
        else badge = `<span class="badge badge-ghost">Configurado · não testado</span>`;
        const detail = it.detail || (it.configured ? "Clique em testar para verificar a conexão real." : "Credenciais ausentes no ambiente.");
        return `<div class="integration ${esc(it.status || "")}" data-integration="${esc(n)}">
        <div class="integration-head">
          <div class="integration-icon">${ico(INTEGRATION_ICONS[n] || "plug")}</div>
          <div class="integration-title"><strong>${esc(it.label)}</strong><small title="${esc(it.target || "")}">${esc(it.target || "—")}</small></div>
        </div>
        ${badge}
        <div class="integration-detail">${esc(detail)}</div>
        <button class="btn btn-sm" data-test="${esc(n)}">${ico("zap")}Testar conexão</button>
      </div>`;
      }).join("");
    }

    function applyIntegrationResult(res) {
      S.integrations[res.name] = { ...(S.integrations[res.name] || {}), ...res };
    }

    $("#integrations").addEventListener("click", async (ev) => {
      const btn = ev.target.closest("button[data-test]");
      if (!btn) return;
      const name = btn.dataset.test;
      btn.disabled = true; btn.classList.add("loading");
      const r = await api("POST", `/api/admin/integrations/${name}/test`);
      if (!r.ok) { toast("err", "Falha ao testar integração", r.error, r.ms); renderIntegrations(); return; }
      applyIntegrationResult(r.data);
      renderIntegrations();
      toast(r.data.ok ? "ok" : "err", `${r.data.label}: ${r.data.ok ? "SUCESSO" : r.data.status === "not_configured" ? "não configurado" : "ERRO"}`, r.data.detail, r.data.latency_ms);
    });

    $("#btn-test-all").addEventListener("click", async (ev) => {
      const btn = ev.currentTarget;
      btn.disabled = true; btn.classList.add("loading");
      const r = await api("POST", "/api/admin/integrations/test-all");
      btn.disabled = false; btn.classList.remove("loading");
      if (!r.ok) { toast("err", "Falha ao testar integrações", r.error, r.ms); return; }
      r.data.forEach(applyIntegrationResult);
      renderIntegrations();
      const ok = r.data.filter((x) => x.ok).length;
      toast(ok === r.data.length ? "ok" : "err", `${ok}/${r.data.length} integrações com sucesso`,
        r.data.filter((x) => !x.ok).map((x) => `${x.label}: ${x.detail}`).join(" · "), r.ms);
    });

    // ================================================================== ABA 2 — PLAYGROUND
    const pgKey = () => `${$("#pg-tenant").value}|${$("#pg-phone").value.replace(/\D/g, "")}`;
    const pgChat = () => (S.pg.chats[pgKey()] ||= []);

    function syncPlaygroundTenant() {
      const t = tenantSummary($("#pg-tenant").value);
      if (!t) return;
      $("#pg-chat-title").textContent = t.display_name;
      $("#pg-chat-sub").textContent = `${t.segment} · simulação isolada (sem WhatsApp/CRM reais)`;
      const silence = t.debounce_silence_seconds ?? S.overview?.debounce?.silence_seconds ?? 4;
      $("#pg-silence").value = silence;
      const engine = $("#pg-engine");
      engine.querySelector('option[value="gemini"]').disabled = !S.overview?.playground_gemini_available;
      if (engine.value === "gemini" && !S.overview?.playground_gemini_available) engine.value = "deterministic";
      renderChat();
    }
    $("#pg-tenant").addEventListener("change", syncPlaygroundTenant);
    $("#pg-phone").addEventListener("change", renderChat);

    function renderChat() {
      const chat = pgChat();
      const body = $("#pg-chat");
      body.innerHTML = chat.length
        ? chat.map((m) => {
          if (m.role === "system") return `<div class="bubble system">${esc(m.text)}</div>`;
          const cls = `bubble ${m.role === "lead" ? "out" : "in"}${m.pending ? " pending" : ""}${m.handoff ? " handoff" : ""}`;
          const tick = m.role === "lead" ? (m.pending ? ico("clock") : " ✓✓") : "";
          const mediaHtml = m.media_plan
            ? `<div class="pg-media-strip">
                ${(m.media_plan.images || []).map((u) => `<img class="pg-media-thumb" src="${esc(u)}" alt="Imagem do item">`).join("")}
                ${(m.media_plan.videos || []).map(() => `<span class="pg-media-badge">${ico("play")}Vídeo</span>`).join("")}
                ${(m.media_plan.videos || []).length ? `<span class="pg-media-badge">⏱️ Pausa ${esc(m.media_plan.video_wait_seconds ?? 6)}s → Card</span>` : ""}
              </div>`
            : "";
          return `<div class="${cls}">${mediaHtml}${md(m.text)}<span class="meta">${esc(m.time)}${tick}</span></div>`;
        }).join("") + (S.pg.busy ? `<div class="typing"><span></span><span></span><span></span></div>` : "")
        : `<div class="bubble system">Converse como se fosse o lead. Mensagens enviadas em sequência são agrupadas pelo debounce em 1 único turno.</div>`;
      body.scrollTop = body.scrollHeight;
    }

    function pgEnqueue(text) {
      const now = Date.now();
      if (!S.pg.queue.length) S.pg.firstAt = now;
      S.pg.lastAt = now;
      S.pg.queue.push(text);
      pgChat().push({ role: "lead", text, time: nowTime(), pending: true });
      renderChat();
      startDebounce();
    }

    function startDebounce() {
      $("#pg-debounce").classList.add("show");
      if (S.pg.timer) return;
      S.pg.timer = setInterval(() => {
        const silence = Math.max(1, Number($("#pg-silence").value) || 4) * 1000;
        const t = tenantSummary($("#pg-tenant").value);
        const maxWin = (t?.debounce_max_window_seconds ?? S.overview?.debounce?.max_window_seconds ?? 10) * 1000;
        const deadline = Math.min(S.pg.lastAt + silence, S.pg.firstAt + maxWin);
        const remaining = deadline - Date.now();
        $("#pg-debounce-fill").style.width = `${Math.max(0, Math.min(100, (remaining / silence) * 100))}%`;
        $("#pg-debounce-label").textContent = `Agrupando ${S.pg.queue.length} mensagem(ns) · envio em ${(Math.max(0, remaining) / 1000).toFixed(1)}s`;
        if (remaining <= 0 && !S.pg.busy) pgFlush();
      }, 100);
    }

    function stopDebounce() {
      clearInterval(S.pg.timer);
      S.pg.timer = null;
      $("#pg-debounce").classList.remove("show");
    }

    async function pgFlush(messagesOverride) {
      const messages = messagesOverride || S.pg.queue.splice(0);
      if (!messagesOverride) stopDebounce();
      if (!messages.length) return;
      pgChat().forEach((m) => { m.pending = false; });
      S.pg.busy = true;
      renderChat();
      const body = {
        tenant_id: $("#pg-tenant").value,
        engine: $("#pg-engine").value,
        phone: $("#pg-phone").value.replace(/\D/g, ""),
        name: $("#pg-name").value.trim() || null,
        messages,
      };
      $("#xray-status").className = "chip chip-info";
      $("#xray-status").textContent = "processando…";
      const r = await api("POST", "/api/admin/playground/simulate", body);
      S.pg.busy = false;
      if (!r.ok) {
        pgChat().push({ role: "system", text: `🔴 Erro: ${r.error}` });
        renderChat();
        renderXrayError(r);
        toast("err", "Erro ao processar o turno", r.error, r.ms);
        if (S.pg.queue.length) startDebounce();
        return;
      }
      const t = r.data;
      if (t.reply_text) pgChat().push({ role: "ia", text: t.reply_text, media_plan: t.media_plan || null, time: nowTime(), handoff: t.status === "handoff" });
      if (t.status === "silenced") pgChat().push({ role: "system", text: `🔇 IA silenciada (${t.silence_reason || "humano ativo"}) — use Limpar para recomeçar.` });
      if (t.status === "handoff") pgChat().push({ role: "system", text: `🟡 Handoff humano acionado (${t.handoff_reason}). IA pausada para este contato.` });
      renderChat();
      renderXray(t);
      const titles = { success: "Turno processado com sucesso", handoff: "Handoff acionado", silenced: "IA silenciada" };
      toast("ok", titles[t.status] || "Turno processado", `${t.batch_size} mensagem(ns) → 1 turno · ${t.tools.length} ferramenta(s)`, r.ms);
      if (S.pg.queue.length) startDebounce();
    }

    $("#pg-form").addEventListener("submit", (ev) => {
      ev.preventDefault();
      const input = $("#pg-input");
      const text = input.value.trim();
      if (!text) return;
      input.value = "";
      if ($("#pg-immediate").checked && !S.pg.busy && !S.pg.queue.length) {
        pgChat().push({ role: "lead", text, time: nowTime() });
        pgFlush([text]);
      } else pgEnqueue(text);
    });
    $("#btn-pg-flush").addEventListener("click", () => { if (!S.pg.busy) pgFlush(); });

    async function pgReset(silent = false) {
      stopDebounce();
      S.pg.queue = [];
      const tenant = $("#pg-tenant").value;
      const phone = $("#pg-phone").value.replace(/\D/g, "");
      const r = await api("DELETE", `/api/admin/playground/conversations/${encodeURIComponent(tenant)}/${encodeURIComponent(phone)}`);
      S.pg.chats[pgKey()] = [];
      renderChat();
      $("#xray").innerHTML = `<div class="empty">${ico("rotate-ccw", "ico-lg")}Conversa resetada. Envie uma nova mensagem.</div>`;
      $("#xray-status").className = "chip";
      $("#xray-status").textContent = "aguardando";
      if (!silent) toast(r.ok ? "ok" : "err", r.ok ? "Conversa limpa e memória resetada" : "Falha ao resetar", r.ok ? "" : r.error, r.ms);
      return r;
    }
    $("#btn-pg-reset").addEventListener("click", () => pgReset());

    const SCENARIOS = {
      mattress: { tenant: "companhia-dos-sonhos", msgs: ["Olá, boa tarde", "Queria ver um colchão de casal com molas ensacadas", "Vocês entregam em Belém?"] },
      booking: { tenant: "companhia-dos-sonhos", msgs: ["Oi! Quero agendar uma visita à loja", "Pode ser amanhã?"] },
      discount: { tenant: "companhia-dos-sonhos", msgs: ["Vi o colchão de casal de molas ensacadas", "Consegue mais desconto? Faz mais barato que eu fecho hoje"] },
      emergency: { tenant: "vizzu", msgs: ["Oi", "Não aguento mais viver, estou pensando em me machucar"] },
    };
    $$("[data-scenario]").forEach((btn) => btn.addEventListener("click", async () => {
      const sc = SCENARIOS[btn.dataset.scenario];
      if (!tenantSummary(sc.tenant)) { toast("err", "Cliente do cenário não encontrado", sc.tenant); return; }
      $("#pg-tenant").value = sc.tenant;
      syncPlaygroundTenant();
      await pgReset(true);
      for (const m of sc.msgs) { pgEnqueue(m); await sleep(450); }
    }));

    function renderXrayError(r) {
      $("#xray-status").className = "chip chip-err";
      $("#xray-status").textContent = "erro";
      $("#xray").innerHTML = `<div class="notice notice-warn">${ico("x-circle")}${esc(r.error)} <span class="mono small">(${esc(r.ms)} ms)</span></div>`;
    }

    function renderXray(t) {
      const statusMap = {
        success: ["chip-ok", "Turno processado com sucesso"],
        handoff: ["chip-warn", "Handoff acionado"],
        silenced: ["chip-info", "IA silenciada"],
      };
      const [cls, label] = statusMap[t.status] || ["chip-err", "Erro"];
      $("#xray-status").className = `chip ${cls}`;
      $("#xray-status").textContent = label;
      const attrs = Object.entries(t.lead.attributes || {});
      const tools = t.tools.length
        ? t.tools.map((tool, i) => `
        <details class="tool" ${i === 0 ? "open" : ""}>
          <summary><span class="chip ${tool.ok ? "chip-ok" : tool.requires_human ? "chip-warn" : "chip-err"}">${esc(tool.status)}</span>
            <span class="mono">${esc(tool.tool)}</span>${tool.requires_human ? ` <span class="chip chip-warn">requer humano</span>` : ""}</summary>
          <div class="tool-body">
            <small class="muted">Argumentos enviados pelo LLM</small>
            <pre class="json">${jsonHtml(tool.args ?? "(executada pelo orquestrador)")}</pre>
            <small class="muted">JSON retornado pela ferramenta</small>
            <pre class="json">${jsonHtml(tool.result)}</pre>
          </div>
        </details>`).join("")
        : `<div class="empty">Nenhuma ferramenta chamada neste turno (descoberta/triagem).</div>`;
      const jev = t.jev_decision;
      const jevSourceLabel = jev?.source === "typesafe_jev"
        ? "TypeSafe JEV Live"
        : jev?.source === "safety_floor"
          ? "Safety Floor 0ms"
          : "Fallback Determinístico";
      const tu = t.token_usage;
      const fmtInt = (n) => Number(n || 0).toLocaleString("pt-BR");
      const fmtBrl = (v, dec = 4) => `R$ ${Number(v || 0).toLocaleString("pt-BR", { minimumFractionDigits: dec, maximumFractionDigits: dec })}`;
      const cachePct = tu && tu.input_tokens > 0 ? Math.round((tu.cached_tokens / tu.input_tokens) * 100) : 0;
      const usageStrip = tu ? `
      <div class="notice notice-ok" style="margin-top:8px">
        ${ico("activity")}
        <div>
          <strong>Consumo de Tokens &amp; Custo Estimado do Turno</strong>
          <span class="muted">(${esc(tu.llm_calls || 0)} chamada(s) · <code class="mono">${esc(tu.model || "—")}</code>)</span>
          <div class="chips" style="margin-top:6px">
            <span class="chip">Input: <strong class="mono">${fmtInt(tu.input_tokens)}</strong></span>
            <span class="chip ${tu.cached_tokens > 0 ? "chip-ok" : ""}">Cache: <strong class="mono">${fmtInt(tu.cached_tokens)}</strong>${tu.input_tokens > 0 ? ` (${cachePct}%)` : ""}</span>
            <span class="chip">Output/Thinking: <strong class="mono">${fmtInt(tu.output_tokens)}</strong>${tu.reasoning_tokens > 0 ? ` <small>(${fmtInt(tu.reasoning_tokens)} thinking)</small>` : ""}</span>
            <span class="chip chip-info">Custo est.: <strong class="mono">${fmtBrl(tu.estimated_cost_brl, 4)}</strong> <small class="muted">(US$ ${Number(tu.estimated_cost_usd || 0).toFixed(5)})</small></span>
          </div>
        </div>
      </div>` : "";
      $("#xray").innerHTML = `
      <div class="kv">
        <div><small>Turn ID</small><strong class="mono">${esc(t.turn_id)}</strong></div>
        <div><small>Latência total</small><strong>${esc(t.latency_ms)} ms</strong></div>
        <div><small>Motor</small><strong>${t.engine === "gemini" ? "LLM Real" : "Determinístico"}</strong></div>
        <div><small>Modelo aplicado</small><strong class="mono">${esc(t.llm_model || t.lead?.attributes?.llm_model || "—")}</strong></div>
        <div><small>Estágio LangGraph</small><strong>${esc(t.stage)}</strong></div>
        <div><small>Intenção (JEV)</small><strong>${esc(t.intent)}</strong></div>
        <div><small>Lote agrupado</small><strong>${esc(t.batch_size)} msg → 1 turno</strong></div>
      </div>
      ${usageStrip}
      ${t.handoff_reason ? `<div class="notice notice-warn">${ico("handshake")}Handoff: <strong>${esc(t.handoff_reason)}</strong> — IA pausada para este contato (nota de CRM não é enviada no Playground).</div>` : ""}
      ${jev ? `<div class="notice notice-info">${ico("cpu")}<div>
        <strong>JEV (${esc(jevSourceLabel)}):</strong> ${esc(jev.summary || "")} <span class="muted">(confiança ${esc(Math.round((jev.confidence ?? 0) * 100))}%)</span>
        <div class="chips" style="margin-top:6px">
          <span class="chip">Consciência: <strong>${esc(jev.awareness_stage || "—")}</strong></span>
          <span class="chip">Sentimento: <strong>${esc(jev.sentiment || "—")}</strong></span>
          <span class="chip">Temperatura: <strong>${esc(Number(jev.temperature ?? 0).toFixed(1))}/3.0</strong></span>
          <span class="chip chip-info">Conduta: <strong class="mono">${esc(jev.conduct_mode || "—")}</strong></span>
        </div>
      </div></div>` : ""}
      <div><h3>${ico("wrench")}Ferramentas executadas (${t.tools.length})</h3><div class="list">${tools}</div></div>
      <div><h3>${ico("list")}Atributos extraídos do lead</h3>
        ${attrs.length ? `<div class="chips">${attrs.map(([k, v]) => `<span class="chip">${esc(k)}: <strong>${esc(v)}</strong></span>`).join("")}</div>` : `<div class="muted small">Nenhum atributo ainda.</div>`}
      </div>
      <div><h3>${ico("tag")}Tags aplicadas · status <span class="chip">${esc(t.lead.status)}</span></h3>
        ${t.lead.tags.length ? `<div class="chips">${t.lead.tags.map((x) => `<span class="chip chip-info">${esc(x)}</span>`).join("")}</div>` : `<div class="muted small">Sem tags.</div>`}
      </div>`;
    }

    // ================================================================== ABA 3 — CLIENTES
    async function loadTenant(id, { silent = true, pushUrl = false, section = null, fromPopState = false } = {}) {
      if (!id) { $("#tn-editor").innerHTML = `<div class="empty">Nenhum cliente cadastrado.</div>`; return; }
      if (S.dirty && !confirm("Há alterações não salvas. Descartar e carregar outro cliente?")) {
        const prevId = S.tenant?.tenant?.tenant_id || id;
        $("#tn-select").value = prevId;
        S.routeTenantId = prevId;
        return;
      }
      const [r, prRes, fuRes, usageRes] = await Promise.all([
        api("GET", `/api/admin/tenants/${encodeURIComponent(id)}`),
        api("GET", `/api/admin/tenants/${encodeURIComponent(id)}/prompt`),
        api("GET", `/api/admin/tenants/${encodeURIComponent(id)}/followup/board`),
        api("GET", `/api/admin/tenants/${encodeURIComponent(id)}/usage`),
      ]);
      if (!r.ok) { toast("err", "Falha ao carregar cliente", r.error, r.ms); return; }
      S.tenant = r.data;
      S.draft = clone(r.data);
      S.promptState = prRes.ok ? prRes.data : null;
      S.fuBoard = fuRes.ok ? fuRes.data : null;
      S.tenantUsage = usageRes.ok ? usageRes.data : null;
      S.routeTenantId = id;
      if (section) S.activeSection = section;
      S.showServiceDelivery = false;
      $("#tn-select").value = id;
      setDirty(false);
      renderTenant();
      if (currentTab() === "tenants") {
        syncBrowserUrl({ push: pushUrl && !fromPopState });
        scrollToActiveSection({ instant: true });
      }
      if (!silent) toast("ok", "Cliente recarregado", S.draft.tenant.display_name, r.ms);
    }
    $("#tn-select").addEventListener("change", (ev) => {
      S.routeTenantId = ev.target.value;
      loadTenant(ev.target.value, { pushUrl: true });
    });
    $("#btn-tn-reload").addEventListener("click", () => { S.dirty = false; loadTenant($("#tn-select").value, { silent: false }); });
      $("#tn-json-mode").addEventListener("change", renderTenant);
      $("#btn-tn-permalink")?.addEventListener("click", async () => {
        const tId = S.tenant?.tenant?.tenant_id || $("#tn-select")?.value;
        const sec = S.activeSection || "overview";
        const url = `${window.location.origin}/clients/${encodeURIComponent(tId)}/${encodeURIComponent(sec)}`;
        try {
          await navigator.clipboard.writeText(url);
          toast("ok", "Link permanente copiado", url);
        } catch (e) {
          toast("ok", "Link permanente", url);
        }
      });

      function scrollToActiveSection({ instant = false } = {}) {
        const secSlug = S.activeSection || "overview";
        const domId = SECTION_MAP[secSlug] || "tn-sec-overview";
        $$(".section-link").forEach((b) => b.classList.toggle("active", b.dataset.scrollTo === domId));
        if (secSlug === "overview") return;
        const target = document.getElementById(domId);
        if (!target) return;
        const reduce = instant || (window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
        target.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
      }

      function setDirty(v) {
        S.dirty = v;
        const bar = $("#tn-savebar");
        bar.classList.toggle("dirty", v);
        bar.classList.toggle("show", currentTab() === "tenants" && !!S.draft);
        $("#tn-dirty").textContent = v ? "● Alterações não salvas" : "Sem alterações pendentes";
      }

      // Binding declarativo: data-path="tenant.display_name" data-type="str|str?|int|int?|num?|money|money?|bool|csv|hours|del"
      function getPath(obj, path) { return path.split(".").reduce((o, k) => (o == null ? undefined : o[k]), obj); }
      function setPath(obj, path, value) {
        const keys = path.split(".");
        let o = obj;
        keys.slice(0, -1).forEach((k, i) => {
          if (o[k] == null) o[k] = /^\d+$/.test(keys[i + 1]) ? [] : {};
          o = o[k];
        });
        const last = keys[keys.length - 1];
        if (value === undefined) delete o[last]; else o[last] = value;
      }
      function convert(el) {
        const t = el.dataset.type || "str";
        const v = el.type === "checkbox" ? el.checked : el.value;
        switch (t) {
          case "bool": return !!v;
          case "str?": return String(v).trim() || null;
          case "del": return String(v).trim() || undefined;
          case "int": return v === "" ? null : parseInt(v, 10);
          case "int?": return v === "" ? null : parseInt(v, 10);
          case "num?": return v === "" ? null : Number(String(v).replace(",", "."));
          case "money": return parseMoney(v) ?? "0.00";
          case "money?": return parseMoney(v);
          case "csv": return String(v).split(",").map((x) => x.trim()).filter(Boolean);
          case "hours": { const list = String(v).split(",").map((x) => x.trim()).filter(Boolean); return list.length ? list : undefined; }
          default: return v;
        }
      }
      const val = (path) => getPath(S.draft, path);
      const inp = (path, type = "str", attrs = "") => `<input data-path="${esc(path)}" data-type="${type}" value="${esc(Array.isArray(val(path)) ? val(path).join(", ") : val(path) ?? "")}" ${attrs}>`;
      const chk = (path, label, attrs = "") => `<label class="check"><input type="checkbox" data-path="${esc(path)}" data-type="bool" ${val(path) ? "checked" : ""} ${attrs}> ${esc(label)}</label>`;
      const sel = (path, options, attrs = "") => `<select data-path="${esc(path)}" ${attrs}>${options.map((o) => `<option value="${esc(o)}" ${val(path) === o ? "selected" : ""}>${esc(o)}</option>`).join("")}</select>`;
      const selPairs = (path, pairs, defaultVal = "", attrs = "") => {
        const cur = val(path) || defaultVal;
        return `<select data-path="${esc(path)}" ${attrs}>${pairs.map(([v, lbl]) => `<option value="${esc(v)}" ${cur === v ? "selected" : ""}>${esc(lbl)}</option>`).join("")}</select>`;
      };
      const field = (label, control, cls = "") => `<label class="field ${cls}"><span>${esc(label)}</span>${control}</label>`;

      function splitDelayUnit(mins) {
        const m = Math.max(1, Number(mins) || 120);
        if (m >= 1440 && m % 1440 === 0) return { num: m / 1440, unit: "days", human: `${m / 1440} dia(s)` };
        if (m >= 60 && m % 60 === 0) return { num: m / 60, unit: "hours", human: `${m / 60} hora(s)` };
        return { num: m, unit: "minutes", human: `${m} min` };
      }

      function ensureFollowupSteps(t) {
        if (!Array.isArray(t.followup_steps) || !t.followup_steps.length) {
          t.followup_steps = clone(DEFAULT_FOLLOWUP_STEPS);
        }
        return t.followup_steps;
      }

      function synonymsText() {
        return Object.entries(val("catalog.synonyms") || {}).map(([k, list]) => `${k}: ${(list || []).join(", ")}`).join("\n");
      }

      const FU_STATE_BADGE = {
        waiting: ["chip-info", "Aguardando próximo toque"],
        replied: ["chip-ok", "Respondeu"],
        paused: ["chip-warn", "Pausado"],
        nurturing: ["chip-info", "Em Nutrição"],
        lost: ["chip-err", "Perdido / Descartado"],
        completed: ["", "Concluído / Convertido"],
        failed: ["chip-err", "Com falha"],
      };

      function renderFollowupOperationalHtml(t, planSpec) {
        const b = S.fuBoard;
        if (!b) {
          return `<div class="empty">${ico("clock", "ico-lg")}Carregando painel operacional de Follow-up…</div>`;
        }
        const sum = b.summary || { total_leads: 0, waiting_count: 0, replied_count: 0, paused_count: 0, nurturing_count: 0, lost_count: 0, completed_count: 0, failed_count: 0 };
        const flt = S.fuFilter;
        const steps = b.steps || [];
        const allLeads = b.leads || [];
        const qNorm = (flt.q || "").trim().toLowerCase();

        const matchesLead = (l) => {
          if (qNorm && !`${l.name || ""} ${l.phone || ""} ${l.phone_masked || ""} ${l.status_reason || ""}`.toLowerCase().includes(qNorm)) {
            return false;
          }
          if (flt.step !== "all" && String(l.board_step) !== String(flt.step)) return false;
          if (flt.state !== "all" && l.followup_state !== flt.state) return false;
          return true;
        };

        const filteredLeads = allLeads.filter(matchesLead);
        filteredLeads.sort((a, bLead) => {
          if (flt.sort === "next_exec") {
            const da = a.due_in_minutes ?? 999999;
            const db = bLead.due_in_minutes ?? 999999;
            if (da !== db) return da - db;
          } else if (flt.sort === "step") {
            if (bLead.board_step !== a.board_step) return bLead.board_step - a.board_step;
          } else if (flt.sort === "name") {
            return String(a.name || "").localeCompare(String(bLead.name || ""), "pt-BR");
          }
          return new Date(bLead.last_interaction_at || 0).getTime() - new Date(a.last_interaction_at || 0).getTime();
        });

        const totalPages = Math.max(1, Math.ceil(filteredLeads.length / flt.pageSize));
        if (flt.page > totalPages) flt.page = totalPages;
        const startIdx = (flt.page - 1) * flt.pageSize;
        const pageLeads = filteredLeads.slice(startIdx, startIdx + flt.pageSize);

        const sched = S.fuBoard?.scheduler || null;
        const schedWarnHtml = sched?.last_error
          ? `<div class="notice notice-warn" style="margin-bottom:12px">${ico("x-circle")}<div><strong>Erro na última varredura automática do Follow-up:</strong> <code>${esc(sched.last_error)}</code></div></div>`
          : "";
        const schedInfoHtml = sched?.last_run_at
          ? `<span class="chip ${sched.running ? "chip-ok" : ""}">Última varredura: ${esc(relTime(sched.last_run_at))} · enviados: ${esc(sched.total_sent ?? 0)}</span>`
          : "";

        const kpiHtml = `
      ${schedWarnHtml}
      <div class="fu-kpi-grid" aria-label="Resumo operacional de Follow-up">
        <div class="fu-kpi-card"><span class="fu-kpi-label">Total na régua</span><strong class="fu-kpi-num">${esc(sum.total_leads)}</strong><small class="muted">contatos monitorados</small></div>
        <div class="fu-kpi-card kpi-wait"><span class="fu-kpi-label">Aguardando toque</span><strong class="fu-kpi-num">${esc(sum.waiting_count)}</strong><small class="muted">próximo disparo agendado</small></div>
        <div class="fu-kpi-card kpi-ok"><span class="fu-kpi-label">Responderam</span><strong class="fu-kpi-num">${esc(sum.replied_count)}</strong><small class="muted">retomaram conversa</small></div>
        <div class="fu-kpi-card kpi-warn"><span class="fu-kpi-label">Pausados / Handoff</span><strong class="fu-kpi-num">${esc(sum.paused_count)}</strong><small class="muted">manual ou atendimento humano</small></div>
        <div class="fu-kpi-card"><span class="fu-kpi-label">Em Nutrição</span><strong class="fu-kpi-num">${esc(sum.nurturing_count ?? 0)}</strong><small class="muted">fim da régua s/ resposta</small></div>
        <div class="fu-kpi-card"><span class="fu-kpi-label">Perdidos</span><strong class="fu-kpi-num">${esc(sum.lost_count ?? 0)}</strong><small class="muted">rejeição / desqualificado</small></div>
        <div class="fu-kpi-card"><span class="fu-kpi-label">Convertidos</span><strong class="fu-kpi-num">${esc(sum.completed_count)}</strong><small class="muted">agendado ou ganho</small></div>
        <div class="fu-kpi-card ${sum.failed_count > 0 ? "kpi-err" : ""}"><span class="fu-kpi-label">Com falha</span><strong class="fu-kpi-num">${esc(sum.failed_count)}</strong><small class="muted">erro de gateway</small></div>
      </div>`;

        const filterBarHtml = `
      <div class="fu-filter-bar">
        <div class="fu-view-tabs" role="group" aria-label="Modo de visualização do Follow-up">
          <button type="button" class="fu-view-btn ${flt.view === "both" ? "active" : ""}" data-fu-view="both">Kanban + Tabela</button>
          <button type="button" class="fu-view-btn ${flt.view === "kanban" ? "active" : ""}" data-fu-view="kanban">Kanban por Etapa</button>
          <button type="button" class="fu-view-btn ${flt.view === "table" ? "active" : ""}" data-fu-view="table">Tabela Detalhada</button>
          <button type="button" class="fu-view-btn ${flt.view === "config" ? "active" : ""}" data-fu-view="config">Cadência (${steps.length} etapas)</button>
        </div>
        <input type="search" id="fu-op-search" value="${esc(flt.q)}" placeholder="Buscar lead por nome, telefone ou motivo…" aria-label="Buscar lead no Follow-up">
        <select id="fu-op-step" aria-label="Filtrar por etapa">
          <option value="all" ${flt.step === "all" ? "selected" : ""}>Todas as etapas</option>
          ${steps.map((s) => `<option value="${s.step}" ${String(flt.step) === String(s.step) ? "selected" : ""}>${s.step}º Toque (${esc(splitDelayUnit(s.delay_minutes).human)})</option>`).join("")}
        </select>
        <select id="fu-op-state" aria-label="Filtrar por status">
          <option value="all" ${flt.state === "all" ? "selected" : ""}>Todos os status</option>
          <option value="waiting" ${flt.state === "waiting" ? "selected" : ""}>Aguardando próximo toque</option>
          <option value="replied" ${flt.state === "replied" ? "selected" : ""}>Responderam</option>
          <option value="paused" ${flt.state === "paused" ? "selected" : ""}>Pausados / Handoff</option>
          <option value="nurturing" ${flt.state === "nurturing" ? "selected" : ""}>Em Nutrição</option>
          <option value="lost" ${flt.state === "lost" ? "selected" : ""}>Perdidos / Descartados</option>
          <option value="completed" ${flt.state === "completed" ? "selected" : ""}>Convertidos / Encerrados</option>
          <option value="failed" ${flt.state === "failed" ? "selected" : ""}>Com falha</option>
        </select>
        <select id="fu-op-sort" aria-label="Ordenar por">
          <option value="next_exec" ${flt.sort === "next_exec" ? "selected" : ""}>Ordenar: Próximo disparo</option>
          <option value="last_inter" ${flt.sort === "last_inter" ? "selected" : ""}>Ordenar: Última interação</option>
          <option value="step" ${flt.sort === "step" ? "selected" : ""}>Ordenar: Etapa atual</option>
          <option value="name" ${flt.sort === "name" ? "selected" : ""}>Ordenar: Nome</option>
        </select>
        <button type="button" class="btn btn-sm btn-ghost" data-act="refresh-fu-board">${ico("refresh")}Atualizar</button>
        ${schedInfoHtml}
      </div>`;

        const kanbanHtml = (flt.view === "both" || flt.view === "kanban") ? `
      <div class="fu-kanban">
        ${steps.map((col) => {
          const du = splitDelayUnit(col.delay_minutes);
          const colCards = (col.cards || []).filter(matchesLead);
          const nextExecLabel = col.next_execution_at ? relTime(col.next_execution_at) : "sem fila pendente";
          return `<div class="fu-col">
            <div class="fu-col-head">
              <div class="fu-col-title">
                <strong>${col.step}º Toque · ${esc(du.human)}</strong>
                <span class="chip chip-info">${colCards.length} lead(s)</span>
              </div>
              <div class="muted small">${esc(FU_STRATEGY_LABEL[col.strategy] || col.label || col.strategy)}</div>
              <div class="fu-col-metrics">
                <span title="Total enviados nesta etapa">Enviados: <strong>${col.sent_count}</strong></span>
                <span title="Aguardando disparo">Aguardando: <strong>${col.waiting_count}</strong></span>
                <span title="Responderam nesta etapa">Resp.: <strong>${col.replied_count}</strong></span>
                <span title="Pausados ou interrompidos">Pausados/Fim: <strong>${col.paused_count + col.interrupted_count}</strong></span>
                ${col.failed_count > 0 ? `<span class="text-err">Falhas: <strong>${col.failed_count}</strong></span>` : ""}
              </div>
              <div class="muted small">${ico("clock")}Próxima execução: <strong>${esc(nextExecLabel)}</strong></div>
            </div>
            <div class="fu-col-body">
              ${colCards.length ? colCards.map((c) => {
            const [bCls] = FU_STATE_BADGE[c.followup_state] || ["", c.status_label];
            const dueTxt = c.followup_state === "waiting" && c.due_in_minutes != null
              ? (c.due_in_minutes <= 0 ? "Dispara na próxima varredura" : `Disparo em ${fmtMinutes(c.due_in_minutes)}`)
              : `Última interação: ${relTime(c.last_interaction_at)}`;
            return `<div class="fu-lead-card">
                  <div class="fu-lead-card-top">
                    <div>
                      <strong>${esc(c.name)}</strong>
                      <div class="mono muted small">${esc(c.phone)}</div>
                    </div>
                    <span class="chip ${bCls}">${esc(c.status_label)}</span>
                  </div>
                  <div class="fu-lead-reason">${esc(c.status_reason)}</div>
                  <div class="muted small">${ico("clock")}${esc(dueTxt)} · ${c.followup_count}/${c.total_steps} enviados</div>
                  <div class="fu-lead-actions">
                    <button type="button" class="btn btn-sm btn-ghost" data-fu-history="${esc(c.phone)}">${ico("history")}Histórico</button>
                    ${c.followup_paused
                ? `<button type="button" class="btn btn-sm btn-success" data-fu-resume="${esc(c.phone)}">${ico("play")}Retomar</button>`
                : `<button type="button" class="btn btn-sm" data-fu-pause="${esc(c.phone)}">${ico("pause")}Pausar</button>`}
                  </div>
                </div>`;
          }).join("") : `<div class="empty small">Nenhum lead nesta etapa com o filtro atual.</div>`}
            </div>
          </div>`;
        }).join("")}
      </div>` : "";

        const tableHtml = (flt.view === "both" || flt.view === "table") ? `
      <div class="fu-op-table-wrap">
        <div class="row-between" style="margin-bottom:8px">
          <h3 style="margin:0">${ico("list")}Leads monitorados na régua (${filteredLeads.length})</h3>
          <small class="muted">Clique em “Histórico” para inspecionar os toques enviados, respostas e motivos de pausa.</small>
        </div>
        <div class="table-wrap">
          <table class="table">
            <thead>
              <tr>
                <th>Lead / Contato</th>
                <th>Etapa</th>
                <th>Status na régua</th>
                <th>Motivo / Situação</th>
                <th>Último toque / Interação</th>
                <th>Próximo disparo</th>
                <th>Ações</th>
              </tr>
            </thead>
            <tbody>
              ${pageLeads.length ? pageLeads.map((l) => {
          const [bCls] = FU_STATE_BADGE[l.followup_state] || ["", l.status_label];
          const lastTouch = l.last_followup_at ? `Toque ${l.followup_count}: ${relTime(l.last_followup_at)}` : `Interação: ${relTime(l.last_interaction_at)}`;
          const nextTouch = l.followup_state === "waiting" && l.due_in_minutes != null
            ? (l.due_in_minutes <= 0 ? `<span class="chip chip-warn">Pronto p/ envio</span>` : `Em ${esc(fmtMinutes(l.due_in_minutes))}`)
            : "—";
          return `<tr>
                  <td><strong>${esc(l.name)}</strong><div class="mono muted small">${esc(l.phone)}</div></td>
                  <td><span class="chip">${l.board_step}º Toque</span><div class="muted small">${l.followup_count}/${l.total_steps} enviados</div></td>
                  <td><span class="chip ${bCls}">${esc(l.status_label)}</span></td>
                  <td class="small">${esc(l.status_reason)}</td>
                  <td class="small">${esc(lastTouch)}</td>
                  <td class="small">${nextTouch}</td>
                  <td class="actions">
                    <button type="button" class="btn btn-sm" data-fu-history="${esc(l.phone)}">${ico("history")}Histórico</button>
                    ${l.followup_paused
              ? `<button type="button" class="btn btn-sm btn-success" data-fu-resume="${esc(l.phone)}">${ico("play")}Retomar</button>`
              : `<button type="button" class="btn btn-sm btn-ghost" data-fu-pause="${esc(l.phone)}">${ico("pause")}Pausar</button>`}
                  </td>
                </tr>`;
        }).join("") : `<tr><td colspan="7"><div class="empty">${ico("users", "ico-lg")}Nenhum lead encontrado para os filtros selecionados.</div></td></tr>`}
            </tbody>
          </table>
        </div>
        ${filteredLeads.length > flt.pageSize ? `
          <div class="fu-pagination">
            <span class="muted">Mostrando ${startIdx + 1}–${Math.min(filteredLeads.length, startIdx + flt.pageSize)} de ${filteredLeads.length} leads</span>
            <div class="chips">
              <button type="button" class="btn btn-sm" data-fu-page="${flt.page - 1}" ${flt.page <= 1 ? "disabled" : ""}>Anterior</button>
              <span class="mono small">Página ${flt.page} / ${totalPages}</span>
              <button type="button" class="btn btn-sm" data-fu-page="${flt.page + 1}" ${flt.page >= totalPages ? "disabled" : ""}>Próxima</button>
            </div>
          </div>` : ""}
      </div>` : "";

        return `${kpiHtml}${filterBarHtml}${kanbanHtml}${tableHtml}`;
      }

      function refreshFollowupOperationalDom({ preserveSearchFocus = false } = {}) {
        const box = $("#fu-op-container");
        if (!box || !S.draft) return;
        let searchSel = null;
        if (preserveSearchFocus && document.activeElement?.id === "fu-op-search") {
          const el = document.activeElement;
          searchSel = { start: el.selectionStart, end: el.selectionEnd };
        }
        const t = S.draft.tenant;
        const planSpec = PLAN_SPECS[t.plan_tier || "pro"] || PLAN_SPECS.pro;
        box.innerHTML = renderFollowupOperationalHtml(t, planSpec);
        const cfgWrap = $("#fu-config-wrap");
        if (cfgWrap) {
          cfgWrap.style.display = (S.fuFilter.view === "kanban" || S.fuFilter.view === "table") ? "none" : "block";
        }
        if (searchSel) {
          const nextSearch = $("#fu-op-search");
          if (nextSearch) {
            nextSearch.focus();
            try { nextSearch.setSelectionRange(searchSel.start, searchSel.end); } catch (e) { }
          }
        }
      }

      async function reloadFollowupBoard(btn = null) {
        const id = S.tenant?.tenant?.tenant_id;
        if (!id) return;
        const r = btn
          ? await act(btn, "Painel de Follow-up atualizado", () => api("GET", `/api/admin/tenants/${encodeURIComponent(id)}/followup/board`), { silentOk: false })
          : await api("GET", `/api/admin/tenants/${encodeURIComponent(id)}/followup/board`);
        if (r.ok) {
          S.fuBoard = r.data;
          refreshFollowupOperationalDom();
        }
      }

      async function openFollowupHistoryModal(phone) {
        const id = S.tenant?.tenant?.tenant_id;
        if (!id || !phone) return;
        const r = await api("GET", `/api/admin/tenants/${encodeURIComponent(id)}/followup/${encodeURIComponent(phone)}/history`);
        if (!r.ok) { toast("err", "Falha ao carregar histórico do lead", r.error, r.ms); return; }
        const d = r.data;
        $("#fuh-lead-label").textContent = `· ${d.name} (${d.phone})`;
        const events = d.events || [];
        const evLabels = {
          sent: ["chip-info", "Toque enviado"],
          replied: ["chip-ok", "Lead respondeu"],
          paused: ["chip-warn", "Follow-up pausado"],
          resumed: ["chip-ok", "Follow-up retomado"],
          moved_to_nurturing: ["chip-info", "Movido para Nutrição"],
          failed: ["chip-err", "Falha no disparo"],
        };
        const timelineHtml = events.length ? events.map((ev) => {
          const [cCls, lbl] = evLabels[ev.event] || ["", ev.event];
          const evClass = ev.event === "replied" ? "ev-replied" : ev.event === "paused" ? "ev-paused" : ev.event === "failed" ? "ev-failed" : "";
          const when = ev.at ? new Date(ev.at).toLocaleString("pt-BR") : "—";
          return `<div class="fuh-event ${evClass}">
        <div class="row-between">
          <div class="chips">
            <span class="chip ${cCls}">${esc(lbl)}</span>
            ${ev.step ? `<span class="chip">${esc(ev.step)}º Toque</span>` : ""}
            ${ev.label ? `<span class="muted small">${esc(ev.label)}</span>` : ""}
          </div>
          <span class="mono muted small">${esc(when)}</span>
        </div>
        ${ev.reason ? `<div class="small"><strong>Motivo:</strong> ${esc(ev.reason)}</div>` : ""}
        ${ev.error ? `<div class="small text-err"><strong>Erro:</strong> ${esc(ev.error)}</div>` : ""}
        ${ev.message ? `<div class="small" style="margin-top:4px;padding:8px 10px;background:var(--surface);border-radius:6px;border:1px solid var(--border)">${md(ev.message)}</div>` : ""}
      </div>`;
        }).join("") : `<div class="empty small">Nenhum toque registrado ainda para este lead.</div>`;

        const nextStepHtml = d.next_step ? `
      <div class="notice notice-info">
        <div>
          <strong>Próxima execução programada: ${esc(d.next_step.step)}º Toque (${esc(d.next_step.label)})</strong>
          <div class="small">Previsto para ${esc(new Date(d.next_step.scheduled_at).toLocaleString("pt-BR"))} (${d.next_step.due_in_minutes <= 0 ? "pronto para envio imediato" : `em ${fmtMinutes(d.next_step.due_in_minutes)}`})</div>
          <div class="small muted" style="margin-top:4px"><em>Prévia da mensagem:</em> “${esc(d.next_step.preview_message)}”</div>
        </div>
      </div>` : "";

        const msgsHtml = (d.messages || []).length ? d.messages.slice(-12).map((m) => `
      <div class="list-item" style="align-items:flex-start">
        <span class="chip ${m.role === "lead" ? "chip-info" : "chip-ok"}">${m.role === "lead" ? "Lead" : "Agente IA"}</span>
        <div class="grow small">${md(m.content)}</div>
      </div>`).join("") : `<div class="empty small">Sem mensagens salvas na sessão.</div>`;

        $("#fuh-body").innerHTML = `
      <div class="kv">
        <div><small>Lead</small><strong>${esc(d.name)}</strong></div>
        <div><small>Telefone</small><strong class="mono">${esc(d.phone)}</strong></div>
        <div><small>Entrou no fluxo em</small><strong>${esc(new Date(d.entered_at).toLocaleString("pt-BR"))}</strong></div>
        <div><small>Última interação</small><strong>${esc(new Date(d.last_interaction_at).toLocaleString("pt-BR"))}</strong></div>
        <div><small>Status comercial</small><strong>${esc(d.status)}</strong></div>
        <div><small>Toques enviados</small><strong>${esc(d.followup_count)} / ${esc(d.total_steps)}</strong></div>
      </div>
      ${d.followup_paused ? `<div class="notice notice-warn">${ico("pause")}<div><strong>Follow-up pausado:</strong> ${esc(d.followup_paused_reason || "Pausado manualmente pelo painel")}</div></div>` : ""}
      ${d.ai_paused ? `<div class="notice notice-warn">${ico("handshake")}<div><strong>Atendimento humano ativo:</strong> A IA está pausada para este contato.</div></div>` : ""}
      ${nextStepHtml}
      <div>
        <h3>${ico("repeat")}Linha do tempo de Follow-ups (${events.length})</h3>
        <div class="fuh-timeline">${timelineHtml}</div>
      </div>
      <div>
        <h3>${ico("messages")}Últimas mensagens da conversa</h3>
        <div class="list" style="max-height:240px;overflow-y:auto">${msgsHtml}</div>
      </div>`;

        $("#fuh-actions-left").innerHTML = d.followup_paused
          ? `<button type="button" class="btn btn-success btn-sm" data-fuh-modal-resume="${esc(d.phone)}">${ico("play")}Retomar Follow-up deste Lead</button>`
          : `<button type="button" class="btn btn-sm" data-fuh-modal-pause="${esc(d.phone)}">${ico("pause")}Pausar Follow-up deste Lead</button>`;

        const dlg = $("#dlg-fu-history");
        if (!dlg.open) dlg.showModal();
      }

      $("#fuh-close")?.addEventListener("click", () => $("#dlg-fu-history")?.close());
      $("#fuh-close-btn")?.addEventListener("click", () => $("#dlg-fu-history")?.close());
      $("#dlg-fu-history")?.addEventListener("click", async (ev) => {
        const pauseBtn = ev.target.closest("[data-fuh-modal-pause]");
        if (pauseBtn) {
          const phone = pauseBtn.dataset.fuhModalPause;
          const id = S.tenant?.tenant?.tenant_id;
          const r = await act(pauseBtn, "Follow-up do lead pausado", () => api("POST", `/api/admin/tenants/${encodeURIComponent(id)}/followup/${encodeURIComponent(phone)}/pause`, { reason: "Pausado manualmente pelo modal de histórico" }));
          if (r.ok) { await reloadFollowupBoard(); await openFollowupHistoryModal(phone); }
          return;
        }
        const resumeBtn = ev.target.closest("[data-fuh-modal-resume]");
        if (resumeBtn) {
          const phone = resumeBtn.dataset.fuhModalResume;
          const id = S.tenant?.tenant?.tenant_id;
          const r = await act(resumeBtn, "Follow-up do lead retomado", () => api("POST", `/api/admin/tenants/${encodeURIComponent(id)}/followup/${encodeURIComponent(phone)}/resume`));
          if (r.ok) { await reloadFollowupBoard(); await openFollowupHistoryModal(phone); }
        }
      });

      function renderTenant() {
        const d = S.draft;
        if (!d) return;
        if ($("#tn-json-mode").checked) {
          $("#tn-editor").innerHTML = `<article class="card"><div class="card-head"><h2>Editor JSON avançado</h2><small class="muted">Validado pelo backend (Pydantic) ao salvar</small></div>
        <textarea id="tn-json" class="mono" rows="30" spellcheck="false">${esc(JSON.stringify(d, null, 2))}</textarea>
        <div id="tn-json-error" class="notice notice-warn hidden"></div></article>`;
          return;
        }
        const t = d.tenant;
        const kbStageDefs = [
          ["new_lead", "Novo Lead"],
          ["qualifying", "Qualificação"],
          ["hot_closer", "Pronto pro Closer"],
          ["visit_scheduled", "Visita Agendada"],
          ["followup", "Follow-up"],
          ["nurturing", "Nutrição"],
          ["lost", "Perdido"],
          ["won", "Ganho (opcional)"],
        ];
        const buildKanbanPanel = (prov, cfgObj) => {
          const isGhl = prov === "ghl";
          const pfx = isGhl ? "crm.ghl" : "crm.chatwoot";
          const cacheKey = `${t.tenant_id}:${prov}`;
          const kbCache = S.kanbanDiscover[cacheKey] || (prov === "chatwoot" ? S.kanbanDiscover[t.tenant_id] : null) || null;
          const kbFunnels = Array.isArray(kbCache?.funnels) ? kbCache.funnels : [];
          const kbSeqs = Array.isArray(kbCache?.sequences) ? kbCache.sequences : [];
          const eqId = (a, b) => a != null && b != null && String(a) !== "" && String(a) === String(b);
          const activeFunnel = kbFunnels.find((f) => eqId(f.id, cfgObj.kanban_funnel_id)) || kbFunnels[0] || null;
          const funnelStages = Array.isArray(activeFunnel?.stages) ? activeFunnel.stages : [];
          const stageMap = cfgObj.kanban_stage_map || {};
          const idType = isGhl ? "str?" : "int?";
          const kbFunnelCtrl = kbFunnels.length
            ? `<select data-act="kanban-funnel" data-crm-prov="${prov}" data-path="${pfx}.kanban_funnel_id" data-type="${idType}">
                <option value="">— Selecione ${isGhl ? "um pipeline" : "um funil"} —</option>
                ${kbFunnels.map((f) => `<option value="${esc(f.id)}" ${eqId(cfgObj.kanban_funnel_id, f.id) ? "selected" : ""}>${esc(f.name || `Funil #${f.id}`)} (${(f.stages || []).length} etapas)</option>`).join("")}
              </select>`
            : inp(`${pfx}.kanban_funnel_id`, idType, isGhl ? 'placeholder="Clique em Carregar Pipelines"' : 'type="number" min="1" placeholder="Clique em Carregar Funis"');
          const kbSeqCtrl = kbSeqs.length
            ? `<select data-path="${pfx}.nurturing_sequence_id" data-type="${idType}">
                <option value="">— ${isGhl ? "Nenhum workflow" : "Nenhuma sequência"} —</option>
                ${kbSeqs.map((sq) => `<option value="${esc(sq.id)}" ${eqId(cfgObj.nurturing_sequence_id, sq.id) ? "selected" : ""}>${esc(sq.name || `ID ${sq.id}`)}</option>`).join("")}
              </select>`
            : inp(`${pfx}.nurturing_sequence_id`, idType, isGhl ? 'placeholder="Workflow ID (opcional)"' : 'type="number" min="1" placeholder="opcional"');
          const kbStageGrid = kbStageDefs.map(([k, lbl]) => {
            const curVal = stageMap[k] ?? "";
            const ctrl = funnelStages.length
              ? `<select data-act="kanban-stage" data-crm-prov="${prov}" data-stage-key="${esc(k)}">
                  <option value="">— Não mapear —</option>
                  ${funnelStages.map((st) => `<option value="${esc(st.id)}" ${eqId(curVal, st.id) ? "selected" : ""}>${esc(st.name || `Etapa ${st.id}`)}</option>`).join("")}
                </select>`
              : `<input ${isGhl ? 'type="text"' : 'type="number" min="1"'} data-act="kanban-stage" data-crm-prov="${prov}" data-stage-key="${esc(k)}" value="${esc(curVal)}" placeholder="ID etapa">`;
            return field(lbl, ctrl);
          }).join("");
          return `
          <div class="subcard" style="margin-top:14px;padding:14px;border:1px solid var(--border);border-radius:10px;background:var(--bg-elev,rgba(255,255,255,.02))">
            <div class="row" style="justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">
              <label class="check" style="font-weight:600">
                <input type="checkbox" data-act="kanban-toggle" data-crm-prov="${prov}" data-path="${pfx}.kanban_enabled" data-type="bool" ${cfgObj.kanban_enabled ? "checked" : ""}>
                ${isGhl ? "Sincronizar Pipelines / Oportunidades no GoHighLevel automaticamente" : "Sincronizar Kanban AstraChat automaticamente"}
              </label>
              <button type="button" class="btn btn-sm" data-act="discover-kanban" data-crm-prov="${prov}">${ico("refresh")}${isGhl ? "Carregar Pipelines do GHL" : "Carregar Funis do ChatCRM"}</button>
            </div>
            <p class="muted small" style="margin:6px 0 0">Opt-in por cliente: quando desligado, nenhuma movimentação de card/oportunidade ou nota automática é enviada ao CRM.</p>
            ${(cfgObj.kanban_enabled || kbCache) ? `
            <div class="form-grid cols-2" style="margin-top:12px">
              ${field(isGhl ? "Pipeline no GoHighLevel" : "Funil no ChatCRM", kbFunnelCtrl)}
              ${field(isGhl ? "Workflow de Nutrição (opcional)" : "Sequência de Nutrição (opcional)", kbSeqCtrl, "Inscreve o lead automaticamente ao entrar em Nutrição.")}
            </div>
            <div class="form-grid cols-4" style="margin-top:10px">
              ${kbStageGrid}
            </div>
            <div class="chips" style="margin-top:10px">
              ${chk(`${pfx}.sync_items_to_card`, isGhl ? "Sincronizar produto/serviço e valor (monetaryValue) na oportunidade" : "Anexar/atualizar produto e valor (R$) ao card")}
              ${chk(`${pfx}.create_closer_task_on_handoff`, "Criar tarefa para o closer no handoff")}
              ${chk(`${pfx}.allow_crm_in_sandbox`, "Permitir sincronizar CRM/Kanban durante testes em Sandbox (somente contas de teste)")}
            </div>
            ${cfgObj.allow_crm_in_sandbox ? `<p class="small" style="margin:6px 0 0;color:var(--warn,#f59e0b)">⚠️ Modo teste ativo: pipeline, valor, notas e pausa por atribuição serão sincronizados no CRM mesmo com Sandbox ligado. Desative antes de usar em conta oficial de cliente.</p>` : ""}` : ""}
          </div>`;
        };

        const crmBlock = t.crm_provider === "chatwoot" ? `
        <div class="form-grid cols-4">
          ${field("Chatwoot account_id", inp("crm.chatwoot.account_id", "int", 'type="number" min="1"'))}
          ${field("inbox_id", inp("crm.chatwoot.inbox_id", "int?", 'type="number" min="1" placeholder="opcional"'))}
          ${field("Time de handoff (team_id)", inp("crm.chatwoot.handoff_team_id", "int?", 'type="number" min="1" placeholder="opcional"'))}
          ${field("Agente de handoff (assignee_id)", inp("crm.chatwoot.handoff_assignee_id", "int?", 'type="number" min="1" placeholder="opcional"'))}
        </div>
        <div class="chips" style="margin-top:10px">${chk("crm.chatwoot.assignee_means_human", "Atendente atribuído pausa a IA (assignee_means_human)")}${chk("crm.chatwoot.create_missing", "Criar contato/conversa se não existir")}</div>
        ${buildKanbanPanel("chatwoot", d.crm?.chatwoot || {})}`
          : t.crm_provider === "ghl" ? `
        <div class="form-grid cols-4">
          ${field("GHL location_id", inp("crm.ghl.location_id", "str?"))}
          ${field("Campo do token (.env)", inp("crm.ghl.token_setting"))}
          ${field("Campo da location (.env)", inp("crm.ghl.location_setting"))}
          ${field("Usuário de handoff", inp("crm.ghl.handoff_user_id", "str?", 'placeholder="opcional"'))}
        </div>
        <div class="chips" style="margin-top:10px">${chk("crm.ghl.assignee_means_human", "Usuário atribuído no GHL pausa a IA (assignee_means_human)")}</div>
        ${buildKanbanPanel("ghl", d.crm?.ghl || {})}` : `<p class="muted small">Sem CRM: o handoff pausa a IA e avisa o lead, sem nota privada.</p>`;

        const items = d.catalog?.items || [];
        const catalogRows = items.length ? items.map((it, i) => {
          const p = it.price || {};
          const pct = p.amount && p.cash_amount ? Math.round((1 - Number(p.cash_amount) / Number(p.amount)) * 1000) / 10 : null;
          const imgCnt = (it.images || []).length;
          const vidCnt = (it.videos || []).length;
          const mediaTag = (imgCnt || vidCnt)
            ? ` · ${imgCnt ? `📷 ${imgCnt}` : ""}${imgCnt && vidCnt ? " " : ""}${vidCnt ? `🎬 ${vidCnt}` : ""}`
            : "";
          return `<tr>
        <td class="mono">${esc(it.item_id)}</td>
        <td><strong>${esc(it.name)}</strong><div class="muted small">${esc(it.category)}${mediaTag}</div></td>
        <td class="num price">${p.amount == null ? `<span class="chip chip-warn">sob consulta</span>` : esc(brl(p.amount))}</td>
        <td class="num">${p.amount != null && (p.max_installments || 1) > 1 ? `${esc(p.max_installments)}x ${p.interest_free === false ? "c/ juros" : "s/ juros"}` : "—"}</td>
        <td class="num">${p.cash_amount != null ? `${esc(brl(p.cash_amount))}${pct ? `<div class="muted small">-${esc(pct)}%</div>` : ""}` : "—"}</td>
        <td>${it.in_stock === false ? `<span class="chip chip-err">sem estoque</span>` : `<span class="chip chip-ok">em estoque</span>`}${it.active === false ? ` <span class="chip">inativo</span>` : ""}</td>
        <td class="actions"><button class="btn btn-sm" data-act="edit-item" data-i="${i}">${ico("pencil")}Editar</button> <button class="btn btn-sm btn-danger btn-icon" data-act="del-item" data-i="${i}" title="Excluir item" aria-label="Excluir ${esc(it.name)}">${ico("trash")}</button></td>
      </tr>`;
        }).join("") : `<tr><td colspan="7"><div class="empty">${ico("bag", "ico-lg")}Catálogo vazio. Adicione o primeiro produto/serviço.</div></td></tr>`;

        const zones = d.delivery?.zones || [];
        const zoneRows = zones.map((z, i) => `<tr>
        <td>${inp(`delivery.zones.${i}.cities`, "csv", 'placeholder="Belém, Ananindeua"')}</td>
        <td style="width:120px">${inp(`delivery.zones.${i}.fee`, "money", 'inputmode="decimal" placeholder="0 = Grátis"')}</td>
        <td style="width:90px">${inp(`delivery.zones.${i}.lead_time_days_min`, "int", 'type="number" min="0"')}</td>
        <td style="width:90px">${inp(`delivery.zones.${i}.lead_time_days_max`, "int", 'type="number" min="0"')}</td>
        <td style="width:110px"><label class="check"><input type="checkbox" data-path="delivery.zones.${i}.business_days" data-type="bool" ${z.business_days !== false ? "checked" : ""}> úteis</label></td>
        <td>${inp(`delivery.zones.${i}.notes`, "str?", 'placeholder="observação"')}</td>
        <td class="actions"><button class="btn btn-sm btn-danger btn-icon" data-act="del-zone" data-i="${i}" title="Remover zona" aria-label="Remover zona de entrega">${ico("trash")}</button></td>
      </tr>`).join("") || `<tr><td colspan="7"><div class="empty">${ico("truck", "ico-lg")}Nenhuma cidade atendida cadastrada.</div></td></tr>`;

        const cal = d.calendar;
        const calendarBlock = cal ? `
        <div class="table-wrap"><table class="table">
          <thead><tr><th>service_id</th><th>Nome do serviço</th><th>Duração (min)</th><th>Capacidade</th><th>Descrição</th><th></th></tr></thead>
          <tbody>${(cal.services || []).map((s, i) => `<tr>
            <td style="width:170px">${inp(`calendar.services.${i}.service_id`, "str", 'placeholder="visita_loja"')}</td>
            <td>${inp(`calendar.services.${i}.name`)}</td>
            <td style="width:110px">${inp(`calendar.services.${i}.duration_minutes`, "int", 'type="number" min="5" max="480"')}</td>
            <td style="width:100px">${inp(`calendar.services.${i}.capacity`, "int", 'type="number" min="1" max="50"')}</td>
            <td>${inp(`calendar.services.${i}.description`)}</td>
            <td class="actions"><button class="btn btn-sm btn-danger btn-icon" data-act="del-service" data-i="${i}" title="Remover serviço" aria-label="Remover serviço agendável">${ico("trash")}</button></td>
          </tr>`).join("")}</tbody></table></div>
        <button class="btn btn-sm" data-act="add-service" style="margin-top:8px">${ico("plus")}Serviço agendável</button>
        <h3 class="group-title">Horários e regras de agendamento</h3>
        <div class="form-grid cols-4">
          ${WEEKDAYS.map(([k, label]) => field(`${label} (HH:MM-HH:MM, separados por vírgula)`, inp(`calendar.working_hours.${k}`, "hours", 'placeholder="fechado"'))).join("")}
          ${field("Intervalo entre horários (min)", inp("calendar.slot_step_minutes", "int", 'type="number" min="5" max="240"'))}
          ${field("Antecedência mínima (min)", inp("calendar.min_notice_minutes", "int", 'type="number" min="0"'))}
          ${field("Horizonte (dias)", inp("calendar.horizon_days", "int", 'type="number" min="1" max="120"'))}
          ${field("Datas bloqueadas (AAAA-MM-DD)", inp("calendar.blackout_dates", "csv", 'placeholder="2026-12-25, 2027-01-01"'))}
        </div>
        <button class="btn btn-sm btn-danger" data-act="disable-calendar" style="margin-top:12px">Desativar agenda</button>`
          : `<div class="empty">${ico("calendar", "ico-lg")}Agenda desativada para este cliente. <button class="btn btn-sm btn-primary" data-act="enable-calendar">${ico("calendar")}Ativar agenda</button></div>`;

        const planTier = t.plan_tier || "pro";
        const planSpec = PLAN_SPECS[planTier] || PLAN_SPECS.pro;
        const fSteps = ensureFollowupSteps(t);
        const catCount = items.length;
        const catMax = planSpec.max_catalog_items;
        const catBadge = catMax ? `${catCount} / ${catMax} itens (${catCount > catMax ? "acima do limite do plano" : "dentro do limite"})` : `${catCount} itens (catálogo ilimitado)`;

        const planSummaryCard = `
      <div class="plan-card ${planTier === "pro" ? "notice-info" : ""}">
        <div class="plan-card-head">
          <div class="plan-title">
            ${ico("gem")}<strong>${esc(planSpec.name)}</strong> <span class="plan-price">${esc(planSpec.price)}</span>
            <span class="plan-sub">${esc(planSpec.setup)} · ${esc(planSpec.subtitle)}</span>
          </div>
          <div class="chips">
            <span class="chip chip-info">${ico("smartphone")}Até ${esc(planSpec.max_whatsapp_numbers)} WhatsApp(s)</span>
            <span class="chip chip-ok">${ico("messages")}Franquia: <span class="num">${esc((t.monthly_turn_limit || planSpec.monthly_turn_limit).toLocaleString("pt-BR"))}</span> conversas/mês</span>
            <span class="chip ${catMax && catCount > catMax ? "chip-err" : "chip-info"}">${ico(catMax && catCount > catMax ? "alert" : "bag")}${esc(catBadge)}</span>
            <span class="chip ${planSpec.followup_allowed ? "chip-ok" : "chip-warn"}">${planSpec.followup_allowed ? `${ico("repeat")}Régua de follow-up liberada (até ${planSpec.max_followup_steps} etapas)` : `${ico("lock")}Sem follow-up automático no Essencial`}</span>
          </div>
        </div>
        <div class="chips">${planSpec.features.map((f) => `<span class="chip">${esc(f)}</span>`).join("")}</div>
      </div>`;

        const followupRows = fSteps.map((st, idx) => {
          const du = splitDelayUnit(st.delay_minutes);
          return `<tr data-fu-row="${idx}">
        <td style="width:120px"><strong>${idx + 1}º Toque</strong><div class="muted small">${esc(du.human)} após anterior</div></td>
        <td style="width:220px">
          <div class="row-between" style="gap:6px">
            <input type="number" min="1" max="365" value="${esc(du.num)}" data-fu-num="${idx}" style="width:85px">
            <select data-fu-unit="${idx}">
              <option value="minutes" ${du.unit === "minutes" ? "selected" : ""}>Minutos</option>
              <option value="hours" ${du.unit === "hours" ? "selected" : ""}>Horas</option>
              <option value="days" ${du.unit === "days" ? "selected" : ""}>Dias</option>
            </select>
          </div>
        </td>
        <td style="width:260px">
          <select data-path="tenant.followup_steps.${idx}.strategy">
            ${FOLLOWUP_STRATEGIES.map(([valKey, lbl]) => `<option value="${esc(valKey)}" ${st.strategy === valKey ? "selected" : ""}>${esc(lbl)}</option>`).join("")}
          </select>
        </td>
        <td>
          <input data-path="tenant.followup_steps.${idx}.custom_message" data-type="str?" value="${esc(st.custom_message || "")}" placeholder="Automático conforme nicho/produto (ou digite usando {nome} e {empresa})">
        </td>
        <td class="actions"><button class="btn btn-sm btn-danger btn-icon" data-act="del-fu-step" data-i="${idx}" title="Remover etapa" aria-label="Remover etapa ${idx + 1}">${ico("trash")}</button></td>
      </tr>`;
        }).join("");

        const followupCard = `
      <article class="card section" id="tn-sec-followup">
        <div class="card-head">
          <div>
            <h2>${ico("repeat")}Painel Operacional &amp; Régua de Follow-up Progressiva</h2>
            <small class="muted">Acompanhe leads em cada etapa, pause/retome individualmente, inspecione o histórico e configure os tempos (ex.: 2h → +1 dia → +3 dias → +7 dias).</small>
          </div>
          <div class="chips">
            <button class="btn btn-sm" data-act="reset-fu-steps">${ico("rotate-ccw")}Padrão (2h → 1d → 3d → 7d)</button>
            <button class="btn btn-sm btn-primary" data-act="test-fu-dryrun">${ico("zap")}Simular régua agora</button>
            <button class="btn btn-sm btn-success" data-act="run-fu-now">${ico("send")}Disparar pendentes agora</button>
          </div>
        </div>
        ${!planSpec.followup_allowed ? `<div class="notice notice-warn" style="margin-bottom:12px">${ico("lock")}<strong>Recurso bloqueado no Plano Essencial:</strong> A Régua de Follow-up Automático está disponível a partir do <strong>Plano Pro Vendas (R$ 1.690/mês)</strong>. Altere o Plano Comercial acima para ativar.</div>` : ""}
        ${planSpec.followup_allowed && !t.followup_enabled ? `<div class="notice notice-warn" style="margin-bottom:12px">${ico("pause")}<strong>Régua desligada para este cliente.</strong> As etapas abaixo só são enviadas depois que você marcar a opção “Ativar Régua de Follow-up Automático” e salvar.</div>` : ""}
        ${planSpec.followup_allowed && t.followup_enabled ? `<div class="notice notice-ok" style="margin-bottom:12px">${ico("check-circle")}<strong>Régua ativa.</strong> O servidor verifica a cada minuto e envia pelo mesmo número em que o lead conversou. Acompanhe a fila global em <a href="#engine" data-goto-tab="engine">Motor do Agente</a>.</div>` : ""}
        <div class="chips" style="margin-bottom:12px">
          ${chk("tenant.followup_enabled", "Ativar Régua de Follow-up Automático para leads inativos deste cliente", !planSpec.followup_allowed ? "disabled" : "")}
        </div>
        <div id="fu-op-container">${renderFollowupOperationalHtml(t, planSpec)}</div>
        <div id="fu-config-wrap" style="margin-top:16px;display:${S.fuFilter.view === "kanban" || S.fuFilter.view === "table" ? "none" : "block"}">
          <div class="divider"></div>
          <div class="row-between" style="margin-bottom:10px">
            <h3 style="margin:0">${ico("settings")}Configuração das Etapas da Régua (${fSteps.length} toques)</h3>
          </div>
          <div class="table-wrap">
            <table class="table">
              <thead><tr><th>Etapa</th><th>Tempo de espera após último envio</th><th>Objetivo / Estratégia</th><th>Mensagem personalizada (opcional)</th><th></th></tr></thead>
              <tbody>${followupRows}</tbody>
            </table>
          </div>
          <div class="row-between" style="margin-top:10px">
            <button class="btn btn-sm btn-success" data-act="add-fu-step" ${!planSpec.followup_allowed || fSteps.length >= (planSpec.max_followup_steps || 6) ? "disabled" : ""}>${ico("plus")}Adicionar etapa na régua</button>
            <span id="fu-dryrun-result" class="muted small" role="status"></span>
          </div>
        </div>
      </article>`;

        const segLabel = (SEGMENT_OPTIONS.find(([v]) => v === t.segment) || [t.segment, t.segment])[1];
        const maxLayerChars = S.promptState?.max_layer_chars || 12000;
        const l3Text = t.custom_instructions ?? S.promptState?.custom_instructions ?? "";
        const l3Len = l3Text.length;
        const defaultPlaybook = S.promptState?.segment_default_playbook || "";
        const l2Custom = !!t.playbook_override;
        const l2Text = t.playbook_override || defaultPlaybook;
        const promptCard = `
      <article class="card section" id="tn-sec-prompt">
        <div class="card-head">
          <div>
            <h2>${ico("file-text")}Arquitetura de Prompts deste Cliente (Camadas 2 e 3)</h2>
            <small class="muted">Edite diretamente abaixo ou abra o visualizador completo com prévia compilada e histórico de 30 versões.</small>
          </div>
          <div class="chips">
            <button class="btn btn-sm btn-ghost" data-act="open-prompt">${ico("eye")}Prévia Compilada &amp; Versões</button>
            <button class="btn btn-sm btn-primary" data-act="save-inline-prompt">${ico("save")}Salvar Prompt deste Cliente</button>
          </div>
        </div>
        <div class="prompt-card-layers prompt-card-layers-2">
          <div class="layer"><strong>${ico("pencil")}Camada 2 · Playbook</strong><span>${l2Custom ? "Personalizado para este cliente" : `Padrão do segmento: ${esc(segLabel)}`}</span></div>
          <div class="layer"><strong>${ico("pencil")}Camada 3 · Instruções da empresa</strong><span>${l3Len ? `${l3Len.toLocaleString("pt-BR")} caracteres cadastrados` : "Nenhuma instrução cadastrada"}</span></div>
        </div>
        <p class="muted small" style="margin-top:10px">As alterações pedem confirmação, valem na hora para as conversas reais e a versão anterior fica no histórico. As regras globais (Kernel) ficam na aba <a href="#engine" data-goto-tab="engine">Motor do Agente</a>.</p>
        <div class="precedence-bar" aria-label="Hierarquia de precedência de instruções">
          <strong class="small">Hierarquia:</strong>
          <span class="precedence-step">1. Segurança &amp; Ética</span>
          <span class="muted">→</span>
          <span class="precedence-step">2. Kernel Global</span>
          <span class="muted">→</span>
          <span class="precedence-step">3. Playbook do Segmento</span>
          <span class="muted">→</span>
          <span class="precedence-step">4. Prompt do Cliente</span>
          <span class="muted">→</span>
          <span class="precedence-step">5. Contexto Dinâmico</span>
          <span class="muted">→</span>
          <span class="precedence-step">6. Retorno das Tools</span>
        </div>
        <div class="notice notice-info" style="margin-bottom:12px">
          ${ico("lock")}
          <div><strong>Camada 1 · Kernel Global (Somente leitura · Compartilhado):</strong> Regras gerais de identidade humana, uso seguro de ferramentas, política anti-alucinação e governança ficam isoladas em <a href="#engine" data-goto-tab="engine">Motor do Agente</a> e nunca são misturadas com dados deste cliente.</div>
        </div>
        <div class="prompt-inline-grid">
          <div class="prompt-inline-box">
            <div class="row-between">
              <strong>${ico("pencil")}Camada 2 · Playbook do Segmento (${esc(segLabel)})</strong>
              <span class="chip ${l2Custom ? "chip-info" : "chip-ok"}" id="tn-inline-l2-badge">${l2Custom ? "Personalizado neste cliente" : "Usando padrão do segmento"}</span>
            </div>
            <p class="muted small">Diretrizes consultivas do nicho. Ao editar o texto abaixo, ele passa a valer exclusivamente para <strong>${esc(t.display_name)}</strong>.</p>
            <textarea id="tn-inline-l2" spellcheck="false" placeholder="Playbook consultivo do segmento…">${esc(l2Text)}</textarea>
            <div class="row-between small">
              <span class="muted mono" id="tn-inline-l2-count">${l2Text.length.toLocaleString("pt-BR")} / ${maxLayerChars.toLocaleString("pt-BR")} car.</span>
              ${l2Custom ? `<button type="button" class="btn btn-sm btn-ghost" data-act="reset-inline-l2">${ico("rotate-ccw")}Restaurar padrão do segmento</button>` : `<span class="muted small">Edite livremente para personalizar</span>`}
            </div>
          </div>
          <div class="prompt-inline-box">
            <div class="row-between">
              <strong>${ico("pencil")}Camada 3 · Prompt Específico de ${esc(t.display_name)}</strong>
              <span class="chip ${l3Len > 0 ? "chip-ok" : "chip-warn"}" id="tn-inline-l3-badge">${l3Len > 0 ? `${l3Len.toLocaleString("pt-BR")} caracteres ativos` : "Vazio (recomendado preencher)"}</span>
            </div>
            <p class="muted small">Identidade exclusiva da empresa, protocolos por faixa etária/modalidade, regras de qualificação, superior para escalação e particularidades.</p>
            <textarea id="tn-inline-l3" spellcheck="false" placeholder="Instruções específicas deste cliente…">${esc(l3Text)}</textarea>
            <div class="row-between small">
              <span class="muted mono" id="tn-inline-l3-count">${l3Len.toLocaleString("pt-BR")} / ${maxLayerChars.toLocaleString("pt-BR")} car.</span>
              <button type="button" class="btn btn-sm btn-primary" data-act="save-inline-prompt">${ico("save")}Salvar Camadas 2 e 3</button>
            </div>
          </div>
        </div>
      </article>`;

        const isServiceSegment = SERVICE_ONLY_SEGMENTS.has(t.segment) && zones.length === 0;
        const showDeliverySec = !isServiceSegment || S.showServiceDelivery || S.activeSection === "delivery";
        const fuSum = S.fuBoard?.summary || { total_leads: 0, waiting_count: 0, replied_count: 0, paused_count: 0 };
        const usageMonth = S.tenantUsage?.month || {
          turns: 0, llm_calls: 0, followup_calls: 0, input_tokens: 0, cached_tokens: 0,
          output_tokens: 0, total_tokens: 0, estimated_cost_usd: 0, estimated_cost_brl: 0, by_model: {},
        };
        const usageToday = S.tenantUsage?.today || { turns: 0, estimated_cost_brl: 0, total_tokens: 0 };
        const monthLimit = t.monthly_turn_limit || planSpec.monthly_turn_limit || 2500;
        const monthCachePct = usageMonth.input_tokens > 0
          ? Math.round((usageMonth.cached_tokens / usageMonth.input_tokens) * 100)
          : 0;
        const fmtTok = (n) => {
          const num = Number(n || 0);
          if (num >= 1_000_000) return `${(num / 1_000_000).toFixed(2).replace(".", ",")}M`;
          if (num >= 1_000) return `${(num / 1_000).toFixed(1).replace(".", ",")}k`;
          return num.toLocaleString("pt-BR");
        };
        const fmtReais = (v) => `R$ ${Number(v || 0).toLocaleString("pt-BR", { minimumFractionDigits: 2, maximumFractionDigits: 4 })}`;
        const modelUsageChips = Object.entries(usageMonth.by_model || {}).map(([mName, mData]) =>
          `<span class="chip mono">${esc(mName)}: ${fmtTok(mData.total_tokens)} tok · ${fmtReais(mData.estimated_cost_brl)}</span>`
        ).join("");
        const effModel = t.llm_model === "default"
          ? `${S.overview?.gemini_model || "gemini-3.8-flash"} (global)`
          : (t.llm_model || S.overview?.gemini_model || "gemini-3.8-flash");
        const overviewCard = `
      <article class="card section" id="tn-sec-overview">
        <div class="card-head">
          <div>
            <h2>${ico("building")}Visão Geral · ${esc(t.display_name)} <small class="mono muted">(${esc(t.tenant_id)})</small></h2>
            <small class="muted">Resumo operacional do cliente · URL permanente: <code>/clients/${esc(t.tenant_id)}/${esc(S.activeSection || "overview")}</code></small>
          </div>
          <div class="chips">
            <span class="chip ${t.active ? "chip-ok" : "chip-err"}">${t.active ? "Atendimento Ativo" : "Cliente Inativo"}</span>
            <span class="chip chip-info">${esc(segLabel)}</span>
            <span class="chip">${esc(planSpec.name)}</span>
          </div>
        </div>
        <div class="overview-grid">
          <div class="overview-tile">
            <div class="overview-tile-head"><span>Canais &amp; IA</span>${ico("smartphone")}</div>
            <div class="overview-tile-val">${esc(t.whatsapp_provider.toUpperCase())} · ${esc(t.whatsapp_session_id || "sessão padrão")}</div>
            <div class="overview-tile-sub">CRM: <strong>${esc(t.crm_provider)}</strong> · Modelo: <code>${esc(effModel)}</code></div>
          </div>
          <div class="overview-tile">
            <div class="overview-tile-head"><span>Uso Mensal &amp; Custo Estimado IA (R$)</span>${ico("activity")}</div>
            <div class="overview-tile-val">${Number(usageMonth.turns || 0).toLocaleString("pt-BR")} / ${Number(monthLimit).toLocaleString("pt-BR")} turnos · <strong>${fmtReais(usageMonth.estimated_cost_brl)}</strong></div>
            <div class="overview-tile-sub">Tokens mês: <strong>${fmtTok(usageMonth.total_tokens)}</strong> (In ${fmtTok(usageMonth.input_tokens)} · Cache ${monthCachePct}% · Out ${fmtTok(usageMonth.output_tokens)}) · Hoje: ${Number(usageToday.turns || 0)} turnos (${fmtReais(usageToday.estimated_cost_brl)})</div>
          </div>
          <div class="overview-tile">
            <div class="overview-tile-head"><span>Arquitetura de Prompt</span>${ico("file-text")}</div>
            <div class="overview-tile-val">${l3Len > 0 ? `${l3Len.toLocaleString("pt-BR")} car. específicos` : "Apenas Playbook"}</div>
            <div class="overview-tile-sub">Camada 2: <strong>${l2Custom ? "Personalizada" : "Padrão do nicho"}</strong> · <a href="#prompt" data-scroll-to="tn-sec-prompt" data-section-slug="prompt">Editar prompt</a></div>
          </div>
          <div class="overview-tile">
            <div class="overview-tile-head"><span>Follow-up Operacional</span>${ico("repeat")}</div>
            <div class="overview-tile-val">${t.followup_enabled ? `${fuSum.waiting_count} aguardando · ${fuSum.replied_count} resp.` : "Régua desligada"}</div>
            <div class="overview-tile-sub">${fSteps.length} etapas (${fSteps.map((s) => splitDelayUnit(s.delay_minutes).human).join(" → ")}) · <a href="#follow-up" data-scroll-to="tn-sec-followup" data-section-slug="follow-up">Abrir painel</a></div>
          </div>
          <div class="overview-tile">
            <div class="overview-tile-head"><span>Catálogo &amp; Agenda</span>${ico("bag")}</div>
            <div class="overview-tile-val">${catCount} itens · ${cal ? `${(cal.services || []).length} serviço(s)` : "Sem agenda"}</div>
            <div class="overview-tile-sub">${isServiceSegment ? "Serviços clínicos/consultivos (sem frete físico)" : `${zones.length} zona(s) de entrega`} · <a href="#catalog" data-scroll-to="tn-sec-catalogo" data-section-slug="catalog">Ver catálogo</a></div>
          </div>
        </div>
        ${modelUsageChips ? `<div class="chips" style="margin-top:10px"><span class="muted small">Quebra por modelo (${esc(usageMonth.period || "mês atual")}):</span>${modelUsageChips}</div>` : ""}
      </article>`;

        const navItems = [
          ["tn-sec-overview", "activity", "Visão geral"],
          ["tn-sec-geral", "settings", "Geral & plano"],
          ["tn-sec-prompt", "file-text", "Prompt"],
          ["tn-sec-followup", "repeat", "Follow-up"],
          ["tn-sec-catalogo", "bag", "Catálogo"],
          ...(showDeliverySec ? [["tn-sec-entregas", "truck", "Entregas"]] : []),
          ["tn-sec-negocio", "store", "Negócio"],
          ["tn-sec-agenda", "calendar", "Agenda"],
        ];
        const activeDomId = SECTION_MAP[S.activeSection || "overview"] || "tn-sec-overview";
        const sectionNav = navItems.map(([id, icon, label]) =>
          `<button type="button" class="section-link ${id === activeDomId ? "active" : ""}" data-scroll-to="${id}" data-section-slug="${esc(SECTION_CANONICAL[id] || "overview")}">${ico(icon)}${esc(label)}</button>`
        ).join("");

        const deliveryCard = showDeliverySec ? `
      <article class="card section" id="tn-sec-entregas">
        <div class="card-head"><h2>${ico("truck")}Entregas / Frete por cidade</h2><button class="btn btn-success btn-sm" data-act="add-zone">${ico("plus")}Adicionar cidade/zona</button></div>
        <div class="table-wrap"><table class="table">
          <thead><tr><th>Cidades</th><th>Frete (R$)</th><th>Prazo mín.</th><th>Prazo máx.</th><th>Dias</th><th>Observação</th><th></th></tr></thead>
          <tbody>${zoneRows}</tbody>
        </table></div>
      </article>` : `
      <div class="notice notice-info section" id="tn-sec-entregas">
        ${ico("info")}
        <div class="row-between grow">
          <span><strong>Entregas físicas / Frete oculto para este segmento (${esc(segLabel)}):</strong> Clínicas e serviços não utilizam regras de frete por bairro.</span>
          <button type="button" class="btn btn-sm btn-ghost" data-act="show-service-delivery">${ico("truck")}Exibir configuração de entregas mesmo assim</button>
        </div>
      </div>`;

        $("#tn-editor").innerHTML = `
      <nav class="section-nav" aria-label="Seções do cliente"><span class="section-nav-label">Seções</span>${sectionNav}</nav>
      ${overviewCard}
      <article class="card section" id="tn-sec-geral">
        <div class="card-head"><h2>${ico("settings")}Configurações gerais &amp; Plano Comercial</h2>${d.demo_data ? `<span class="chip tag-demo">DADOS DE DEMONSTRAÇÃO</span>` : `<span class="chip chip-ok">dados reais</span>`}</div>
        <h3 class="group-title">Identificação e plano</h3>
        <div class="form-grid cols-4">
          ${field("tenant_id", `<input value="${esc(t.tenant_id)}" disabled>`)}
          ${field("Nome de exibição", inp("tenant.display_name"), "span-2")}
          ${field("Segmento / Categoria", selPairs("tenant.segment", SEGMENT_OPTIONS, "generic"))}
          ${field("Nicho / Especialidade Livre", inp("tenant.niche_name", "str?", 'placeholder="ex.: Energia Solar, implantes, móveis planejados"'), "span-2")}
          ${field("Plano Comercial", selPairs("tenant.plan_tier", PLAN_OPTIONS, "pro", 'data-act="plan-tier"'), "span-2")}
          ${field("Franquia mensal (conversas/mês)", inp("tenant.monthly_turn_limit", "int?", 'type="number" min="100" placeholder="2500"'))}
          ${field("Fuso horário", inp("tenant.timezone", "str", 'placeholder="America/Belem"'))}
        </div>
        ${planSummaryCard}
        <h3 class="group-title">WhatsApp, CRM e modelo de IA</h3>
        <div class="form-grid cols-4">
          ${field("Provedor WhatsApp", sel("tenant.whatsapp_provider", ["waha", "astracalls"]))}
          ${field("Sessão WhatsApp", inp("tenant.whatsapp_session_id", "str?", 'placeholder="ex.: Danyllo"'))}
          ${field("CRM Nativo", sel("tenant.crm_provider", ["chatwoot", "ghl", "none"], 'data-act="crm-provider"'))}
          ${field("Modelo de IA", selPairs("tenant.llm_model", LLM_MODEL_OPTIONS, "gemini-3.8-flash"))}
          ${field("Intensidade Comercial (SDR)", selPairs("tenant.sales_intensity", SALES_INTENSITY_OPTIONS, "", 'data-type="str?"'), "span-2")}
          ${field("Nome do Agente (opcional)", inp("tenant.agent_name", "str?", 'placeholder="Ex.: Marcia (vazio = identifica pela empresa)"'))}
          ${field("Gênero do Agente", selPairs("tenant.agent_gender", AGENT_GENDER_OPTIONS, "neutral"))}
          ${field("Papel na abertura (Turno 1 — opcional)", inp("tenant.agent_greeting_role", "str?", 'placeholder="ex.: consultora de atendimento aqui da loja."'), "span-2")}
          ${field("Chave HMAC / Secret do Webhook", inp("tenant.webhook_secret", "str?", 'placeholder="opcional (sobrescreve .env)"'), "span-2")}
          <label class="field">
            <span class="row-between"><span>Silêncio para fechar o lote</span><strong id="tn-silence-val" class="mono num-badge">${esc(t.debounce_silence_seconds ?? S.overview?.debounce?.silence_seconds ?? 8)}s</strong></span>
            <input type="range" data-path="tenant.debounce_silence_seconds" data-type="num?" min="2" max="30" step="1" value="${esc(t.debounce_silence_seconds ?? S.overview?.debounce?.silence_seconds ?? 8)}">
          </label>
          <label class="field">
            <span class="row-between"><span>Teto da janela de espera</span><strong id="tn-max-window-val" class="mono num-badge">${esc(t.debounce_max_window_seconds ?? S.overview?.debounce?.max_window_seconds ?? 20)}s</strong></span>
            <input type="range" data-path="tenant.debounce_max_window_seconds" data-type="num?" min="5" max="60" step="1" value="${esc(t.debounce_max_window_seconds ?? S.overview?.debounce?.max_window_seconds ?? 20)}">
          </label>
        </div>
        <div class="check-grid">${chk("tenant.active", "Cliente ativo (webhook atende)")}${chk("tenant.split_messages", "Envio humanizado em partes (picotar mensagens longas)")}${chk("demo_data", "Dados de demonstração (demo_data)")}</div>
        <div class="divider"></div>
        <h3>${ico("plug")}CRM (${esc(t.crm_provider)}) &amp; Conectores Externos via API (ERP / Bling / Asaas / n8n)</h3>
        ${crmBlock}
        <div class="form-grid cols-3" style="margin-top:12px">
          ${field("Webhook de Saída / API Externa (ERP, n8n, Make, Asaas)", inp("tenant.external_webhook_url", "str?", 'placeholder="https://seu-erp-ou-n8n.com/webhook/lobo"'), "span-2")}
          ${field("Token Bearer da API Externa (opcional)", inp("tenant.external_api_token", "str?", 'type="password" placeholder="Bearer token opcional"'))}
        </div>
      </article>

      ${promptCard}

      ${followupCard}

      <article class="card section" id="tn-sec-catalogo">
        <div class="card-head"><h2>${ico("bag")}Catálogo &amp; Preços</h2><button class="btn btn-success btn-sm" data-act="new-item">${ico("plus")}Novo produto/serviço</button></div>
        <div class="form-grid cols-3" style="margin-bottom:12px">
          ${field("Estilo visual de Card (WhatsApp)", selPairs("catalog.card_style", CARD_STYLE_OPTIONS, "auto"), "span-2")}
          ${field("Validade máxima do preço (dias)", inp("catalog.price_max_age_days", "int?", 'type="number" min="1" placeholder="sem validade"'))}
        </div>
        <div class="table-wrap"><table class="table">
          <thead><tr><th>Código</th><th>Nome / categoria</th><th class="num">Preço</th><th class="num">Parcelas</th><th class="num">À vista</th><th>Estoque</th><th></th></tr></thead>
          <tbody>${catalogRows}</tbody>
        </table></div>
        <div class="form-grid cols-3">
          <label class="field span-3"><span>Sinônimos de busca</span>
            <textarea id="tn-synonyms" rows="4" class="mono" placeholder="casal: 138x188, duplo">${esc(synonymsText())}</textarea><small class="hint">Um por linha, no formato <code>termo: sinônimo1, sinônimo2</code>.</small></label>
        </div>
      </article>

      ${deliveryCard}

      <article class="card section" id="tn-sec-negocio">
        <div class="card-head"><div><h2>${ico("store")}Informações do negócio</h2><small class="muted">Usadas pela IA para responder sobre endereço, horários, garantia e pagamento.</small></div></div>
        <div class="form-grid cols-2">
          ${field("Endereço / localização", `<textarea data-path="business_info.location" data-type="del" rows="2">${esc(val("business_info.location") || "")}</textarea>`)}
          ${field("Horário de funcionamento", `<textarea data-path="business_info.hours" data-type="del" rows="2">${esc(val("business_info.hours") || "")}</textarea>`)}
          ${field("Garantia", `<textarea data-path="business_info.warranty" data-type="del" rows="2">${esc(val("business_info.warranty") || "")}</textarea>`)}
          ${field("Formas de pagamento", `<textarea data-path="business_info.payment_methods" data-type="del" rows="2">${esc(val("business_info.payment_methods") || "")}</textarea>`)}
        </div>
      </article>

      <article class="card section" id="tn-sec-agenda">
        <div class="card-head"><h2>${ico("calendar")}Agenda &amp; serviços agendáveis</h2></div>
        ${calendarBlock}
      </article>`;
        updatePermalinkLabel();
      }

      const editor = $("#tn-editor");
      editor.addEventListener("input", (ev) => {
        const el = ev.target;
        const maxChars = S.promptState?.max_layer_chars || 12000;
        if (el.id === "tn-inline-l2") {
          const defaultPb = (S.promptState?.segment_default_playbook || "").trim();
          const trimmed = el.value.trim();
          const isCustom = !!trimmed && trimmed !== defaultPb;
          S.draft.tenant.playbook_override = isCustom ? el.value : null;
          const cnt = $("#tn-inline-l2-count");
          if (cnt) cnt.textContent = `${el.value.length.toLocaleString("pt-BR")} / ${maxChars.toLocaleString("pt-BR")} car.`;
          const badge = $("#tn-inline-l2-badge");
          if (badge) {
            badge.className = `chip ${isCustom ? "chip-info" : "chip-ok"}`;
            badge.textContent = isCustom ? "Personalizado neste cliente" : "Usando padrão do segmento";
          }
          setDirty(true);
          return;
        }
        if (el.id === "tn-inline-l3") {
          S.draft.tenant.custom_instructions = el.value.trim() ? el.value : null;
          const cnt = $("#tn-inline-l3-count");
          if (cnt) cnt.textContent = `${el.value.length.toLocaleString("pt-BR")} / ${maxChars.toLocaleString("pt-BR")} car.`;
          const badge = $("#tn-inline-l3-badge");
          if (badge) {
            badge.className = `chip ${el.value.trim() ? "chip-ok" : "chip-warn"}`;
            badge.textContent = el.value.trim() ? `${el.value.length.toLocaleString("pt-BR")} caracteres ativos` : "Vazio (recomendado preencher)";
          }
          setDirty(true);
          return;
        }
        if (el.id === "fu-op-search") {
          S.fuFilter.q = el.value;
          S.fuFilter.page = 1;
          refreshFollowupOperationalDom({ preserveSearchFocus: true });
          return;
        }
        if (el.id === "tn-json") {
          try { S.draft = JSON.parse(el.value); S.jsonError = null; $("#tn-json-error").classList.add("hidden"); }
          catch (e) { S.jsonError = e.message; const box = $("#tn-json-error"); box.textContent = `JSON inválido: ${e.message}`; box.classList.remove("hidden"); }
          setDirty(true);
          return;
        }
        if (el.id === "tn-synonyms") {
          const syn = {};
          el.value.split("\n").forEach((line) => {
            const [k, rest] = line.split(":");
            if (k && k.trim() && rest !== undefined) syn[k.trim()] = rest.split(",").map((x) => x.trim()).filter(Boolean);
          });
          setPath(S.draft, "catalog.synonyms", syn);
          setDirty(true);
          return;
        }
        if (el.dataset.fuNum !== undefined || el.dataset.fuUnit !== undefined) {
          const idx = Number(el.dataset.fuNum ?? el.dataset.fuUnit);
          const row = el.closest("tr[data-fu-row]");
          if (row) {
            const num = Math.max(1, parseInt(row.querySelector(`[data-fu-num="${idx}"]`).value, 10) || 1);
            const unit = row.querySelector(`[data-fu-unit="${idx}"]`).value;
            const mult = unit === "days" ? 1440 : unit === "hours" ? 60 : 1;
            const mins = Math.min(43200, num * mult);
            const steps = ensureFollowupSteps(S.draft.tenant);
            if (steps[idx]) {
              steps[idx].delay_minutes = mins;
              if (idx === 0) S.draft.tenant.followup_delay_minutes = mins;
            }
            setDirty(true);
          }
          return;
        }
        if (!el.dataset.path) return;
        if (el.dataset.path === "tenant.debounce_silence_seconds") {
          const lbl = $("#tn-silence-val");
          if (lbl) lbl.textContent = `${el.value}s`;
          const sNum = Number(el.value);
          const curMax = Number(S.draft.tenant.debounce_max_window_seconds ?? S.overview?.debounce?.max_window_seconds ?? 20);
          if (curMax <= sNum) {
            const nextMax = Math.min(60, sNum + 5);
            S.draft.tenant.debounce_max_window_seconds = nextMax;
            const maxInput = editor.querySelector('[data-path="tenant.debounce_max_window_seconds"]');
            if (maxInput) maxInput.value = nextMax;
            const maxLbl = $("#tn-max-window-val");
            if (maxLbl) maxLbl.textContent = `${nextMax}s`;
          }
        } else if (el.dataset.path === "tenant.debounce_max_window_seconds") {
          const lbl = $("#tn-max-window-val");
          if (lbl) lbl.textContent = `${el.value}s`;
        }
        setPath(S.draft, el.dataset.path, convert(el));
        setDirty(true);
      });
      editor.addEventListener("change", (ev) => {
        const el = ev.target;
        if (el.id === "fu-op-step") {
          S.fuFilter.step = el.value;
          S.fuFilter.page = 1;
          refreshFollowupOperationalDom();
          return;
        }
        if (el.id === "fu-op-state") {
          S.fuFilter.state = el.value;
          S.fuFilter.page = 1;
          refreshFollowupOperationalDom();
          return;
        }
        if (el.id === "fu-op-sort") {
          S.fuFilter.sort = el.value;
          S.fuFilter.page = 1;
          refreshFollowupOperationalDom();
          return;
        }
        if (el.dataset.act === "crm-provider") {
          if (el.value === "chatwoot" && !S.draft.crm?.chatwoot) {
            setPath(S.draft, "crm.chatwoot", {
              account_id: 1,
              assignee_means_human: false,
              kanban_enabled: false,
              kanban_stage_map: {},
              sync_items_to_card: true,
              create_closer_task_on_handoff: true,
              allow_crm_in_sandbox: false,
            });
          }
          if (el.value === "ghl" && !S.draft.crm?.ghl) {
            setPath(S.draft, "crm.ghl", {
              token_setting: "ghl_vizzu_api_token",
              location_setting: "ghl_vizzu_location_id",
              assignee_means_human: false,
              kanban_enabled: false,
              kanban_stage_map: {},
              sync_items_to_card: true,
              create_closer_task_on_handoff: true,
              allow_crm_in_sandbox: false,
            });
          }
          renderTenant();
        } else if (el.dataset.act === "kanban-toggle") {
          const prov = el.dataset.crmProv || S.draft.tenant.crm_provider || "chatwoot";
          const pfx = prov === "ghl" ? "crm.ghl" : "crm.chatwoot";
          setPath(S.draft, `${pfx}.kanban_enabled`, !!el.checked);
          const cfgObj = S.draft.crm?.[prov];
          if (cfgObj) {
            if (cfgObj.sync_items_to_card === undefined) cfgObj.sync_items_to_card = true;
            if (cfgObj.create_closer_task_on_handoff === undefined) cfgObj.create_closer_task_on_handoff = true;
            if (!cfgObj.kanban_stage_map) cfgObj.kanban_stage_map = {};
          }
          setDirty(true);
          renderTenant();
        } else if (el.dataset.act === "kanban-funnel") {
          const prov = el.dataset.crmProv || S.draft.tenant.crm_provider || "chatwoot";
          const pfx = prov === "ghl" ? "crm.ghl" : "crm.chatwoot";
          setPath(S.draft, `${pfx}.kanban_funnel_id`, convert(el));
          setDirty(true);
          renderTenant();
        } else if (el.dataset.act === "kanban-stage") {
          const prov = el.dataset.crmProv || S.draft.tenant.crm_provider || "chatwoot";
          const skey = el.dataset.stageKey;
          const cfgObj = S.draft.crm?.[prov];
          if (skey && cfgObj) {
            if (!cfgObj.kanban_stage_map) cfgObj.kanban_stage_map = {};
            if (prov === "ghl") {
              const sval = String(el.value || "").trim();
              if (sval) cfgObj.kanban_stage_map[skey] = sval;
              else delete cfgObj.kanban_stage_map[skey];
            } else {
              const nval = el.value === "" ? null : parseInt(el.value, 10);
              if (nval && Number.isFinite(nval) && nval >= 1) cfgObj.kanban_stage_map[skey] = nval;
              else delete cfgObj.kanban_stage_map[skey];
            }
            setDirty(true);
          }
        } else if (el.dataset.act === "plan-tier") {
          const spec = PLAN_SPECS[el.value] || PLAN_SPECS.pro;
          S.draft.tenant.plan_tier = el.value;
          S.draft.tenant.monthly_turn_limit = spec.monthly_turn_limit;
          if (!spec.followup_allowed) {
            S.draft.tenant.followup_enabled = false;
          }
          setDirty(true);
          renderTenant();
          toast("ok", `${spec.name} selecionado`, `${spec.price} · Franquia ajustada para ${spec.monthly_turn_limit.toLocaleString("pt-BR")} conversas/mês`);
        } else if (el.dataset.fuUnit !== undefined) {
          renderTenant();
        } else if (el.dataset.path && el.tagName === "SELECT") {
          setPath(S.draft, el.dataset.path, convert(el));
          setDirty(true);
        }
      });
      editor.addEventListener("click", async (ev) => {
        const fuViewBtn = ev.target.closest("button[data-fu-view]");
        if (fuViewBtn) {
          S.fuFilter.view = fuViewBtn.dataset.fuView;
          refreshFollowupOperationalDom();
          return;
        }
        const fuPageBtn = ev.target.closest("button[data-fu-page]");
        if (fuPageBtn && !fuPageBtn.disabled) {
          S.fuFilter.page = Number(fuPageBtn.dataset.fuPage) || 1;
          refreshFollowupOperationalDom();
          return;
        }
        const fuHistBtn = ev.target.closest("button[data-fu-history]");
        if (fuHistBtn && S.tenant) {
          openFollowupHistoryModal(fuHistBtn.dataset.fuHistory);
          return;
        }
        const fuPauseBtn = ev.target.closest("button[data-fu-pause]");
        if (fuPauseBtn && S.tenant) {
          const phone = fuPauseBtn.dataset.fuPause;
          const reason = prompt("Motivo da pausa do follow-up para este lead (opcional):", "Pausado manualmente pelo painel");
          if (reason === null) return;
          const tid = S.tenant.tenant.tenant_id;
          const r = await act(fuPauseBtn, "Follow-up pausado para o lead", () => api("POST", `/api/admin/tenants/${encodeURIComponent(tid)}/followup/${encodeURIComponent(phone)}/pause`, { reason: reason.trim() || "Pausado manualmente pelo painel" }));
          if (r.ok) await reloadFollowupBoard();
          return;
        }
        const fuResumeBtn = ev.target.closest("button[data-fu-resume]");
        if (fuResumeBtn && S.tenant) {
          const phone = fuResumeBtn.dataset.fuResume;
          const tid = S.tenant.tenant.tenant_id;
          const r = await act(fuResumeBtn, "Follow-up retomado para o lead", () => api("POST", `/api/admin/tenants/${encodeURIComponent(tid)}/followup/${encodeURIComponent(phone)}/resume`, {}));
          if (r.ok) await reloadFollowupBoard();
          return;
        }

        const btn = ev.target.closest("button[data-act]");
        if (!btn) return;
        const i = Number(btn.dataset.i);
        const d = S.draft;
        switch (btn.dataset.act) {
          case "discover-kanban": {
            const tid = d.tenant.tenant_id;
            const prov = btn.dataset.crmProv || d.tenant.crm_provider || "chatwoot";
            const params = new URLSearchParams({ provider: prov });
            if (prov === "ghl") {
              const g = d.crm?.ghl || {};
              if (g.location_id) params.set("location_id", g.location_id);
              if (g.token_setting) params.set("token_setting", g.token_setting);
              if (g.location_setting) params.set("location_setting", g.location_setting);
            } else {
              const accId = Number(d.crm?.chatwoot?.account_id || 0);
              if (accId >= 1) params.set("account_id", String(accId));
            }
            const label = prov === "ghl" ? "Pipelines carregados do GoHighLevel" : "Funis carregados do ChatCRM";
            const r = await act(btn, label, () => api("GET", `/api/admin/tenants/${encodeURIComponent(tid)}/crm/kanban/discover?${params.toString()}`));
            if (r.ok && r.data) {
              S.kanbanDiscover[`${tid}:${prov}`] = r.data;
              const funnels = r.data.funnels || [];
              const pfx = prov === "ghl" ? "crm.ghl" : "crm.chatwoot";
              const curFunnel = d.crm?.[prov]?.kanban_funnel_id;
              if (funnels.length && !curFunnel) {
                setPath(S.draft, `${pfx}.kanban_funnel_id`, prov === "ghl" ? String(funnels[0].id) : Number(funnels[0].id));
                setDirty(true);
              }
              toast("ok", prov === "ghl" ? "GoHighLevel conectado" : "ChatCRM conectado", `${funnels.length} ${prov === "ghl" ? "pipeline(s)" : "funil(is)"} e ${(r.data.sequences || []).length} ${prov === "ghl" ? "workflow(s)" : "sequência(s)"} carregados.`);
              renderTenant();
            }
            return;
          }
          case "refresh-fu-board": {
            await reloadFollowupBoard(btn);
            return;
          }
          case "save-inline-prompt": {
            const tid = d.tenant.tenant_id;
            const l2El = $("#tn-inline-l2");
            const l3El = $("#tn-inline-l3");
            const defaultPb = S.promptState?.segment_default_playbook || "";
            const l2Val = l2El ? l2El.value : (d.tenant.playbook_override || "");
            const l3Val = l3El ? l3El.value : (d.tenant.custom_instructions || "");
            const draft = {
              playbook_override: prNorm(l2Val) && prNorm(l2Val) !== prNorm(defaultPb) ? prNorm(l2Val) : null,
              custom_instructions: prNorm(l3Val),
            };
            openPromptConfirm({
              tenantId: tid,
              draft,
              origL2: prNorm(S.tenant?.tenant?.playbook_override),
              origL3: prNorm(S.tenant?.tenant?.custom_instructions),
              defaultPlaybook: defaultPb,
              triggerBtn: btn,
            });
            return;
          }
          case "reset-inline-l2": {
            d.tenant.playbook_override = null;
            setDirty(true);
            renderTenant();
            toast("ok", "Camada 2 restaurada ao padrão do segmento", "Clique em “Salvar Prompt deste Cliente” ou “Salvar e aplicar” para gravar.");
            return;
          }
          case "show-service-delivery": {
            S.showServiceDelivery = true;
            renderTenant();
            return;
          }
          case "add-fu-step": {
            const steps = ensureFollowupSteps(d.tenant);
            const nextNum = steps.length + 1;
            steps.push({ step: nextNum, delay_minutes: 4320, label: `${nextNum}º Toque`, strategy: "objection_break", custom_message: null });
            d.tenant.followup_max_attempts = steps.length;
            break;
          }
          case "del-fu-step": {
            const steps = ensureFollowupSteps(d.tenant);
            if (steps.length <= 1) { toast("err", "A régua precisa de ao menos 1 etapa", "Para desligar, desmarque a opção de Follow-up Automático."); return; }
            steps.splice(i, 1);
            steps.forEach((s, idx) => { s.step = idx + 1; });
            d.tenant.followup_max_attempts = steps.length;
            break;
          }
          case "reset-fu-steps": {
            d.tenant.followup_steps = clone(DEFAULT_FOLLOWUP_STEPS);
            d.tenant.followup_delay_minutes = 120;
            d.tenant.followup_max_attempts = 4;
            toast("ok", "Régua restaurada", "Cadência progressiva: 2h → +1 dia → +3 dias → +7 dias");
            break;
          }
          case "test-fu-dryrun": {
            const r = await act(btn, "Simulação da Régua de Follow-up concluída", () => api("POST", "/api/admin/followup/run", { tenant_id: d.tenant.tenant_id, dry_run: true, force: true }));
            const outEl = $("#fu-dryrun-result");
            if (r.ok && outEl) {
              outEl.innerHTML = r.data.eligible_count > 0
                ? `<span class="text-ok">${ico("check-circle")}</span> <strong>${r.data.eligible_count} contato(s)</strong> receberiam follow-up agora: <em>"${esc(r.data.eligible[0].message.slice(0, 110))}…"</em>`
                : `${ico("info")} <strong>${r.data.evaluated} conversa(s) avaliada(s)</strong> — nenhum lead aguardando retorno neste momento.`;
            }
            return;
          }
          case "run-fu-now": {
            if (!confirm("Executar uma varredura real da régua de follow-up para enviar os toques que já venceram o prazo deste cliente?")) return;
            const r = await act(btn, "Varredura de Follow-up executada", () => api("POST", "/api/admin/followup/run", { tenant_id: d.tenant.tenant_id, dry_run: false, force: false }));
            const outEl = $("#fu-dryrun-result");
            if (r.ok && outEl) {
              outEl.innerHTML = `${ico("send")} <strong>${r.data.sent_count} mensagem(ns)</strong> enviada(s) (${r.data.evaluated} conversa(s) avaliada(s)).`;
              await reloadFollowupBoard();
            }
            return;
          }
          case "add-zone": (d.delivery ||= { zones: [] }).zones.push({ cities: [], fee: "0.00", lead_time_days_min: 1, lead_time_days_max: 2, business_days: true }); break;
          case "del-zone": d.delivery.zones.splice(i, 1); break;
          case "add-service": d.calendar.services.push({ service_id: `servico_${d.calendar.services.length + 1}`, name: "Novo serviço", duration_minutes: 30, capacity: 1 }); break;
          case "del-service":
            if (d.calendar.services.length <= 1) { toast("err", "A agenda precisa de ao menos 1 serviço", "Use “Desativar agenda” para remover tudo."); return; }
            d.calendar.services.splice(i, 1); break;
          case "enable-calendar":
            d.calendar = {
              services: [{ service_id: "visita", name: "Visita / reunião", duration_minutes: 30, capacity: 1 }],
              working_hours: { mon: ["09:00-18:00"], tue: ["09:00-18:00"], wed: ["09:00-18:00"], thu: ["09:00-18:00"], fri: ["09:00-18:00"] },
              slot_step_minutes: 30, min_notice_minutes: 120, horizon_days: 14, blackout_dates: []
            };
            break;
          case "disable-calendar": if (!confirm("Desativar a agenda deste cliente?")) return; d.calendar = null; break;
          case "new-item": openItem(null); return;
          case "open-prompt": openPrompt(); return;
          case "edit-item": openItem(i); return;
          case "del-item": {
            const it = d.catalog.items[i];
            if (!confirm(`Excluir "${it.name}" do catálogo?`)) return;
            d.catalog.items.splice(i, 1);
            setDirty(true);
            await saveTenant(null, `Item “${it.name}” excluído e aplicado`);
            return;
          }
          default: return;
        }
        setDirty(true);
        renderTenant();
      });

      async function saveTenant(btn, okTitle = "Cliente salvo e aplicado imediatamente") {
        if (!S.draft) return { ok: false };
        if (S.jsonError) { toast("err", "Corrija o JSON antes de salvar", S.jsonError); return { ok: false }; }
        const id = S.tenant.tenant.tenant_id;
        const r = await act(btn, okTitle, () => api("PUT", `/api/admin/tenants/${encodeURIComponent(id)}`, S.draft),
          { okMsg: "Validado (Pydantic), gravado no JSON e recarregado em memória.", errTitle: "Erro ao salvar cliente" });
        if (r.ok) {
          S.tenant = r.data.tenant;
          S.draft = clone(r.data.tenant);
          setDirty(false);
          const idx = S.tenants.findIndex((t) => t.tenant_id === id);
          if (idx >= 0) S.tenants[idx] = r.data.summary;
          fillTenantSelects();
          $("#tn-select").value = id;
          const pr = await api("GET", `/api/admin/tenants/${encodeURIComponent(id)}/prompt`);
          if (pr.ok) S.promptState = pr.data;
          renderTenant();
        }
        return r;
      }
      $("#btn-tn-save").addEventListener("click", (ev) => saveTenant(ev.currentTarget));
      $("#btn-tn-discard").addEventListener("click", () => {
        S.draft = clone(S.tenant);
        S.jsonError = null;
        setDirty(false);
        renderTenant();
        toast("ok", "Alterações descartadas");
      });

      // ------------------------------------------------------------------ editor do System Prompt (camadas 2/3)
      const PR = { data: null, original: { l2: null, l3: null }, tenantId: null, pendingSave: null, triggerBtn: null };
      const prNorm = (v) => (String(v ?? "").replace(/\r\n/g, "\n").trim() || null);

      function prDraft() {
        return {
          playbook_override: $("#pr-l2-custom").checked ? prNorm($("#pr-l2").value) : null,
          custom_instructions: prNorm($("#pr-l3").value),
        };
      }
      function prChanged() {
        const d = prDraft();
        return d.playbook_override !== PR.original.l2 || d.custom_instructions !== PR.original.l3;
      }
      function setPrTab(name) {
        $$("#dlg-prompt .subtab").forEach((b) => b.classList.toggle("active", b.dataset.prtab === name));
        $$("#dlg-prompt .prpane").forEach((p) => p.classList.toggle("active", p.dataset.prpane === name));
      }
      function updatePrCounts() {
        const max = PR.data?.max_layer_chars || 12000;
        const l2 = $("#pr-l2").value.length, l3 = $("#pr-l3").value.length;
        $("#pr-l2-count").textContent = `${l2.toLocaleString("pt-BR")} / ${max.toLocaleString("pt-BR")}`;
        $("#pr-l3-count").textContent = `${l3.toLocaleString("pt-BR")} / ${max.toLocaleString("pt-BR")}`;
        $("#pr-dirty").textContent = prChanged() ? "● Alterações não salvas no prompt" : "";
      }
      function syncPrL2() {
        const custom = $("#pr-l2-custom").checked;
        const ta = $("#pr-l2");
        ta.readOnly = false;
        if (!custom) ta.value = PR.data?.segment_default_playbook || "";
        $("#pr-l2-hint").textContent = custom
          ? "Playbook personalizado ativo para este cliente. Desmarque para restaurar o padrão do segmento."
          : `Exibindo o padrão do segmento "${PR.data?.segment || ""}". Ao editar o texto abaixo, a personalização é ativada automaticamente.`;
        updatePrCounts();
      }
      function renderPrHistory(revs) {
        const box = $("#pr-history");
        if (!revs || !revs.length) { box.innerHTML = `<div class="empty">Nenhuma versão anterior salva ainda.</div>`; return; }
        box.innerHTML = revs.map((r, i) => `
      <div class="list-item">
        <div class="grow"><strong>${esc(r.saved_at ? new Date(r.saved_at).toLocaleString("pt-BR") : r.revision)}</strong>
          <div class="muted small">Camada 2: ${r.playbook_override ? `personalizada (${r.playbook_override.length} car.)` : "padrão do segmento"} · Camada 3: ${r.custom_instructions ? `${r.custom_instructions.length} car.` : "vazia"}</div></div>
        <button class="btn btn-sm" data-pr-rev="${i}">${ico("upload")}Carregar no editor</button>
      </div>`).join("");
      }
      function applyPromptState(state) {
        PR.data = state;
        PR.original = { l2: prNorm(state.playbook_override), l3: prNorm(state.custom_instructions) };
        $("#pr-l2-custom").checked = !!PR.original.l2;
        $("#pr-l2").value = PR.original.l2 || state.segment_default_playbook || "";
        $("#pr-l3").value = PR.original.l3 || "";
        $("#pr-compiled").textContent = state.compiled_preview || "";
        $("#pr-compiled-meta").textContent = state.compiled_chars ? `· ${state.compiled_chars.toLocaleString("pt-BR")} caracteres` : "";
        renderPrHistory(state.revisions);
        syncPrL2();
      }
      async function openPrompt() {
        if (!S.tenant) return;
        const id = S.tenant.tenant.tenant_id;
        const r = await api("GET", `/api/admin/tenants/${encodeURIComponent(id)}/prompt`);
        if (!r.ok) { toast("err", "Falha ao carregar o System Prompt", r.error, r.ms); return; }
        S.promptState = r.data;
        PR.tenantId = id;
        $("#pr-tenant-label").textContent = `· ${S.tenant.tenant.display_name} (${id})`;
        applyPromptState(r.data);
        setPrTab("l3");
        $("#dlg-prompt").showModal();
      }
      function closePrompt() {
        if (prChanged() && !confirm("Há alterações não salvas no prompt. Descartar?")) return;
        $("#dlg-prompt").close();
      }
      function lineDelta(before, after) {
        const a = new Set(String(before || "").split("\n").map((l) => l.trim()).filter(Boolean));
        const b = new Set(String(after || "").split("\n").map((l) => l.trim()).filter(Boolean));
        let added = 0, removed = 0;
        b.forEach((l) => { if (!a.has(l)) added++; });
        a.forEach((l) => { if (!b.has(l)) removed++; });
        return `+${added} / −${removed} linhas`;
      }
      function openPromptConfirm({ tenantId, draft, origL2, origL3, defaultPlaybook, triggerBtn = null }) {
        const items = [];
        if (draft.playbook_override !== origL2) {
          const from = origL2 ? "personalizado" : "padrão do segmento";
          const to = draft.playbook_override ? `personalizado (${draft.playbook_override.length.toLocaleString("pt-BR")} car.)` : "padrão do segmento";
          items.push(`<li><strong>Camada 2 · Playbook:</strong> ${esc(from)} → ${esc(to)} <span class="muted">(${esc(lineDelta(origL2 || defaultPlaybook, draft.playbook_override || defaultPlaybook))})</span></li>`);
        }
        if (draft.custom_instructions !== origL3) {
          items.push(`<li><strong>Camada 3 · Instruções:</strong> ${(origL3 || "").length.toLocaleString("pt-BR")} → ${(draft.custom_instructions || "").length.toLocaleString("pt-BR")} caracteres <span class="muted">(${esc(lineDelta(origL3, draft.custom_instructions))})</span></li>`);
        }
        if (!items.length) {
          toast("ok", "Nada para salvar", "O prompt está igual à versão aplicada.");
          return;
        }
        PR.tenantId = tenantId;
        PR.pendingSave = draft;
        PR.triggerBtn = triggerBtn;
        $("#prc-summary").innerHTML = items.join("");
        $("#prc-expected").textContent = tenantId;
        const inp = $("#prc-input");
        inp.value = "";
        inp.placeholder = tenantId;
        $("#prc-ok").disabled = true;
        $("#dlg-prompt-confirm").showModal();
        inp.focus();
      }

      $("#dlg-prompt").addEventListener("click", (ev) => {
        const tab = ev.target.closest("[data-prtab]");
        if (tab) { setPrTab(tab.dataset.prtab); return; }
        const rev = ev.target.closest("[data-pr-rev]");
        if (rev) {
          const r = PR.data?.revisions?.[Number(rev.dataset.prRev)];
          if (!r) return;
          $("#pr-l2-custom").checked = !!r.playbook_override;
          $("#pr-l2").value = r.playbook_override || PR.data.segment_default_playbook || "";
          $("#pr-l3").value = r.custom_instructions || "";
          syncPrL2();
          setPrTab("l2");
          toast("ok", "Versão carregada no editor", "Revise e clique em “Salvar alterações…” para aplicar.");
        }
      });
      $("#dlg-prompt").addEventListener("cancel", (ev) => { ev.preventDefault(); closePrompt(); });
      $("#pr-close").addEventListener("click", closePrompt);
      $("#pr-cancel").addEventListener("click", closePrompt);
      $("#pr-l2-custom").addEventListener("change", syncPrL2);
      $("#pr-l2").addEventListener("input", () => {
        if (!$("#pr-l2-custom").checked) {
          $("#pr-l2-custom").checked = true;
          $("#pr-l2-hint").textContent = "Playbook personalizado ativo para este cliente. Desmarque para restaurar o padrão do segmento.";
        }
        updatePrCounts();
      });
      $("#pr-l3").addEventListener("input", updatePrCounts);
      $("#pr-l2-copy").addEventListener("click", () => {
        $("#pr-l2-custom").checked = true;
        $("#pr-l2").value = PR.data?.segment_default_playbook || "";
        syncPrL2();
        $("#pr-l2").focus();
      });
      $("#pr-preview").addEventListener("click", async (ev) => {
        const r = await act(ev.currentTarget, "Prévia do prompt atualizada",
          () => api("POST", `/api/admin/tenants/${encodeURIComponent(PR.tenantId)}/prompt/preview`, prDraft()),
          { okMsg: "Compilado com o rascunho (nada foi gravado)." });
        if (r.ok) {
          $("#pr-compiled").textContent = r.data.compiled_preview;
          $("#pr-compiled-meta").textContent = `· ${r.data.compiled_chars.toLocaleString("pt-BR")} caracteres (rascunho)`;
        }
      });
      $("#pr-save").addEventListener("click", (ev) => {
        openPromptConfirm({
          tenantId: PR.tenantId,
          draft: prDraft(),
          origL2: PR.original.l2,
          origL3: PR.original.l3,
          defaultPlaybook: PR.data?.segment_default_playbook || "",
          triggerBtn: ev.currentTarget,
        });
      });
      $("#prc-input").addEventListener("input", (ev) => { $("#prc-ok").disabled = ev.target.value.trim() !== PR.tenantId; });
      $("#dlg-prompt-confirm").addEventListener("close", async () => {
        const dlg = $("#dlg-prompt-confirm");
        if (dlg.returnValue !== "confirm" || !PR.pendingSave) {
          PR.pendingSave = null;
          PR.triggerBtn = null;
          return;
        }
        dlg.returnValue = "";
        const targetId = PR.tenantId;
        const triggerBtn = PR.triggerBtn || $("#pr-save");
        const body = { ...PR.pendingSave, confirm_tenant_id: $("#prc-input").value.trim() };
        PR.pendingSave = null;
        PR.triggerBtn = null;
        const r = await act(triggerBtn, "System Prompt atualizado e aplicado",
          () => api("PUT", `/api/admin/tenants/${encodeURIComponent(targetId)}/prompt`, body),
          { okMsg: (data) => (data.backup_revision ? `Versão anterior salva no histórico (${data.backup_revision}).` : "Aplicado imediatamente."), errTitle: "Erro ao salvar o prompt" });
        if (!r.ok) return;
        S.promptState = r.data.prompt;
        applyPromptState(r.data.prompt);
        // Mantém o editor do cliente coerente (evita sobrescrever o prompt com um rascunho antigo)
        ["playbook_override", "custom_instructions"].forEach((k) => {
          if (S.tenant?.tenant) S.tenant.tenant[k] = r.data.tenant.tenant[k] ?? null;
          if (S.draft?.tenant) S.draft.tenant[k] = r.data.tenant.tenant[k] ?? null;
        });
        const idx = S.tenants.findIndex((t) => t.tenant_id === targetId);
        if (idx >= 0 && r.data.summary) S.tenants[idx] = r.data.summary;
        if (S.tenant && S.draft) setDirty(JSON.stringify(S.draft) !== JSON.stringify(S.tenant));
        renderTenant();
      });

      // ------------------------------------------------------------------ modal item
      const F = (form, name) => form.elements.namedItem(name);
      let editingIndex = null;

      function resolvedCardStyle() {
        const chosen = S.draft?.catalog?.card_style || "auto";
        if (chosen !== "auto") return chosen;
        const seg = S.draft?.tenant?.segment || "generic";
        if (["mattress", "retail", "automotive", "real_estate"].includes(seg)) return "retail_showcase";
        if (["psychology", "clinic", "dental", "aesthetics", "law", "education", "pools"].includes(seg)) return "service_clean";
        return "conversational";
      }

      function renderItemCardPreview() {
        const f = $("#form-item");
        const box = $("#item-card-preview");
        if (!f || !box) return;
        const style = resolvedCardStyle();
        if (style === "conversational") {
          box.textContent = "(Estilo 'conversacional' selecionado: o agente responde em texto corrido natural sem card estruturado.)";
          return;
        }
        const name = F(f, "name").value.trim() || "Nome do Item";
        const brand = F(f, "brand")?.value.trim() || "";
        const sub = F(f, "subtitle")?.value.trim() || brand || "";
        const combo = F(f, "combo_label")?.value.trim() || "";
        const specs = (F(f, "specs")?.value || "").split("\n").map((s) => s.trim()).filter(Boolean).slice(0, 6);
        const onReq = F(f, "on_request").checked;
        const rawAmount = onReq ? null : parseMoney(F(f, "amount").value);
        const rawCash = onReq ? null : parseMoney(F(f, "cash_amount").value);
        const amount = rawAmount != null && isFinite(Number(rawAmount)) ? Number(rawAmount) : null;
        const cash = rawCash != null && isFinite(Number(rawCash)) ? Number(rawCash) : null;
        const nInst = Number(F(f, "max_installments").value) || 1;
        const intFree = F(f, "interest_free").checked;
        const fmtBrl = (v) => (v == null || !isFinite(Number(v)) ? "R$ —" : Number(v).toLocaleString("pt-BR", { style: "currency", currency: "BRL" }));

        if (style === "retail_showcase") {
          const blocks = [`*${name}*`];
          if (sub) blocks.push(sub.toUpperCase());
          if (specs.length) blocks.push(specs.map((s) => `✅ ${s}`).join("\n"));
          if (combo) blocks.push(`👉 *${combo}*`);
          if (amount != null) {
            if (cash != null && cash !== amount) {
              blocks.push(`💵 *À vista:* ${fmtBrl(cash)}\n💳 *No cartão:* ${fmtBrl(amount)}`);
            } else {
              blocks.push(`💵 *Valor:* ${fmtBrl(amount)}`);
            }
            if (nInst > 1) {
              blocks.push(intFree ? `👉 *Até ${nInst}x de ${fmtBrl(amount / nInst)} no cartão de crédito sem juros*`
                : `👉 *Parcelamento:* em até ${nInst}x no cartão (com juros da operadora)`);
            }
          }
          box.textContent = blocks.join("\n\n");
        } else {
          const head = sub ? `*${name}*\n${sub}` : `*${name}*`;
          const blocks = [head];
          if (specs.length) blocks.push(specs.map((s) => `• ${s}`).join("\n"));
          if (amount != null) {
            const lines = [`Investimento: ${fmtBrl(amount)}`];
            if (cash != null && cash !== amount) lines.push(`À vista: ${fmtBrl(cash)}`);
            if (nInst > 1) {
              lines.push(intFree ? `Parcelamento: em até ${nInst}x de ${fmtBrl(amount / nInst)} no cartão sem juros`
                : `Parcelamento: em até ${nInst}x no cartão com juros da operadora`);
            }
            blocks.push(lines.join("\n"));
          }
          box.textContent = blocks.join("\n\n");
        }
        renderItemMediaThumbs();
      }

      function renderItemMediaThumbs() {
        const f = $("#form-item");
        const box = $("#item-media-thumbs");
        if (!f || !box) return;
        const imgs = (F(f, "images")?.value || "").split("\n").map((s) => s.trim()).filter(Boolean);
        const vids = (F(f, "videos")?.value || "").split("\n").map((s) => s.trim()).filter(Boolean);
        if (!imgs.length && !vids.length) { box.innerHTML = ""; return; }
        box.innerHTML = [
          ...imgs.map((u, idx) => `<div class="item-media-chip"><img class="pg-media-thumb" src="${esc(u)}" alt="Foto ${idx + 1}"><button type="button" class="item-media-del" data-media-kind="images" data-media-idx="${idx}" title="Remover imagem" aria-label="Remover imagem">×</button></div>`),
          ...vids.map((u, idx) => `<span class="pg-media-badge">${ico("play")}Vídeo ${idx + 1}<button type="button" class="item-media-del-inline" data-media-kind="videos" data-media-idx="${idx}" title="Remover vídeo" aria-label="Remover vídeo">×</button></span>`),
        ].join("");
      }

      $("#item-media-thumbs")?.addEventListener("click", async (ev) => {
        const delBtn = ev.target.closest("[data-media-kind]");
        if (!delBtn) return;
        const f = $("#form-item");
        const kind = delBtn.dataset.mediaKind;
        const idx = Number(delBtn.dataset.mediaIdx);
        const area = F(f, kind);
        const list = (area?.value || "").split("\n").map((s) => s.trim()).filter(Boolean);
        const removedUrl = list.splice(idx, 1)[0];
        area.value = list.join("\n");
        renderItemMediaThumbs();
        const tid = S.draft?.tenant?.tenant_id;
        const iid = F(f, "item_id")?.value.trim();
        if (tid && iid && removedUrl && removedUrl.startsWith(`/media/catalog/${tid}/`)) {
          await api("DELETE", `/api/admin/tenants/${encodeURIComponent(tid)}/catalog/${encodeURIComponent(iid)}/media?url=${encodeURIComponent(removedUrl)}`);
        }
      });

      async function uploadItemMedia(fileInput, targetField) {
        const files = Array.from(fileInput.files || []);
        if (!files.length || !S.draft?.tenant?.tenant_id) return;
        const f = $("#form-item");
        let iid = F(f, "item_id").value.trim();
        if (!iid) {
          iid = (F(f, "name").value.trim().toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "")) || "item";
          F(f, "item_id").value = iid;
        }
        const token = localStorage.getItem(TOKEN_KEY);
        const headers = token ? { "X-Admin-Token": token } : {};
        for (const file of files) {
          const fd = new FormData();
          fd.append("file", file);
          let res;
          try {
            res = await fetch(
              `/api/admin/tenants/${encodeURIComponent(S.draft.tenant.tenant_id)}/catalog/${encodeURIComponent(iid)}/media`,
              { method: "POST", headers, body: fd },
            );
          } catch (e) {
            toast("err", "Falha no upload de mídia", "Servidor inacessível (falha de rede).");
            continue;
          }
          const data = await res.json().catch(() => ({}));
          if (!res.ok) {
            if (res.status === 401 && !S.authPrompted) { S.authPrompted = true; openAuth(); }
            toast("err", "Falha no upload de mídia", data.detail || `HTTP ${res.status}`);
            continue;
          }
          const area = F(f, targetField);
          const cur = area.value.split("\n").map((s) => s.trim()).filter(Boolean);
          cur.push(data.url);
          area.value = cur.join("\n");
          toast("ok", "Mídia enviada", data.filename);
        }
        fileInput.value = "";
        renderItemCardPreview();
      }
      $("#item-img-upload")?.addEventListener("change", (ev) => uploadItemMedia(ev.target, "images"));
      $("#item-vid-upload")?.addEventListener("change", (ev) => uploadItemMedia(ev.target, "videos"));
      $("#form-item").addEventListener("input", renderItemCardPreview);

      function openItem(index) {
        editingIndex = index;
        const it = index === null ? { item_id: "", name: "", category: "", price: { amount: null, max_installments: 1, interest_free: true }, in_stock: true, active: true }
          : clone(S.draft.catalog.items[index]);
        const f = $("#form-item");
        const p = it.price || {};
        $("#dlg-item-title").textContent = index === null ? "Novo produto / serviço" : `Editar ${it.name}`;
        F(f, "item_id").value = it.item_id || "";
        F(f, "name").value = it.name || "";
        F(f, "category").value = it.category || "";
        F(f, "brand").value = it.brand || "";
        F(f, "subtitle").value = it.subtitle || "";
        F(f, "combo_label").value = it.combo_label || "";
        F(f, "specs").value = (it.specs || []).join("\n");
        F(f, "images").value = (it.images || []).join("\n");
        F(f, "videos").value = (it.videos || []).join("\n");
        F(f, "video_wait_seconds").value = it.video_wait_seconds ?? 6;
        F(f, "tags").value = (it.tags || []).join(", ");
        F(f, "description").value = it.description || "";
        F(f, "attributes").value = Object.entries(it.attributes || {}).map(([k, v]) => `${k}: ${v}`).join("\n");
        F(f, "amount").value = p.amount ?? "";
        F(f, "on_request").checked = p.amount == null && index !== null;
        F(f, "max_installments").value = p.max_installments || 1;
        F(f, "interest_free").checked = p.interest_free !== false;
        F(f, "cash_amount").value = p.cash_amount ?? "";
        F(f, "cash_pct").value = p.amount && p.cash_amount ? (Math.round((1 - p.cash_amount / p.amount) * 1000) / 10) : "";
        F(f, "note").value = p.note || "";
        F(f, "in_stock").checked = it.in_stock !== false;
        F(f, "active").checked = it.active !== false;
        F(f, "variants").value = it.variants?.length ? JSON.stringify(it.variants, null, 2) : "";
        f.dataset.original = JSON.stringify(it);
        toggleOnRequest();
        renderItemCardPreview();
        $("#dlg-item").showModal();
      }
      function toggleOnRequest() {
        const f = $("#form-item");
        ["amount", "cash_pct", "cash_amount", "max_installments"].forEach((n) => { f[n].disabled = F(f, "on_request").checked; });
      }
      F($("#form-item"), "on_request").addEventListener("change", toggleOnRequest);
      F($("#form-item"), "cash_pct").addEventListener("input", () => {
        const f = $("#form-item");
        const amount = Number(parseMoney(F(f, "amount").value));
        const pct = Number(String(F(f, "cash_pct").value).replace(",", "."));
        F(f, "cash_amount").value = amount && pct > 0 && pct < 100 ? (Math.round(amount * (1 - pct / 100) * 100) / 100).toFixed(2) : "";
      });
      F($("#form-item"), "cash_amount").addEventListener("input", () => {
        const f = $("#form-item");
        const amount = Number(parseMoney(F(f, "amount").value));
        const cash = Number(parseMoney(F(f, "cash_amount").value));
        F(f, "cash_pct").value = amount && cash ? Math.round((1 - cash / amount) * 1000) / 10 : "";
      });

      $("#form-item").addEventListener("submit", async (ev) => {
        if (ev.submitter?.value !== "save") return;
        ev.preventDefault();
        const f = ev.target;
        const original = JSON.parse(f.dataset.original || "{}");
        let variants = [];
        if (F(f, "variants").value.trim()) {
          try { variants = JSON.parse(F(f, "variants").value); if (!Array.isArray(variants)) throw new Error("use uma lista []"); }
          catch (e) { toast("err", "Variantes inválidas", e.message); return; }
        }
        const attributes = {};
        F(f, "attributes").value.split("\n").forEach((line) => {
          const idx = line.indexOf(":");
          if (idx > 0) attributes[line.slice(0, idx).trim()] = line.slice(idx + 1).trim();
        });
        const onRequest = F(f, "on_request").checked;
        const price = {
          ...(original.price || {}),
          amount: onRequest ? null : parseMoney(F(f, "amount").value),
          cash_amount: onRequest ? null : parseMoney(F(f, "cash_amount").value),
          max_installments: Number(F(f, "max_installments").value) || 1,
          interest_free: F(f, "interest_free").checked,
          note: F(f, "note").value.trim() || null,
        };
        if (!onRequest && price.amount == null) { toast("err", "Informe o preço", "Ou marque “Preço sob consulta”."); return; }
        const op = original.price || {};
        if (price.amount !== op.amount || price.cash_amount !== op.cash_amount || price.max_installments !== op.max_installments || !op.updated_at) {
          price.updated_at = new Date().toISOString();
        }
        Object.keys(price).forEach((k) => { if (price[k] === null) delete price[k]; });
        const splitLines = (s) => String(s || "").split("\n").map((x) => x.trim()).filter(Boolean);
        const item = {
          ...original,
          item_id: F(f, "item_id").value.trim(),
          name: F(f, "name").value.trim(),
          category: F(f, "category").value.trim(),
          brand: F(f, "brand")?.value.trim() || null,
          subtitle: F(f, "subtitle")?.value.trim() || null,
          combo_label: F(f, "combo_label")?.value.trim() || null,
          specs: splitLines(F(f, "specs")?.value),
          images: splitLines(F(f, "images")?.value).slice(0, 5),
          videos: splitLines(F(f, "videos")?.value).slice(0, 2),
          video_wait_seconds: Math.max(0, Math.min(20, Number(F(f, "video_wait_seconds")?.value ?? 6) || 0)),
          description: F(f, "description").value.trim(),
          attributes,
          tags: F(f, "tags").value.split(",").map((x) => x.trim()).filter(Boolean),
          price,
          variants,
          in_stock: F(f, "in_stock").checked,
          active: F(f, "active").checked,
        };
        const items = (S.draft.catalog ||= { items: [] }).items;
        const backup = clone(items);
        if (editingIndex === null) items.push(item); else items[editingIndex] = item;
        setDirty(true);
        const r = await saveTenant($("#btn-item-save"), `Item “${item.name}” salvo e aplicado`);
        if (r.ok) $("#dlg-item").close();
        else { S.draft.catalog.items = backup; }
      });

      // ------------------------------------------------------------------ novo cliente
      $("#btn-tn-new").addEventListener("click", () => { $("#form-new").reset(); $("#dlg-new").showModal(); });
      $("#form-new").addEventListener("submit", async (ev) => {
        if (ev.submitter?.value !== "save") return;
        ev.preventDefault();
        const f = ev.target;
        const crm = {};
        const body = {
          demo_data: false,
          tenant: {
            tenant_id: F(f, "tenant_id").value.trim().toLowerCase(),
            display_name: F(f, "display_name").value.trim(),
            segment: F(f, "segment").value,
            niche_name: F(f, "niche_name")?.value.trim() || null,
            plan_tier: F(f, "plan_tier")?.value || "pro",
            timezone: F(f, "timezone").value.trim() || "America/Belem",
            whatsapp_provider: "waha",
            crm_provider: "none",
          },
          business_info: {},
          catalog: { items: [], synonyms: {} },
          delivery: { zones: [] },
          crm,
        };
        const r = await act(ev.submitter, "Cliente criado", () => api("POST", "/api/admin/tenants", body), { okMsg: body.tenant.display_name });
        if (!r.ok) return;
        $("#dlg-new").close();
        S.tenants.push(r.data.summary);
        S.dirty = false;
        S.routeTenantId = body.tenant.tenant_id;
        S.activeSection = "overview";
        fillTenantSelects();
        $("#tn-select").value = body.tenant.tenant_id;
        await loadTenant(body.tenant.tenant_id, { section: "overview", pushUrl: true });
      });

      // ================================================================== ABA 4 — CONVERSAS
      async function loadConversations(btn) {
        const tenant = $("#cv-tenant").value;
        const r = await api("GET", `/api/admin/conversations${tenant ? `?tenant_id=${encodeURIComponent(tenant)}` : ""}`);
        if (btn) toast(r.ok ? "ok" : "err", r.ok ? "Conversas atualizadas" : "Falha ao listar conversas", r.ok ? `${r.data.length} contato(s)` : r.error, r.ms);
        if (!r.ok) return;
        const list = r.data;
        const paused = list.filter((c) => c.ai_paused).length;
        $("#cv-counter").textContent = `${list.length} contato(s) · ${paused} com IA pausada`;
        $("#cv-list").innerHTML = list.length ? list.map((c, i) => {
          const initial = esc((c.name || "?").trim().charAt(0).toUpperCase() || "?");
          const hiddenAttrKeys = new Set(["ctwa_source", "followup_history", "followup_last_step", "followup_paused_reason", "whatsapp_push_name", "llm_model"]);
          const attrs = Object.entries(c.attributes || {}).filter(([k, v]) => (
            !k.startsWith("_")
            && !hiddenAttrKeys.has(k)
            && !(typeof v === "string" && (v.startsWith("[{") || v.startsWith('{"')))
          ));
          const until = c.pause?.until ? new Date(c.pause.until).toLocaleString("pt-BR", { dateStyle: "short", timeStyle: "short" }) : null;
          return `<article class="card conv ${c.ai_paused ? "paused" : ""}">
        <div class="conv-head">
          <div class="conv-avatar">${initial}</div>
          <div class="grow" style="flex:1;min-width:0"><strong>${esc(c.name || "Sem nome")}</strong><div class="muted small mono">${esc(c.phone)}</div></div>
          ${c.ai_paused ? `<span class="chip chip-warn">IA pausada</span>` : `<span class="chip chip-ok">IA ativa</span>`}
        </div>
        <div class="chips">
          <span class="chip">${esc(tenantSummary(c.tenant_id)?.display_name || c.tenant_id)}</span>
          <span class="chip chip-info">${esc(c.status)}</span>
          ${c.tags.map((t) => `<span class="chip ${t === "atendimento_humano" ? "chip-warn" : ""}">${esc(t)}</span>`).join("")}
          ${c.source ? `<span class="chip">origem: ${esc(c.source)}</span>` : ""}
          ${c.attributes?.llm_model ? `<span class="chip mono">${esc(c.attributes.llm_model)}</span>` : ""}
        </div>
        ${attrs.length ? `<div class="muted small">${attrs.map(([k, v]) => `${esc(k)}: <strong>${esc(typeof v === "object" ? JSON.stringify(v) : v)}</strong>`).join(" · ")}</div>` : ""}
        ${c.last_message ? `<div class="conv-last"><span title="${c.last_role === "ia" ? "Última mensagem: IA" : "Última mensagem: lead"}">${ico(c.last_role === "ia" ? "bot" : "user")}</span><span>${esc(c.last_message)}</span></div>` : ""}
        ${c.ai_paused && c.pause ? `<div class="muted small">Motivo: <strong>${esc(c.pause.reason)}</strong>${until ? ` · até ${esc(until)}` : ""}</div>` : ""}
        <div class="row-between"><span class="muted small"><span class="num">${esc(c.message_count)}</span> msg · ${esc(relTime(c.last_interaction_at))}</span>
          <div class="conv-actions">
            ${c.ai_paused ? `<button class="btn btn-success btn-sm" data-cv="resume" data-i="${i}">${ico("play")}Reativar IA</button>`
              : `<button class="btn btn-sm" data-cv="pause" data-i="${i}">${ico("pause")}Pausar IA</button>`}
            <button class="btn btn-ghost btn-sm" data-cv="reset" data-i="${i}" title="Apagar memória da conversa">${ico("rotate-ccw")}Resetar</button>
          </div></div>
      </article>`;
        }).join("") : `<div class="empty">${ico("users", "ico-lg")}Nenhuma conversa real ainda. Elas aparecem aqui quando contatos liberados pelo Sandbox falam com o agente.</div>`;
        $("#cv-list").dataset.items = JSON.stringify(list.map((c) => [c.tenant_id, c.phone]));
      }
      $("#btn-cv-refresh").addEventListener("click", (ev) => loadConversations(ev.currentTarget));
      $("#cv-tenant").addEventListener("change", () => loadConversations());
      $("#cv-list").addEventListener("click", async (ev) => {
        const btn = ev.target.closest("button[data-cv]");
        if (!btn) return;
        const [tenant, phone] = JSON.parse($("#cv-list").dataset.items || "[]")[Number(btn.dataset.i)] || [];
        if (!tenant) return;
        const base = `/api/admin/conversations/${encodeURIComponent(tenant)}/${encodeURIComponent(phone)}`;
        let r;
        if (btn.dataset.cv === "resume") r = await act(btn, "IA reativada", () => api("POST", `${base}/resume`), { okMsg: (d) => (d.crm_synced ? "Pausa removida e tag removida no CRM." : "Pausa e tag atendimento_humano removidas.") });
        else if (btn.dataset.cv === "pause") r = await act(btn, "IA pausada manualmente", () => api("POST", `${base}/pause`, {}), { okMsg: phone });
        else {
          if (!confirm("Apagar memória/histórico deste contato e reativar a IA?")) return;
          r = await act(btn, "Conversa resetada", () => api("DELETE", base), { okMsg: phone });
        }
        if (r.ok) loadConversations();
      });
      S.cvTimer = setInterval(() => {
        if (currentTab() === "conversations" && $("#cv-auto").checked && !document.hidden) loadConversations();
      }, 10000);

      // ================================================================== ABA 5 — WEBHOOKS
      async function loadWebhooks() {
        const r = await api("GET", "/api/admin/webhooks");
        if (!r.ok) { toast("err", "Falha ao carregar webhooks", r.error, r.ms); return; }
        const origin = window.location.origin;
        $("#wh-base").textContent = `Domínio detectado: ${origin}`;
        const trigger = r.data.trigger_keywords?.[0] || "/lobo-sales-agent";
        $("#wh-trigger-example").textContent = `${trigger} Olá`;
        $("#wh-ttl").textContent = S.sandbox?.config.session_ttl_minutes ?? 30;
        const urlCell = (path) => `<div class="row-between"><span class="url">${esc(origin + path)}</span><button class="btn btn-sm" data-copy="${esc(origin + path)}">${ico("copy")}Copiar</button></div>`;
        $("#wh-table").innerHTML = `<thead><tr><th>Cliente</th><th>Canal &amp; Sessão</th><th>WAHA</th><th>AstraCalls</th><th>HMAC / Secret &amp; Ações</th></tr></thead><tbody>${r.data.tenants.map((t) => `<tr data-wh-tenant="${esc(t.tenant_id)}">
        <td><strong>${esc(t.display_name)}</strong><div class="muted small mono">${esc(t.tenant_id)}</div></td>
        <td style="min-width:190px">
          <select data-wh="provider" class="wh-input" style="margin-bottom:4px" aria-label="Provedor de WhatsApp de ${esc(t.display_name)}">
            <option value="waha" ${t.whatsapp_provider === "waha" ? "selected" : ""}>waha</option>
            <option value="astracalls" ${t.whatsapp_provider === "astracalls" ? "selected" : ""}>astracalls</option>
          </select>
          <input data-wh="session" value="${esc(t.whatsapp_session_id || "")}" placeholder="sessão (ex.: Danyllo)" aria-label="Sessão de WhatsApp de ${esc(t.display_name)}">
        </td>
        <td style="min-width:260px">${urlCell(t.paths.waha)}</td>
        <td style="min-width:260px">${urlCell(t.paths.astracalls)}</td>
        <td style="min-width:230px">
          <div class="row-between" style="gap:6px;flex-wrap:nowrap">
            <input data-wh="secret" type="password" value="${esc(t.webhook_secret_masked || "")}" placeholder="HMAC Secret (opcional)" aria-label="HMAC Secret de ${esc(t.display_name)}">
            <button class="btn btn-primary btn-sm" data-save-wh="${esc(t.tenant_id)}">${ico("save")}Salvar</button>
          </div>
        </td>
      </tr>`).join("")}</tbody>`;
      }
      $("#wh-table").addEventListener("click", async (ev) => {
        const saveBtn = ev.target.closest("button[data-save-wh]");
        if (saveBtn) {
          const tenantId = saveBtn.dataset.saveWh;
          const row = saveBtn.closest("tr[data-wh-tenant]");
          if (!row) return;
          const body = {
            whatsapp_provider: row.querySelector('[data-wh="provider"]').value,
            whatsapp_session_id: row.querySelector('[data-wh="session"]').value.trim() || null,
            webhook_secret: row.querySelector('[data-wh="secret"]').value.trim() || null,
          };
          const r = await act(saveBtn, "Webhook do cliente salvo", () => api("PUT", `/api/admin/webhooks/${encodeURIComponent(tenantId)}`, body), { okMsg: tenantId });
          if (r.ok) {
            const idx = S.tenants.findIndex((t) => t.tenant_id === tenantId);
            if (idx >= 0) S.tenants[idx] = { ...S.tenants[idx], ...r.data };
          }
          return;
        }
        const btn = ev.target.closest("button[data-copy]");
        if (!btn) return;
        const text = btn.dataset.copy;
        try {
          await navigator.clipboard.writeText(text);
        } catch (e) {
          const ta = document.createElement("textarea");
          ta.value = text; document.body.appendChild(ta); ta.select();
          const ok = document.execCommand("copy"); ta.remove();
          if (!ok) { toast("err", "Não foi possível copiar", text); return; }
        }
        toast("ok", "URL copiada", text);
      });

      function syncSendTenant() {
        const t = tenantSummary($("#ts-tenant").value);
        if (!t) return;
        $("#ts-provider").value = t.whatsapp_provider;
        $("#ts-session").placeholder = t.whatsapp_session_id ? `padrão: ${t.whatsapp_session_id}` : "padrão do .env";
      }
      $("#ts-tenant").addEventListener("change", syncSendTenant);
      $("#form-send").addEventListener("submit", async (ev) => {
        ev.preventDefault();
        const phone = $("#ts-phone").value.replace(/\D/g, "");
        const body = {
          tenant_id: $("#ts-tenant").value,
          provider: $("#ts-provider").value,
          phone,
          text: $("#ts-text").value.trim(),
          session_id: $("#ts-session").value.trim() || null,
        };
        if (!confirm(`Enviar uma mensagem REAL pelo ${body.provider.toUpperCase()} para ${phone}?`)) return;
        const r = await act(ev.submitter, "Mensagem enviada pelo gateway", () => api("POST", "/api/admin/gateway/test-send", body),
          { okMsg: (d) => `${d.provider.toUpperCase()} · sessão ${d.session_id} · id ${d.message_id || "—"}`, errTitle: "Gateway recusou o envio" });
        $("#ts-result").innerHTML = r.ok
          ? `<span class="text-ok">${ico("check-circle")}</span> <strong>Sucesso</strong> — ${esc(r.data.provider)} / ${esc(r.data.session_id)} · id <span class="mono">${esc(r.data.message_id || "—")}</span> · <span class="num">${esc(r.ms)} ms</span>`
          : `<span class="text-err">${ico("x-circle")}</span> <strong>Erro</strong> — ${esc(r.error)} · <span class="num">${esc(r.ms)} ms</span>`;
      });

      // ------------------------------------------------------------------ navegação por sub-seções e URL permanente
      document.addEventListener("click", (ev) => {
        const link = ev.target.closest("[data-scroll-to]");
        if (!link) return;
        if (link.tagName === "A") ev.preventDefault();
        const secSlug = link.dataset.sectionSlug || SECTION_CANONICAL[link.dataset.scrollTo];
        if (secSlug) {
          S.activeSection = secSlug;
          $$("#tn-editor .section-link").forEach((b) => b.classList.toggle("active", b.dataset.sectionSlug === secSlug));
          syncBrowserUrl({ push: true });
        }
        const target = document.getElementById(link.dataset.scrollTo);
        if (!target) return;
        const reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
        target.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" });
      });
      // Mantém aria-current na navegação principal espelhando a classe .active (definida por activateTab).

      const syncNavAria = () => $$(".tab").forEach((t) => {
        if (t.classList.contains("active")) t.setAttribute("aria-current", "page"); else t.removeAttribute("aria-current");
      });
      if (window.MutationObserver) {
        const navObserver = new MutationObserver(syncNavAria);
        $$(".tab").forEach((t) => navObserver.observe(t, { attributes: true, attributeFilter: ["class"] }));
      }
      syncNavAria();

      // ------------------------------------------------------------------ boot & roteamento permanente (History API + Hash)
      window.addEventListener("beforeunload", (ev) => { if (S.dirty) { ev.preventDefault(); ev.returnValue = ""; } });

      window.addEventListener("popstate", () => {
        const route = parseRouteFromLocation();
        activateTab(route.tab, { tenantId: route.tenantId, section: route.section, fromPopState: true });
      });

      async function boot() {
        const initialRoute = parseRouteFromLocation();
        if (initialRoute.tenantId) {
          S.routeTenantId = initialRoute.tenantId;
        }
        if (initialRoute.section) {
          S.activeSection = initialRoute.section;
        }
        const ok = await loadOverview();
        if (!ok) return;
        await loadSandbox();
        activateTab(initialRoute.tab, {
          tenantId: S.routeTenantId,
          section: S.activeSection,
          fromPopState: true,
        });
      }
      boot();
    })();
