# Doutrina SDR Master, JEV Real (System One), Ciclo Nutrição vs. Perdido, Fase 2 & AstraChat Kanban

## 1. Post-Mortem Real — Conversa #7 (Companhia dos Sonhos, 25/11/2026)

### O que melhorou após o deploy `83d3e02`
- Linguagem muito mais curta, leve e natural (*"De solteiro acabou de sair o último aqui da loja, hoje tô sem pronta-entrega nessa medida."*).
- Zero jargão de banco de dados (*"cadastrado"*, *"no sistema"*) e zero despejo prematuro de ficha de item esgotado.

### As 4 falhas remanescentes mapeadas na Conversa #7
1. **Pergunta dupla no Turno 1 (`16:51:53`):**
   - Agente disse: *"Qual medida ou modelo de colchão você tá procurando e como posso te chamar?"*
   - Causa-raiz no código: `src/agent/prompts.py` (linhas 548–553) injetava *"Responda PRIMEIRO à dúvida comercial e pergunte 'Como posso te chamar?' no fechamento"*, colidindo com a pergunta de medida do playbook → o LLM fundiu duas perguntas na mesma frase.
   - Efeito: o lead respondeu apenas *"Solteiro"* e ignorou o nome.
2. **Cobrança repetitiva de nome em 3 turnos seguidos (`16:51:53`, `16:55:31`, `16:57:03`):**
   - Como `lead.name` continuava `None`, a mesma diretriz disparou em todos os turnos até o cliente digitar `"Danyllo"`.
3. **Pergunta binária ambígua no Turno 2 (`16:53:52`) + passividade comercial:**
   - *"Quer que eu veja o prazo de encomenda na fábrica ou prefere conhecer outro tamanho que eu tenho disponível aqui?"* → lead respondeu `"Pode ser"`, deixando ambíguo qual das duas opções ele quis.
   - Mesmo depois de receber o nome (`16:57:38`), o agente ficou passivo (*"Você tá pensando em dar uma passada aqui na loja ou prefere que eu te avise..."*) em vez de conduzir ativamente (entender pra quem é o colchão, urgência, se cabe casal, aproveitar pronta-entrega e entrega grátis).
4. **Alucinação de ponto de referência não cadastrado (`16:57:01`):**
   - O agente inventou *"bem próximo ao Supermercado Líder da Tavares Bastos"* — dado que **NÃO existe** em `business_info.location` (`"Av. Tavares Bastos, 1246F - Marambaia, Belém/PA (loja com showroom e estacionamento)."`).
   - Regra anti-alucinação geográfica: **NUNCA inventar pontos de referência, esquinas, mercados ou vizinhos que não estejam cadastrados em `business_info.location`!**

---

## 2. Novo Fluxo de Abertura: "Nome Primeiro" (Sem Pergunta Dupla & Sem Perseguição)

### Regra Canônica de Turno 1 quando `lead.name` ainda é desconhecido (COM APRESENTAÇÃO EM 2 BALÕES)
- **Obrigatório no 1º turno (`total_turnos_anteriores_ia == 0`):** NUNCA pular a apresentação da empresa! O cliente precisa saber imediatamente com quem está falando.
- **Caso A — Abertura neutra/ampla ou saudação** (*"olá"*, *"oi"*, *"boa tarde"*, *"gostaria de saber mais..."*):
  - **Balão 1 (Apresentação cordial com nome da empresa + papel do segmento):**
    - Ex. Varejo/Loja: *"Olá! Tudo bem? Seja muito bem-vindo à {display_name}! 😊\nSou da equipe de atendimento aqui da loja."* (ou papel/nome configurado no tenant, ex.: *"Sou o consultor de atendimento aqui da loja."*).
    - Ex. Clínica/Psicologia: *"Olá! Tudo bem? Seja muito bem-vindo à {display_name}! 😊\nFaço parte da equipe de acolhimento da clínica."*
  - **Balão 2 (separado por linha em branco `\n\n` — EXCLUSIVAMENTE 1 pergunta: o nome):**
    - *"Como você se chama?"* ou *"Como posso te chamar?"*
- **Caso B — Lead apressado que já abriu com pergunta direta objetiva** (*"Quanto tá o colchão casal?"*, *"Onde fica a loja?"*, *"Vocês aceitam Unimed?"*):
  - **Balão 1:** Apresentação breve com o nome da empresa + resposta/reconhecimento objetivo em 1 linha.
  - **Balão 2:** Apenas 1 pergunta pedindo o nome (*"Antes de seguirmos, como você se chama?"* — **nunca** duas perguntas).
- **Regra Anti-Perseguição (`name_ask_count`):**
  - Guarde `name_ask_count` em `lead.attributes`.
  - Pergunte o nome no Turno 1 (`name_ask_count == 0`).
  - Se o cliente ignorar e já responder com a necessidade comercial (ex.: *"Solteiro"*), **NÃO insista no Turno 2 nem no Turno 3!** Atenda a demanda normalmente e só tente retomar o nome naturalmente 1 única vez perto do agendamento/handoff (`name_ask_count < 2`).

---

## 2.1 Follow-up Cirúrgico Contextual por IA (Zero Template Solto!)
- **PROIBIDO** enviar follow-ups engessados que ignoram o histórico real da conversa (ex.: perguntar *"Qual medida você tá procurando?"* quando o lead já falou *"Quen"* e já recebeu uma opção King/Queen!).
- **Regra de ouro:** Sempre que não houver `custom_message` manual na etapa e o LLM estiver disponível, o `FollowUpService` deve **ler o histórico recente real da conversa** (últimas 10–14 mensagens), os atributos do lead, a `strategy` da etapa (`warm_check`, `value_reinforce`, `objection_break`, `breakup`) e a `sales_intensity` do segmento para redigir **1 mensagem curta (1 a 3 linhas), humana e cirúrgica**, retomando EXATAMENTE o gancho que ficou aberto na última mensagem!
- **Guardrails obrigatórios no Follow-up Inteligente:**
  1. **Zero alucinação de preço:** rodar `verify_no_unbacked_prices` usando `load_session_authorized_prices(lead)` (se o rascunho inventar qualquer `R$` não validado na sessão, regenerar sem citar preço ou cair no fallback seguro).
  2. **Zero pergunta repetida:** jamais perguntar de novo algo que já apareceu no histórico (medida, idade, bairro, serviço).
  3. **Zero abertura carimbada repetida:** variar a abordagem entre os toques (não abrir todo follow-up com *"Oi, [Nome]! Tudo bem? 😊"*).
  4. **Fallback determinístico:** se `ENVIRONMENT=test`, modelo determinístico ou erro de rede, usar fallback seguro enriquecido.

### Quando Perguntas com 2 Alternativas são Permitidas
- **PROIBIDO** no Turno 1 / abertura.
- **PERMITIDO estrategicamente** (controlado pela conduta do JEV) apenas em:
  1. **Qualificação direta de perfil** após já saber nome + categoria (*"Você prefere mais firme pra coluna ou mais macio de molas ensacadas?"*).
  2. **Reativação / Follow-up / Lead esfriando** (*`disengaging_cooling`*) para facilitar resposta curta de baixa fricção (*"Prefere que eu te mande uma opção em pronta-entrega hoje ou tá só pesquisando pra mais pra frente?"*).
  3. **Fechamento quente** (*"Prefere passar na loja pra testar ou já quer ver a entrega pro seu bairro?"*).

---

## 3. Pivô Estratégico: "SDR Master de Pré-Qualificação" + Intensidade por Nicho

### Missão do Agente
O Lobo AI Sales Agent atua como um **SDR Consultivo Master** (e não um checkout rígido forçado):
1. Atende leads em **qualquer nível de consciência e urgência** sem roteiro robótico engessado.
2. Gera rapport real (nome primeiro), descobre dor/urgência/perfil, gera valor concreto, ancora preço/benefício e quebra objeções reais.
3. **Passa o bastão (Handoff Quente — `HOT_FOR_CLOSER` / `HUMAN_HANDOFF`)** exclusivamente quando o lead está **quente e pronto para fechar/comprar/agendar com o vendedor/closer/dono** (ou em exceção legítima: desconto fora da tabela, preço sob consulta, crise clínica ou pedido explícito de humano), enviando um **dossiê executivo estruturado** no CRM.
4. **Descarta com elegância (`CLOSED_LOST` / `CLOSED_NOT_FIT` → `Perdido`)** APENAS quando o lead declara explicitamente que não quer, já comprou ou é incompatível (ex.: só convênio).

### Calibração de Intensidade Comercial por Nicho (`sales_intensity`)
Campo configurável em `TenantConfig` (`sales_intensity: Literal["consultative_assertive", "balanced", "empathetic_careful"]`):
- **`consultative_assertive`** *(padrão para `mattress`, `retail`, `automotive`, `pools`, `real_estate`)*:
  - Postura de vendedor persuasivo "agressivo do bem": nunca deixa a conversa morrer solta, conduz sempre para o próximo passo concreto, valoriza pronta-entrega/frete grátis/parcelamento, faz pivô inteligente quando um item está em falta (ex.: checa se cabe casal ou qual urgência em vez de ficar esperando passivamente), quebra objeções com firmeza simpática e puxa o fechamento/visita/closer.
- **`balanced`** *(padrão para `education`, `generic`, `aesthetics`, `dental`)*:
  - Consultivo seguro, claro e orientado a próximo passo sem parecer vendedor de balcão apressado.
- **`empathetic_careful`** *(padrão para `psychology`, `clinic`, `law`)*:
  - Acolhedor, ético, respeitoso, sem pressão comercial, sem diagnóstico, ritmo mais calmo e seguro.

---

## 4. Ciclo de Vida Oficial do Lead: Follow-up → Nutrição (NUNCA Perdido por Inatividade!)

- **`NEW`** → Primeiro contato recebido.
- **`IN_PROGRESS`** → Em acolhimento / descoberta ativa (nome + necessidade).
- **`QUALIFIED`** → Necessidade mapeada, produto/serviço apresentado, quebrando objeções / avaliando.
- **`HOT_FOR_CLOSER` / `HUMAN_HANDOFF`** → Lead quente pronto para fechamento humano (ou escalação legítima) + nota privada executiva + card movido para etapa de Closer.
- **`VISIT_SCHEDULED`** → Visita ou consulta confirmada.
- **`FOLLOWUP`** *(em andamento)* → Lead silenciou após resposta da IA; executa todas as etapas da régua progressiva configurada no tenant.
- **`NURTURING` (`Nutrição`)** → **DESTINO OBRIGATÓRIO ao esgotar todas as etapas da régua de Follow-up sem resposta!**
  - **REGRA DE OURO:** Lead inativo que não respondeu aos follow-ups vai para **`Nutrição`** (etiqueta `nutricao` + estágio `Nutrição` no Kanban + opcionalmente inscrito em sequência/campanha de nutrição), **JAMAIS** para `Perdido`!
  - Se o lead voltar a mandar mensagem no futuro enquanto estiver em `NURTURING`, ele reativa automaticamente para `IN_PROGRESS` (retomando o atendimento sem fricção).
- **`CLOSED_LOST` / `CLOSED_NOT_FIT` (`Perdido`)** → Reservado **EXCLUSIVAMENTE** para desqualificação/rejeição explícita (lead disse que não quer, já comprou com concorrente, só aceita convênio não atendido, ou busca serviço que a empresa não faz). Cancela follow-up e marca `lead_status="lost"` no Kanban com `close_reason`.

---

## 5. Arquitetura JEV Real (TypeSafe System One — `POST https://api.typesafe.ai/v1/systemone`)

Regra: **Julgamentos no Jev, Decisões em Código Python** (ver skill `typesafe-ai`).
1. **Camada 0ms Determinística (Safety Floor):** Emergência clínica (CVV/SAMU) continua detectada em 0ms antes de qualquer chamada de rede.
2. **Chamada Única Bundled ao TypeSafe Jev (`jev-latest`)** usando `TYPESAFE_API_KEY` do `.env` (quando `jev_enabled=True` e fora de testes sem rede, com timeout curto ex. 3.5s e fallback determinístico automático):
   - **State enviado:** `segment`, `sales_intensity`, `lead_name_known`, `name_ask_count`, `recent_conversation` (últimas 6–8 mensagens com `from: lead|agent`), `latest_lead_message`, `known_attributes`.
   - **Perguntas em paralelo no MESMO request:**
     - `awareness_stage` (`choice`: `greeting_only`, `problem_need_aware`, `comparing_evaluating`, `objection_or_doubt`, `ready_to_close`)
     - `lead_sentiment` (`choice`: `enthusiastic_engaged`, `neutral_pragmatic`, `hesitant_skeptical`, `rushed_direct`, `frustrated_annoyed`, `disengaging_cooling`)
     - `buying_temperature` (`score` 0..3: frio/só oi → morno/descobrindo → quente/avaliando oferta → fervendo/pronto pro closer)
     - `is_explicit_rejection` (`noul`)
     - `is_price_objection` (`noul`)
     - `is_discount_above_table` (`noul`)
     - `is_human_request` (`noul`)
     - `is_ready_for_closer` (`noul`: escolheu produto/serviço, aceitou condições e quer fechar/comprar/pagar/agendar com atendente)
     - `has_direct_urgent_question` (`noul`: perguntou preço/endereço/horário/disponibilidade objetivamente)
3. **Tabela-Verdade em Python (`resolve_tactical_conduct`):**
   Combina os julgamentos do Jev + `lead.name` + `name_ask_count` + `sales_intensity` → devolve:
   - `conduct_mode`: `ask_name_only` | `ack_and_ask_name` | `discover_consultative` | `present_and_anchor_value` | `break_objection` | `push_to_closer_handoff` | `reengage_two_options` | `graceful_discard_lost`
   - `allow_two_option_question`: `bool` (`False` em `ask_name_only` / `ack_and_ask_name` / `discover_consultative`; `True` apenas em `reengage_two_options`, qualificação pós-nome ou fechamento quente)
   - Injeta o bloco `<jev_tactical_brief>` no System Prompt e expõe no **Raio-X do Painel Admin** (`jev_decision`: consciência, sentimento, temperatura, conduta, fonte `typesafe_jev` vs `deterministic_fallback`).

---

## 6. Fase 2 — Cards Visuais Multi-Nicho & Envio Ordenado de Mídias

### Estilo de Card por Nicho (`CatalogConfig.card_style`, 100% agnóstico!)
- `card_style: Literal["auto", "retail_showcase", "service_clean", "conversational"] = "auto"`:
  - **`auto`**: resolve automaticamente pelo segmento do tenant:
    - `mattress`, `retail`, `pools`, `automotive`, `real_estate` → `retail_showcase`
    - `psychology`, `clinic`, `dental`, `aesthetics`, `education`, `law`, `generic` → `service_clean`
  - **`retail_showcase`** *(padrão loja física/produtos)*: Nome em negrito, subtítulo opcional (`SUBTÍTULO | MARCA`), specs limpas com ✅/☑️/❄️, rótulo opcional (`👉 *...*`), `💵 *À vista:*`, `💳 *No cartão:*`, `👉 *Parcelas*`.
  - **`service_clean`** *(padrão clínicas/Vizzu/serviços/B2B)*: apresentação acolhedora e minimalista — Nome em negrito, subtítulo opcional (ex.: `INFANTIL (6 A 12 ANOS) | PRESENCIAL`), 2–3 detalhes objetivos (sessões, modalidade, duração), investimento e condições oficiais (sem excesso de emojis de varejo!).
  - **`conversational`**: sem card rígido — texto corrido humano natural.
- Todos os campos novos (`brand`, `subtitle`, `specs`, `combo_label`/`highlight_label`, `images`, `videos`, `video_wait_seconds`) são **opcionais e genéricos** — só renderizam no card se preenchidos, nunca prendendo o core a colchões!

### Schema de Mídia e Card em `CatalogItem` (`src/tools/tenant_data.py`)
Campos opcionais retrocompatíveis:
- `brand: str | None = None` (ex.: `"ORTOBOM"` ou profissional/linha)
- `subtitle: str | None = None` (ex.: `"CASAL"` ou `"INFANTIL (6 A 12 ANOS)"`)
- `specs: list[str] = Field(default_factory=list)` (ex.: `["✅ Molas ensacadas", "✅ Suporte 130Kg", "❄️ Tecido Malha fria"]` ou `["6 sessões presenciais", "Inclui devolutiva e laudo completo"]`)
- `combo_label: str | None = None` (rótulo de destaque opcional, ex.: `"BASE + COLCHÃO"` ou `"PROTOCOLO COMPLETO"`)
- `images: list[str] = Field(default_factory=list)` (URLs ou caminhos locais servidos)
- `videos: list[str] = Field(default_factory=list)`
- `video_wait_seconds: float = Field(default=6.0, ge=0.0, le=20.0)`

### Template Visual Oficial do Card (`format_product_card`)
```text
*Airtech Springpocket*

CASAL | ORTOBOM

✅ Molas ensacadas
✅ Suporte 130Kg
☑️ Conforto Intermediário
✅ Colchão 25cm
☑️ Antialérgico e antifungos
❄️ Tecido Malha fria

👉 *BASE + COLCHÃO*

💵 *À vista:* R$ 1.200,00
💳 *No cartão:* R$ 1.300,00

👉 *Até 10x de R$ 130,00 no cartão de crédito sem juros*
```
*(Se `interest_free=False`, NUNCA escrever "sem juros" — exibir exatamente `installments_formatted` do catálogo!)*

### Ordem Estrita de Despacho (`SalesAgentRunner._dispatch_outgoing`)
Quando o turno apresentar um produto específico que possui `images` e/ou `videos` (e o produto ainda não teve mídias enviadas nesta sessão — evitar spam repetido!):
1. Enviar **todas as imagens** (`MessageType.IMAGE`, sem caption longa) — registrando cada `message_id` em `AIPauseRegistry`.
2. Enviar **cada vídeo** (`MessageType.VIDEO`) — registrando cada `message_id` em `AIPauseRegistry`.
3. Se ao menos 1 vídeo foi enviado, **aguardar `video_wait_seconds`** (`await asyncio.sleep(...)`, padrão 6s configurável por produto/tenant) para a API (WAHA/AstraCalls) concluir upload/entrega no WhatsApp do lead.
4. Só então enviar o **texto formatado do card + pergunta única de condução**, garantindo ordem visual impecável (mídias em cima → texto do card embaixo).

---

## 7. Integração Nativa AstraChat Kanban REST API (`src/crm/chatwoot.py`)

- **Opt-in rigoroso por tenant:** `ChatwootConfig.kanban_enabled: bool = False`, `kanban_funnel_id: int | None = None`, `kanban_stage_map: dict[str, int]` (chaves: `new_lead`, `qualifying`, `hot_closer`, `followup`, `nurturing`, `lost`, `won`), `nurturing_sequence_id: int | None = None`.
  - Clientes em modo espelhamento (ex.: Companhia dos Sonhos Acc 8, Splash Acc 6 enquanto não ativam Kanban) ficam com `kanban_enabled=False` para nunca poluir o painel sem autorização.
- **Endpoints REST validados em produção (`https://chatcrm.loboads.top`):**
  - `GET /api/v1/accounts/{account_id}/kanban/funnels` — listar funis e etapas (para dropdown no Painel Admin!).
  - `GET /api/v1/accounts/{account_id}/kanban/cards/for_conversation?conversation_id={conv_id}` — localiza o card da conversa (aceita `display_id`, retorna `data.id`, `data.stage_id`, `data.conversation_id`).
  - `POST /api/v1/accounts/{account_id}/kanban/cards` — cria card quando ainda não existe (`stage_id`, `conversation_id`, `contact_id`, `custom_name`).
  - `PATCH /api/v1/accounts/{account_id}/kanban/cards/{card_id}/move` — move o card entre etapas (`stage_id`, `position`).
  - `PATCH /api/v1/accounts/{account_id}/kanban/cards/{card_id}` — atualiza `custom_name`, `lead_status` (`open` | `won` | `lost`) e `close_reason`.
  - `POST /api/v1/accounts/{account_id}/kanban/cards/{card_id}/items` — anexa produto/serviço de interesse com `title`, `value` (em centavos!) e `quantity`.
  - `POST /api/v1/accounts/{account_id}/kanban/cards/{card_id}/tasks` — cria tarefa para o closer humano no handoff quente.
  - `POST /api/v1/accounts/{account_id}/kanban/sequences/{sequence_id}/enroll` — inscreve o lead na sequência de **Nutrição** após esgotar follow-up!
- **Segurança:** Token de usuário por tenant via `CHATWOOT_API_TOKEN` / config do tenant; futuro token de Platform App (`ASTRACHAT_PLATFORM_TOKEN`) exclusivamente via `.env` / Settings, NUNCA em JSON versionado nem no frontend.
