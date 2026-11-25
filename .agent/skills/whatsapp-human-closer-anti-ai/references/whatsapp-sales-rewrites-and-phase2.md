# Auditoria Real (Conversa #103), Reescritas e Especificação da Fase 2

## 1. Post-Mortem Real — Conversa #103 (Companhia dos Sonhos, 25/11/2026)

### O que aconteceu de verdade vs. como um Vendedor Humano de Belém conduziria

| Turno | Mensagem da Lead | O que o Agente fez (ERRADO) | Falhas identificadas | Como um Vendedor Humano Closer faz |
|---|---|---|---|---|
| **T1** | `olá` | *"Opa, Joyce! Tudo bom? Seja muito bem-vinda à Companhia dos Sonhos! 😊"* / *"Sou o consultor aqui da loja. Você está procurando colchão para qual medida hoje (solteiro, casal, queen ou king)?"* | Tom artificial de telemarketing (*"Sou o consultor aqui da loja"*), lista entre parênteses mecânica, 26s de demora por debounce de 15s. | *"Oi, Joyce! Tudo bem? 😊"* / *"Me conta, você tá procurando colchão pra qual medida ou já tem algum modelo em mente?"* |
| **T2** | `Quero um colchão solteirao` | *"Joyce, no momento estamos temporariamente sem unidades a pronta-entrega na linha de solteiro. Nosso modelo de solteiro cadastrado é o:"* + Card com preço de Solteiro 88x188 esgotado + pergunta 0,96x2,03 | 1) Vazou jargão de BD (**"cadastrado"**). 2) Corporativês (*"no momento estamos temporariamente sem unidades..."*). 3) Repetiu *"Joyce"*. 4) **Cuspiu ficha técnica + preço de um modelo ESGOTADO e que NEM É solteirão!** | *"Solteirão mesmo (aquele maiorzinho de 0,96) eu tô sem pronta-entrega hoje aqui na loja, e o solteiro padrão também acabou de sair."* / *"Você precisa necessariamente do solteirão ou um casal já caberia no espaço? Se fizer questão do solteirão, posso ver prazo de fábrica pra ti."* |
| **T3 (Race)** | `Pode ser o king` *(10:47:29)* | Às **10:47:54**, disparou follow-up: *"Oi, Joyce! Tudo bem? 😊 Passando para saber se conseguiu ver as opções... Qual medida fica melhor..."* | **BUG DE CONCORRÊNCIA:** O `FollowUpScheduler` rodou enquanto a mensagem da Joyce estava no buffer de debounce (15s) + LLM pensando! Ainda perguntou a medida depois que ela já tinha falado *"king"*. | Follow-up **jamais** dispara se houver mensagem pendente no Redis buffer ou turno em processamento. |
| **T3 (Resp)** | `Pode ser o king` *(10:47:59)* | *"Show de bola, Joyce! No tamanho King (193x203 cm), temos duas opções a pronta-entrega:"* + **Vomitou 2 cards completos com preços, parcelas e à vista** + *"Você prefere um modelo mais firme ou aquele com o aconchego das molas ensacadas?"* | 1) **Cuspiu catálogo e preço rápido demais** — ela só falou a medida, não perguntou preço nem preferência! 2) Repetiu *"Joyce"* pela 4ª vez. 3) Poesia de IA (*"o aconchego das molas ensacadas"*). | *"No King a gente tem opção a pronta-entrega sim!"* / *"Pra eu te indicar o certo sem erro: vocês preferem um colchão mais firme pra coluna ou mais macio de molas ensacadas? E precisa só do colchão ou conjunto com a base box?"* |
| **T4** | `Quero um modelo mais firme` | *"Para te passar o orçamento personalizado certinho, vou validar agora mesmo com o meu gerente comercial e já te retorno por aqui com os detalhes, combinado?"* | **BUG CRÍTICO DE GUARDRAIL (`PRICE_UNAVAILABLE`):** O produto `Colchão Ortopédico D45 Premium King` (`R$ 3.699,00`, em estoque) **EXISTIA** e tinha acabado de ser mostrado! O agente citou o valor do histórico sem chamar tool no turno atual (ou errou item_id/variante) → `verify_no_unbacked_prices` / `get_realtime_price` falhou e **matou uma venda quente mandando pro gerente**! | *"Então o que mais combina contigo é o Ortopédico D45 Premium King (193x203), de espuma D45 bem firme pra coluna e 3 anos de garantia."* / *"Ele sai por R$ 3.699,00 em até 10x de R$ 369,90 sem juros (ou R$ 3.514,05 no Pix à vista)."* / *"Você mora em qual bairro? Que aqui pra Belém e Região Metropolitana a entrega é grátis, ou se preferir pode dar um pulo na loja da Tavares Bastos pra deitar nele hoje."* |

---

## 2. Exemplos de Reescrita Rápida (IA vs. Vendedor Humano)

- **IA:** *"No momento estamos temporariamente sem unidades a pronta-entrega na linha de solteiro. Nosso modelo cadastrado é o:"*  
  **Humano:** *"No solteiro acabou de sair o último aqui da loja. Quer que eu veja prazo de chegada ou prefere ver no tamanho casal?"*
- **IA:** *"Você prefere um modelo mais firme ou aquele com o aconchego das molas ensacadas?"*  
  **Humano:** *"Você prefere mais firme pra coluna ou mais macio, de molas ensacadas?"*
- **IA:** *"Molas ensacadas individualmente com pillow top, proporcionando conforto ergonômico superior e noites de descanso incomparáveis."*  
  **Humano:** *"Molas ensacadas que não balançam quando a outra pessoa se mexe, com pillow top bem confortável."*
- **IA:** *"Sou o consultor aqui da loja. Como posso te ajudar hoje?"*  
  **Humano:** *"Me conta, qual medida de colchão você tá procurando?"*
- **IA:** *"Não é apenas um colchão, é um investimento duradouro na sua saúde e bem-estar."*  
  **Humano:** *"É um colchão que dura anos sem afundar e tem 3 anos de garantia de fábrica."*

---

## 3. Referência Preservada para a FASE 2 (Após Linguagem & Venda Estarem 100%)

> **NÃO implementar durante a Fase 1 de Linguagem e Competência Comercial** — manter registrado como especificação-alvo da Fase 2:

### 3.1 Formatação Visual de Card de Produto (Padrão Real de Loja no WhatsApp)
Referência enviada pelo Danyllo (envio real da equipe humana no WhatsApp):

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

💵 *À vista:* R$ 1.200
💳 *No cartão:* R$ 1.300

👉 *Até 10x de R$ 130,00 no cartão de crédito sem juros*
```

### 3.2 Sequência de Envio com Imagens e Vídeos (Ordem de Entrega na API)
Quando o catálogo passar a suportar mídias (fotos e vídeos por produto/variante):
1. Enviar primeiro as **imagens** do produto.
2. Enviar em seguida o **vídeo** do produto.
3. **Aguardar um tempo de processamento/upload** (delay configurável, ex.: 4s–8s após o vídeo) para garantir que a API (WAHA/AstraCalls) conclua a entrega do vídeo no celular do lead.
4. Só então enviar o **texto formatado do card + pergunta de fechamento**, impedindo que o texto chegue antes do vídeo e quebre a experiência visual no WhatsApp.
