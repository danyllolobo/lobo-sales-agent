---
name: typesafe-ai
license: MIT
description: >
  TypeSafe integration craft for System One models (sometimes called Decision Models) such as Jev,
  which answer typed questions about text, images, and application state with calibrated
  probabilities. Use when building, reviewing, or debugging code that calls TypeSafe; when writing
  its questions or state; when replacing an LLM prompt-and-parse step, keyword matching, or a
  brittle heuristic with a typed question; or when brainstorming where programmable common sense
  fits in an app.
---

# Build with TypeSafe

TypeSafe's **Jev**, the first public **System One model**, answers typed questions about state your
application supplies. State is the text, images, and application data your code sends with a
request. Jev can answer a Choice among options, a Noul (the probability that a statement is true), a
Score on levels you describe, or a Box that locates something in an image. Each answer comes back as
typed data with calibrated probabilities, for your code to use.

## Judgments from Jev, decisions in code

Integrations tend to work best when Jev makes the judgments and code decides what to do with
them. Think of each decision as a **truth table**. Jev supplies the inputs, such as "Does the
customer sound frustrated?" or "Which product is the message about?". Code holds the logic that
maps those inputs to an action.

A question that asks Jev to make the decision, such as "Should this ticket be escalated?" or "What
should the agent do next?", usually means the question is at the wrong layer. Instead, break the
decision into the judgments it depends on, and write the decision itself in code, where it's
visible and testable.

## HTTP API Reference (`POST https://api.typesafe.ai/v1/systemone`)

- Auth header: `Authorization: Bearer <TYPESAFE_API_KEY>` (read exclusively from `.env` / Settings, never hardcoded).
- Model discovery: `GET https://api.typesafe.ai/v1/models` (active alias: `jev-latest`).
- Request JSON:
```json
{
  "model": "jev-latest",
  "state": {
    "segment": "mattress",
    "lead_name_known": false,
    "conversation": [
      {"from": "lead", "text": "..."},
      {"from": "agent", "text": "..."}
    ],
    "latest_lead_message": "..."
  },
  "questions": {
    "awareness_stage": {
      "type": "choice",
      "instructions": "Which buying-awareness stage best describes the lead in `conversation` and `latest_lead_message`?",
      "criteria": {
        "greeting_or_curious": "Only said hello or asked something very broad without naming a product or pain.",
        "problem_or_need_aware": "Expressed a need, size, symptom, or general interest, still exploring options.",
        "comparing_options": "Asking about models, specs, payment terms, delivery, or comparing alternatives.",
        "ready_to_decide": "Chose an option or clearly signaled intent to buy, visit, book, or close now."
      }
    },
    "is_explicit_rejection": {
      "type": "noul",
      "instructions": "In `latest_lead_message`, does the lead explicitly say they do not want to buy, already bought elsewhere, or cannot use this service (for example, requires health insurance only)?",
      "criteria": {
        "true": "The lead clearly declines, says they bought elsewhere, or states a hard incompatibility.",
        "false": "The lead is still talking, asking questions, hesitating, or raising a solvable objection."
      }
    },
    "buying_temperature": {
      "type": "score",
      "instructions": "How ready to advance toward closing is the lead based on `conversation` and `latest_lead_message`?",
      "criteria": [
        "Cold or only greeting with no commercial context yet.",
        "Warm: exploring options or answering discovery questions.",
        "Hot: actively evaluating a concrete product/service, price, delivery, or conditions.",
        "Ready to close: selected an option and wants to buy, pay, visit, or schedule now."
      ]
    }
  }
}
```
- Response JSON:
  - `Choice`: `answers[id].choice`, `answers[id].probabilities`, `answers[id].confidence`
  - `Score`: `answers[id].score`, `answers[id].legend`, `answers[id].probabilities`, `answers[id].confidence`
  - `Noul`: `answers[id].noul` (float 0.0–1.0; recommended thresholds: `> 0.7` = yes, `< 0.3` = no, `0.3..0.7` = uncertain)

## Design Rules for Reliable Integrations

1. **Bundle all questions for the same state into ONE single HTTP request** (questions run in parallel; 10 questions cost almost the same latency as 1).
2. **Pass the real conversation thread + latest message**, not just an isolated last word ("Pode ser" is meaningless without the previous turn!).
3. **One concrete judgment per question** — avoid compound "and/or" questions; use separate `noul`s when multiple conditions can be true simultaneously (e.g., `is_price_objection` AND `is_hesitant`).
4. **Companion Noul for Choice** when "none fit" is possible; avoid vague `"other"` options that steal probability mass.
5. **Never treat an API timeout or HTTP error as a "no"** — fall back cleanly to deterministic local guardrails and log the fallback reason (`jev_source="fallback"` vs `"typesafe_jev"`).
6. **Keep clinical emergencies and explicit safety triggers on a 0ms deterministic floor** BEFORE any network call so life-safety never depends on external API latency.
