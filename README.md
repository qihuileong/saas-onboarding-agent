# SaaS Onboarding Agent

**An AI agent that reads a SaaS product's API docs, answers questions about them, and helps you make your first real API call.**

Give it a docs link or an OpenAPI spec, and you can:
- **Ask in plain English:** "which endpoint lets me update a meeting?"
- **Explore** every endpoint, with its inputs and example payloads
- **Build and send a real request**, including file uploads, reviewing exactly what will be sent first
- **Have a conversation:** say "create a folder named Reports", then "yes, do it", and the form is filled in for you

*Actively in development and testing.*

---

## The problem

Before anyone can integrate a new SaaS tool, someone technical has to dig through its API docs. What's the base URL? How do you log in? Which endpoint do I need? What does a request look like? Then it's trial and error until the first call works, and the whole thing starts again with the next tool.

An LLM seems like the obvious fix, but it brings a new problem: **it gives wrong answers as confidently as right ones.** An invented endpoint looks just like a real one until the call fails. So the real design question became: *how do you make an AI's answers about an API trustworthy?*

---

## How it works

```mermaid
flowchart LR
    U[Docs link or spec] --> R{OpenAPI spec<br/>found?}
    R -->|Yes| P[Parse directly<br/>no LLM]
    R -->|No| E{Real endpoints<br/>on the page?}
    E -->|Yes| C[Extract with LLM]
    E -->|No| X[Stop, don't guess]
    P --> S[Structured API spec]
    C --> S
    S --> Q[Ask questions]
    S --> A[Review and send<br/>a real request]
```

---

## Design decisions

### 1. Only use AI where it's needed.

An OpenAPI spec is already structured, so plain code reads it, with no chance of the model inventing something. The LLM only steps in when there's no spec.

*Trade-off:* plain web pages are still less reliable than specs.

### 2. No evidence, no answer.

Forcing the model to reply in a strict format fixed messy output, but not false output. Given a page with no endpoints, it returned **12 convincing fakes** in perfect format. Now the page must contain real endpoints before the model sees it, and the app traces partial pages back to the full spec. That same link now gives the **real endpoints**.

*Trade-off:* it sometimes refuses instead of guessing. I prefer that.

### 3. Check the answer, not just the prompt.

Even with the right information in front of it, the model still made up an endpoint. Better prompt wording couldn't guarantee a fix, so code now checks every endpoint in an answer against the spec.

*Trade-off:* the check is only as good as the spec it compares against.

### 4. Search first, even with a big context window.

Sending all 737 Stripe operations would take about **550K tokens** per question. Sending only the 8 most relevant takes about **6K**, so cost doesn't grow with the size of the API.

People and API docs also use different words: "take $20 from this customer" is "Create a PaymentIntent" in Stripe. So the model first rewords the question in the API's terms, and the app searches with both versions.

*Trade-off:* if search misses the right endpoint, the model never sees it.

### 5. A person approves every real request.

You see the exact request before it's sent. Saved credentials never reach the model, and are hidden in previews and logs.

The app doesn't guess units either. If you say 90 and the docs ask for cents, it shows you what the docs say and lets you choose.

*Trade-off:* one extra click, in exchange for no surprise changes to a live account.

### 6. Start local, then move to a stronger model.

The first version ran entirely on a 7B model on my own machine: free and private, but unreliable and short on context. I moved the reasoning to DeepSeek and kept the local model as a backup. If DeepSeek stops working, even mid-conversation, the app switches to the backup and always says so, because a weaker model sounds just as confident.

*Trade-off:* prompts now leave the machine, so fully local mode is still an option.

---

## Quickstart

You'll need Python 3.14+, [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com).

```bash
ollama pull nomic-embed-text   # endpoint search
ollama pull qwen2.5:7b         # local backup model
uv run streamlit run streamlit_app.py
```

To use DeepSeek, add `DEEPSEEK_API_KEY=...` to a `.env` file. Without a key, everything runs locally.

Prefer the terminal? Run `uv run python agent.py`. It's simpler and doesn't have the newer guided steps.

> **Privacy:** with DeepSeek on, your chat, the API docs and failed requests may be sent to DeepSeek. For a successful request it gets one line (such as "returned 12 files") and the names of the fields you filled in; the full response and your request go only if you click **Ask AI about this result**. Saved credentials and file contents are never sent. The app's sidebar has the full list. Set `LLM_PROVIDER=ollama` to keep prompts on your machine.

## Current limits

- Works best with an OpenAPI spec; reading plain web pages is less reliable
- Sends JSON, form data and file uploads, but not XML
- Your chat and saved credentials are cleared when you refresh the page or restart the app

## Tests

Twelve offline test suites cover parsing, answer checking, conversation memory, credentials and the full browser flow, using real Calendly and Box specs. A separate live suite checks real answers on both models. Commands and project rules are in [CLAUDE.md](CLAUDE.md).

## Tech stack

Python · LangGraph · Streamlit · DeepSeek · Ollama · Pydantic · RAG with local embeddings
