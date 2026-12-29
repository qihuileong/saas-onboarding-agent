# SaaS Onboarding Agent

**An AI agent that reads a SaaS product's API docs, answers questions about them, and helps you make your first real API call.**

Give it a docs link or an OpenAPI spec, and you can:
- **Ask in plain English:** "which endpoint lets me update a meeting?"
- **Explore** every endpoint, with its inputs and example payloads
- **Build and send a real request**, reviewing exactly what will be sent first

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

Forcing the model to reply in a strict format fixed messy output, but not false output. Given a page with no endpoints, it returned **12 convincing fakes** in perfect format. Now the page must contain real endpoints before the model sees it, and the app traces partial pages back to the full spec. That same link now gives the **61 real endpoints**.

*Trade-off:* it sometimes refuses instead of guessing. I prefer that.

### 3. Check the answer, not just the prompt.

Even with the right information in front of it, the model still made up an endpoint. Better prompt wording couldn't guarantee a fix, so code now checks every endpoint in an answer against the spec.

*Trade-off:* the check is only as good as the spec it compares against.

### 4. Search first, even with a big context window.

Sending all 594 Stripe operations would take about **394K tokens** per question. Sending only the 8 most relevant takes about **6K**, so cost doesn't grow with the size of the API.

*Trade-off:* if search misses the right endpoint, the model never sees it.

### 5. A person approves every real request in the browser app.

You see the exact request before it's sent. Credentials never reach the model, and are hidden in previews and logs.

*Trade-off:* one extra click, in exchange for no surprise changes to a live account.

### 6. Start local, then move to a stronger model.

The first version ran entirely on a 7B model on my own machine: free and private, but unreliable and short on context. I moved the reasoning to DeepSeek and kept the local model as a backup. Switching to the backup is always announced, because a weaker model sounds just as confident.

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

Prefer the terminal? Run `uv run python agent.py`.

> **Privacy:** with DeepSeek on, your questions, the API docs and failed API responses may be sent to DeepSeek. Credentials are not. Set `LLM_PROVIDER=ollama` to keep prompts on your machine.

## Current limits

- Works best with an OpenAPI spec; reading plain web pages is less reliable
- Sends JSON requests only, with no file uploads or form data yet
- Sessions aren't saved after a restart

## Tests

Six offline test suites cover parsing, answer checking, credentials and the full browser flow, using real Calendly and Box specs. Commands and design notes are in [CLAUDE.md](CLAUDE.md).

## Tech stack

Python · LangGraph · Streamlit · DeepSeek · Ollama · Pydantic · RAG with local embeddings
