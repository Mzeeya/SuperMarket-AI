# Campus Mart Customer Assistant

**Name:** Muhammad Zia ul haq
**Roll number:** 12345
**Class:** HCCDA AI 2

An AI customer assistant for Campus Mart, a supermarket. It answers
**store-policy questions** from a policy file (RAG) and **stock / price
questions** from a live stock system (MCP tool). If neither source has the
answer, it says it does not know.

## How it works

| Part | File | What it does |
|---|---|---|
| `search_policy` (RAG tool) | `agent.py` | Splits `data/store_policy.txt` into chunks, embeds them with `nomic-embed-text`, and returns the 3 closest chunks to the question |
| `check_stock` (MCP tool) | `stock_server.py` | MCP server (stdio) that returns price and quantity for a product, or "not found" |
| Agent | `agent.py` | LangChain agent that chooses `search_policy`, `check_stock`, both, or no tool, and answers only from tool results |

## Setup

```bash
pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull qwen3.5:4b
```

Using Gemini instead of Ollama for the chat model: change `CHAT_MODEL` and
`CHAT_PROVIDER` at the top of `agent.py`, and put `GOOGLE_API_KEY=...` in a
local `.env` file (it is git-ignored, so it is never uploaded).

## Run

Run from inside this folder:

```bash
python agent.py          # runs the 5 tests
python agent.py --chat   # ask your own questions
```

## The 5 tests

| # | Question type | Expected tools |
|---|---|---|
| 1 | Eid opening hours | `search_policy` |
| 2 | Basmati rice price and quantity | `check_stock` |
| 3 | Returns policy + fresh milk price and quantity | both tools |
| 4 | Out of scope (cricket) | none - "I'm sorry, I don't know." |
| 5 | Item not in stock system | `check_stock` finds nothing - "I'm sorry, I don't know." |

Screenshots of the output are in the `screenshots/` folder.

## Notes

- No API keys or secrets are stored in this repository.
- The stock data in `stock_server.py` is a small stand-in for a live stock system.
