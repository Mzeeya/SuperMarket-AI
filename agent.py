"""Campus Mart customer assistant.

- search_policy : RAG tool over data/store_policy.txt          (TODO 1-3)
- check_stock   : MCP tool served by stock_server.py           (TODO 4)
- agent         : picks one tool, both tools, or no tool       (TODO 5)
- tests         : 5 questions that show every behaviour        (TODO 6)

Run from inside the supermarket_agent folder:
    python agent.py          # runs the 5 tests
    python agent.py --chat   # ask your own questions
"""
import asyncio
import sys
from pathlib import Path

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:  # optional: loads GOOGLE_API_KEY from a local .env file (never commit it)
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ---------------------------------------------------------------- settings
# Gemini instead of Ollama: CHAT_MODEL = "gemini-2.5-flash"
#                           CHAT_PROVIDER = "google_genai"   (+ set GOOGLE_API_KEY)
CHAT_MODEL = "qwen3.5:4b"
CHAT_PROVIDER = "ollama"
EMBED_MODEL = "nomic-embed-text"

HERE = Path(__file__).parent
POLICY_FILE = HERE / "data" / "store_policy.txt"
STOCK_SERVER = HERE / "stock_server.py"


# ------------------------------------------------ TODO 1: load and split
def load_chunks():
    """Read the policy file and cut it into small overlapping chunks."""
    text = POLICY_FILE.read_text(encoding="utf-8")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    return splitter.create_documents([text])


# ------------------------------------------ TODO 2: embed + vector store
_vectorstore = None


def get_vectorstore():
    """Build the in-memory vector store once, then reuse it."""
    global _vectorstore
    if _vectorstore is None:
        embeddings = OllamaEmbeddings(model=EMBED_MODEL)
        _vectorstore = InMemoryVectorStore(embedding=embeddings)
        _vectorstore.add_documents(load_chunks())
    return _vectorstore


# ----------------------------------------------- TODO 3: the RAG tool
@tool
def search_policy(query: str) -> str:
    """Search Campus Mart's store policy file.

    Use for questions about returns, refunds, opening hours, delivery,
    payment methods, discounts, loyalty cards, bags, or lost and found.
    Do NOT use for prices or stock levels.
    """
    docs = get_vectorstore().similarity_search(query, k=3)
    if not docs:
        return "No matching policy text was found."
    return "\n\n".join(
        f"[Policy passage {i}]\n{d.page_content}" for i, d in enumerate(docs, 1)
    )


# --------------------------------------------- TODO 5: prompt + agent
SYSTEM_PROMPT = """You are the Campus Mart customer assistant.

Choose tools like this:
1. Store-policy questions (returns, refunds, hours, delivery, payment, discounts) -> call search_policy.
2. Price, stock or availability questions -> call check_stock.
3. If a question has BOTH a policy part and a stock/price part -> call BOTH tools.
4. Greetings and thanks need no tool.

Answer rules:
- Use ONLY what the tools return. Never guess and never use general knowledge for policies, prices or stock.
- If check_stock says no matching item was found, reply exactly: "I'm sorry, I don't know."
- If the tool results do not contain the answer, or the question is not about Campus Mart, reply exactly: "I'm sorry, I don't know."
- Keep answers short and friendly.
"""


async def build_agent():
    client = MultiServerMCPClient(
        {
            "stock": {
                "command": sys.executable,
                "args": [str(STOCK_SERVER)],
                "transport": "stdio",
            }
        }
    )
    mcp_tools = await client.get_tools()  # -> check_stock
    model = init_chat_model(CHAT_MODEL, model_provider=CHAT_PROVIDER, temperature=0)
    return create_agent(
        model,
        tools=[search_policy, *mcp_tools],
        system_prompt=SYSTEM_PROMPT,
    )


# ------------------------------------------------------ TODO 6: 5 tests
TESTS = [
    ("Policy only (RAG)",
     "What time does Campus Mart open on Eid?"),
    ("Stock only (MCP)",
     "How much is a 5kg bag of basmati rice and how many do you have?"),
    ("Both tools",
     "Can opened food items be returned, and what are the price and quantity of fresh milk 1L?"),
    ("Neither tool - out of scope",
     "Who won the cricket match yesterday?"),
    ("Tool finds nothing - must say it does not know",
     "Do you sell caviar?"),
]


def text_of(message) -> str:
    """Final answer as plain text (some providers return a list of parts)."""
    content = message.content
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p)
                       for p in content)
    return content


async def ask(agent, question: str):
    result = await agent.ainvoke({"messages": [{"role": "user", "content": question}]})
    msgs = result["messages"]
    used = [tc["name"] for m in msgs for tc in (getattr(m, "tool_calls", None) or [])]
    return used, text_of(msgs[-1])


async def run_tests(agent):
    for n, (label, question) in enumerate(TESTS, 1):
        used, answer = await ask(agent, question)
        print("=" * 70)
        print(f"TEST {n}: {label}")
        print(f"Question   : {question}")
        print(f"Tools used : {', '.join(used) if used else 'none'}")
        print(f"Answer     : {answer}")
    print("=" * 70)


async def chat(agent):
    print("Campus Mart assistant. Type 'quit' to exit.")
    while True:
        q = input("\nYou: ").strip()
        if q.lower() in {"quit", "exit", ""}:
            break
        used, answer = await ask(agent, q)
        print(f"[tools: {', '.join(used) if used else 'none'}]")
        print(f"Assistant: {answer}")


async def main():
    agent = await build_agent()
    if "--chat" in sys.argv:
        await chat(agent)
    else:
        await run_tests(agent)


if __name__ == "__main__":
    asyncio.run(main())
