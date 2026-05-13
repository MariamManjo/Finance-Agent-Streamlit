import streamlit as st
import os
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
import requests

st.set_page_config(
    page_title="Finance Agent", 
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

* { font-family: 'Inter', sans-serif !important; }

/* Full white background like Notion */
.stApp { background: #ffffff !important; }
header { background: #ffffff !important; border-bottom: 1px solid #f0f0f0 !important; }
footer { display: none !important; }

.main .block-container {
    max-width: 720px !important;
    padding: 2rem 1.5rem !important;
    margin: 0 auto !important;
    background: #ffffff !important;
}

/* Sidebar like Linear */
[data-testid="stSidebar"] {
    background: #fafafa !important;
    border-right: 1px solid #ebebeb !important;
    padding: 1.5rem !important;
}
[data-testid="stSidebar"] * { color: #333 !important; }

/* Stat cards like Vercel */
.v-card {
    background: #ffffff;
    border: 1px solid #ebebeb;
    border-radius: 8px;
    padding: 16px;
    margin-bottom: 8px;
}
.v-card-value {
    font-size: 1.5rem;
    font-weight: 600;
    color: #000;
    letter-spacing: -0.5px;
}
.v-card-label {
    font-size: 0.72rem;
    color: #888;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-top: 2px;
}

/* Hero like Linear */
.hero {
    padding: 2rem 0 1.5rem 0;
    border-bottom: 1px solid #f0f0f0;
    margin-bottom: 1.5rem;
}
.hero h1 {
    font-size: 1.5rem !important;
    font-weight: 600 !important;
    color: #000 !important;
    letter-spacing: -0.5px !important;
    margin: 0 !important;
}
.hero p {
    font-size: 0.875rem !important;
    color: #888 !important;
    margin: 4px 0 0 0 !important;
    font-weight: 400 !important;
}

/* Chat messages like Claude/ChatGPT */
[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 12px 0 !important;
    border-bottom: 1px solid #f7f7f7 !important;
    box-shadow: none !important;
}

/* User message bubble */
[data-testid="stChatMessage"][data-testid*="user"] {
    background: #f9f9f9 !important;
    border-radius: 8px !important;
    padding: 12px 16px !important;
}

/* Chat input like Notion AI */
[data-testid="stChatInput"] {
    border: 1px solid #e0e0e0 !important;
    border-radius: 8px !important;
    background: #fff !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06) !important;
}
[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: #111 !important;
    font-size: 0.9rem !important;
}

/* Buttons like Vercel */
.stButton > button {
    background: #000 !important;
    color: #fff !important;
    border: none !important;
    border-radius: 6px !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    padding: 0.4rem 1.2rem !important;
    letter-spacing: 0 !important;
    transition: background 0.15s !important;
}
.stButton > button:hover { background: #333 !important; }

/* Secondary button */
.stButton > button[kind="secondary"] {
    background: #fff !important;
    color: #000 !important;
    border: 1px solid #e0e0e0 !important;
}

/* Text input */
.stTextInput input {
    border: 1px solid #e0e0e0 !important;
    border-radius: 6px !important;
    background: #fff !important;
    font-size: 0.875rem !important;
    color: #111 !important;
    padding: 8px 12px !important;
}
.stTextInput input:focus {
    border-color: #000 !important;
    box-shadow: none !important;
}

/* Approval box */
.approval-box {
    background: #fffbeb;
    border: 1px solid #fcd34d;
    border-radius: 8px;
    padding: 12px 16px;
    font-size: 0.875rem;
    color: #333;
    margin: 12px 0;
}

/* Suggestions */
.suggestion {
    display: inline-block;
    background: #f5f5f5;
    border-radius: 4px;
    padding: 4px 10px;
    font-size: 0.78rem;
    color: #555;
    margin: 3px 2px;
    border: 1px solid #ebebeb;
}

/* Sidebar label */
.sidebar-label {
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 1px;
    color: #999;
    margin-bottom: 8px;
    font-weight: 600;
}

/* All text */
p, span, li { color: #333; }
h1, h2, h3 { color: #000; }
label { color: #666 !important; font-size: 0.8rem !important; }
hr { border-color: #f0f0f0 !important; margin: 1rem 0 !important; }

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-thumb { background: #e0e0e0; border-radius: 2px; } /* Hide broken avatar icons */
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] {
    display: none !important;
}
</style>
""", unsafe_allow_html=True)

# ── sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-label">API Configuration</div>', unsafe_allow_html=True)
    api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
    
    if not api_key:
        st.markdown('<small style="color:#999">Enter your key to start</small>', unsafe_allow_html=True)
        st.stop()
    
    os.environ["OPENAI_API_KEY"] = api_key
    st.markdown("---")
    
    if "EXPENSES" in st.session_state:
        total = sum(e["amount"] for e in st.session_state.EXPENSES)
        tokens = st.session_state.TOTAL_TOKENS["input"] + st.session_state.TOTAL_TOKENS["output"]
        
        st.markdown('<div class="sidebar-label">Overview</div>', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="v-card">
            <div class="v-card-value">{len(st.session_state.EXPENSES)}</div>
            <div class="v-card-label">Expenses</div>
        </div>
        <div class="v-card">
            <div class="v-card-value">${total:.2f}</div>
            <div class="v-card-label">Total Spent</div>
        </div>
        <div class="v-card">
            <div class="v-card-value">{tokens:,}</div>
            <div class="v-card-label">Tokens Used</div>
        </div>
        <div class="v-card">
            <div class="v-card-value">${tokens * 0.000001:.5f}</div>
            <div class="v-card-label">Est. Cost</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown('<div class="sidebar-label">Suggestions</div>', unsafe_allow_html=True)
    st.markdown("""
    <div>
        <span class="suggestion">Add lunch $12 in food</span>
        <span class="suggestion">Show my expenses</span>
        <span class="suggestion">Bitcoin price</span>
        <span class="suggestion">USD to EUR</span>
        <span class="suggestion">Summarize spending</span>
        <span class="suggestion">Delete expense 1</span>
    </div>
    """, unsafe_allow_html=True)

# ── session state ─────────────────────────────────────────
for key, val in [("messages", []), ("EXPENSES", []),
                  ("EXPENSE_ID", {"next": 1}),
                  ("TOTAL_TOKENS", {"input": 0, "output": 0}),
                  ("waiting_for_approval", False),
                  ("graph", None)]:
    if key not in st.session_state:
        st.session_state[key] = val

EXPENSES = st.session_state.EXPENSES
EXPENSE_ID = st.session_state.EXPENSE_ID
TOTAL_TOKENS = st.session_state.TOTAL_TOKENS

# ── tools ─────────────────────────────────────────────────
@tool
def add_expense(description: str, amount: float, category: str) -> str:
    """Add a new expense. Args: description, amount, category."""
    expense = {"id": EXPENSE_ID["next"], "description": description, "amount": amount, "category": category}
    EXPENSES.append(expense)
    EXPENSE_ID["next"] += 1
    return f"Added expense #{expense['id']}: '{description}' — ${amount:.2f} ({category})"

@tool
def list_expenses() -> str:
    """List all recorded expenses."""
    if not EXPENSES:
        return "No expenses recorded yet."
    lines = [f"#{e['id']}  {e['description']:<20} ${e['amount']:>7.2f}  {e['category']}" for e in EXPENSES]
    total = sum(e["amount"] for e in EXPENSES)
    return "Expenses:\n\n" + "\n".join(lines) + f"\n\n─────────────────────\nTotal   ${total:.2f}"

@tool
def summarize_by_category() -> str:
    """Summarize total spending grouped by category."""
    if not EXPENSES:
        return "No expenses yet."
    summary = {}
    for e in EXPENSES:
        summary[e["category"]] = summary.get(e["category"], 0) + e["amount"]
    lines = [f"{cat:<18} ${amt:.2f}" for cat, amt in sorted(summary.items())]
    total = sum(summary.values())
    return "Spending by category:\n\n" + "\n".join(lines) + f"\n\n─────────────────────\nTotal   ${total:.2f}"

@tool
def get_token_usage() -> str:
    """Get total token usage and estimated cost."""
    total = TOTAL_TOKENS["input"] + TOTAL_TOKENS["output"]
    return f"Token usage\n\nInput:   {TOTAL_TOKENS['input']:,}\nOutput:  {TOTAL_TOKENS['output']:,}\nTotal:   {total:,}\nCost:    ${total * 0.000001:.6f}"

@tool
def get_exchange_rate(base: str, target: str) -> str:
    """Get live currency exchange rate. Args: base, target."""
    try:
        data = requests.get(f"https://api.frankfurter.app/latest?from={base}&to={target}").json()
        rate = data["rates"][target.upper()]
        return f"1 {base.upper()} = {rate} {target.upper()}\nUpdated {data['date']}"
    except:
        return f"Could not get rate for {base}/{target}."

@tool
def get_crypto_price(coin: str) -> str:
    """Get current crypto price in USD. Args: coin name."""
    try:
        data = requests.get(f"https://api.coingecko.com/api/v3/simple/price?ids={coin}&vs_currencies=usd&include_24hr_change=true").json()
        price = data[coin]["usd"]
        change = data[coin].get("usd_24h_change", 0)
        direction = "+" if change >= 0 else ""
        return f"{coin.capitalize()}\n\nPrice:     ${price:,.2f}\n24h:       {direction}{change:.2f}%"
    except:
        return f"Could not find '{coin}'."

@tool
def delete_expense(expense_id: int) -> str:
    """Delete an expense by ID. Requires human approval."""
    expense = next((e for e in EXPENSES if e["id"] == expense_id), None)
    if not expense:
        return f"No expense found with ID {expense_id}."
    approval = interrupt(f"Delete expense #{expense_id}: '{expense['description']}' (${expense['amount']:.2f})?")
    if approval.lower() in ["yes", "y"]:
        EXPENSES.remove(expense)
        return f"Deleted expense #{expense_id}."
    return f"Kept expense #{expense_id}."

# ── graph ─────────────────────────────────────────────────
def build_graph():
    tools = [add_expense, list_expenses, delete_expense,
             summarize_by_category, get_exchange_rate,
             get_crypto_price, get_token_usage]
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    llm_with_tools = llm.bind_tools(tools)

    def agent_node(state: MessagesState):
        response = llm_with_tools.invoke(state["messages"])
        if hasattr(response, "usage_metadata") and response.usage_metadata:
            TOTAL_TOKENS["input"] += response.usage_metadata.get("input_tokens", 0)
            TOTAL_TOKENS["output"] += response.usage_metadata.get("output_tokens", 0)
        return {"messages": [response]}

    def should_continue(state: MessagesState):
        return "tools" if state["messages"][-1].tool_calls else END

    tool_node = ToolNode(tools)
    g = StateGraph(MessagesState)
    g.add_node("agent", agent_node)
    g.add_node("tools", tool_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=MemorySaver())

if st.session_state.graph is None:
    st.session_state.graph = build_graph()

graph = st.session_state.graph

# ── main ──────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>Finance Agent</h1>
    <p>Track expenses, monitor markets, manage your money through conversation.</p>
</div>
""", unsafe_allow_html=True)

# Approval
if st.session_state.waiting_for_approval:
    st.markdown('<div class="approval-box">Approval required before proceeding with this action.</div>', unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 1, 4])
    if col1.button("Confirm"):
        config = {"configurable": {"thread_id": "streamlit-session"}}
        result = graph.invoke(Command(resume="yes"), config=config)
        st.session_state.waiting_for_approval = False
        st.session_state.messages.append({"role": "assistant", "content": result["messages"][-1].content})
        st.rerun()
    if col2.button("Cancel"):
        config = {"configurable": {"thread_id": "streamlit-session"}}
        result = graph.invoke(Command(resume="no"), config=config)
        st.session_state.waiting_for_approval = False
        st.session_state.messages.append({"role": "assistant", "content": result["messages"][-1].content})
        st.rerun()

# Chat
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

if prompt := st.chat_input("Message Finance Agent..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.spinner(""):
        config = {"configurable": {"thread_id": "streamlit-session"}}
        result = graph.invoke(
            {"messages": [{"role": "user", "content": prompt}]},
            config=config
        )

    if result.get("__interrupt__"):
        st.session_state.waiting_for_approval = True
        st.session_state.messages.append({"role": "assistant", "content": result["__interrupt__"][0].value})
    else:
        response = result["messages"][-1].content
        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.write(response)
    st.rerun()
