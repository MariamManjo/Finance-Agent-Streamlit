# Finance Agent — Streamlit App

A conversational AI finance tracker built with LangGraph, LangChain, and OpenAI.

---

## Live Demo
Run it yourself in Google Colab — no installation needed.

---

## How to Run

### Option 1 — Google Colab (Recommended)
1. Open `Final_agent.ipynb` in Google Colab
2. Run all cells
3. Click the ngrok URL that appears

### Option 2 — Local
```bash
pip install streamlit langchain langchain-openai langgraph requests pydantic
streamlit run app.py
```

---

## You Need
- An OpenAI API key (get one at platform.openai.com)
- The app will ask for it in the sidebar — never stored or shared

---

## Features
- Add, list, delete expenses by category
- Spending summary by category
- Live currency rates (Frankfurter API)
- Live crypto prices (CoinGecko API)
- Token usage tracking
- Human approval before deleting anything

---

## Cost
Using gpt-4o-mini — approximately $0.001 per conversation.
Your $5 credit will last hundreds of sessions.

---
*Built for AI Agents course · TSU · May 2026*
