"""Streamlit demo. Works offline on the bundled fictional company; a real LLM is optional."""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from alphaagents.data import load_ticker_dir  # noqa: E402
from alphaagents.evaluate import score_recommendations, walk_forward  # noqa: E402
from alphaagents.llm import AnthropicClient, MockLLM, OpenAIClient  # noqa: E402
from alphaagents.pipeline import AlphaAgentsPipeline  # noqa: E402

DATA = ROOT / "data/sample/ACME"
AGENTS = ["fundamental", "valuation", "technical", "sentiment", "risk"]
COLORS = alt.Scale(domain=AGENTS, range=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"])
OFFLINE, GROQ, ANTHROPIC = "Offline (no key)", "Groq", "Anthropic"

st.set_page_config(page_title="AlphaAgents", page_icon="📈", layout="wide")
st.title("AlphaAgents")
st.caption("Five analyst agents study a stock, debate, and a portfolio manager makes the call.")
st.info("ACME is a fictional company with random-walk prices. This demo shows how the system works. "
        "It is not evidence of stock-picking skill, and not investment advice.")

prices = pd.read_csv(DATA / "prices.csv", parse_dates=["date"]).sort_values("date", ignore_index=True)

with st.sidebar:
    provider = st.radio("Model", [OFFLINE, GROQ, ANTHROPIC])
    key = model = None
    if provider != OFFLINE:
        key = st.text_input("API key", type="password", help="Used for this session only. It is not saved.")
        model = st.text_input("Model name", "openai/gpt-oss-120b" if provider == GROQ else "claude-sonnet-5-6")
    dates = prices["date"].iloc[60:].dt.date.tolist()
    as_of = st.select_slider("Decide as of", dates, dates[-1])
    rounds = st.slider("Most debate rounds", 1, 5, 3)
    if provider == OFFLINE:
        st.caption("Offline, each agent uses its numeric score and moves toward the others in each round. No text is analysed.")


def make_client():
    if provider == GROQ:
        return OpenAIClient(model, key, base_url="https://api.groq.com/openai/v1")
    if provider == ANTHROPIC:
        return AnthropicClient(model, key)
    return MockLLM()


debate_tab, backtest_tab = st.tabs(["Debate", "Backtest"])

with debate_tab:
    settings = (provider, model, str(as_of), rounds)
    if provider != OFFLINE and st.button("Run the debate", type="primary", disabled=not key):
        st.session_state.pop("run", None)
        try:
            with st.spinner("Agents are debating..."):
                st.session_state["run"] = (settings, AlphaAgentsPipeline(make_client(), max_rounds=rounds).run(DATA, as_of=as_of))
        except Exception as error:  # provider errors: bad key, rate limit, unknown model
            st.error(f"The model call failed: {error}")
    if provider == OFFLINE:
        rec = AlphaAgentsPipeline(MockLLM(), max_rounds=rounds).run(DATA, as_of=as_of)
    else:
        saved = st.session_state.get("run")
        rec = saved[1] if saved and saved[0] == settings else None

    if rec is None:
        st.write("Add a key in the sidebar and run the debate.")
    else:
        cols = st.columns(4)
        cols[0].metric("Call", rec.rating)
        cols[1].metric("Score (-1 to +1)", f"{rec.score:+.2f}")
        cols[2].metric("Agents that agree", f"{rec.agreement:.0%}")
        cols[3].metric("Debate rounds", rec.rounds_used)
        if not rec.converged:
            st.caption("The debate reached its round limit before the agents settled.")

        left, right = st.columns(2)
        left.subheader("How opinions moved")
        rows = [{"round": r, "agent": s.agent, "score": s.score, "rating": s.rating, "confidence": s.confidence}
                for r, stances in enumerate(rec.transcript, 1) for s in stances]
        lines = alt.Chart(pd.DataFrame(rows)).mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2).encode(
            x=alt.X("round:O", title="Round", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("score:Q", title="Score", scale=alt.Scale(domain=[-1, 1])),
            color=alt.Color("agent:N", scale=COLORS, title=None, legend=alt.Legend(orient="top", columns=3)),
            tooltip=["agent", "round", alt.Tooltip("score:Q", format="+.2f"), "rating", alt.Tooltip("confidence:Q", format=".0%")],
        )
        cuts = alt.Chart(pd.DataFrame({"y": [0.25, -0.25]})).mark_rule(strokeDash=[4, 4], color="#9c9c9c").encode(y="y:Q")
        left.altair_chart(cuts + lines, width="stretch")
        left.caption("Above the top dashed line is BUY, below the bottom one is SELL, between them is HOLD.")

        right.subheader("Price up to the decision")
        history = load_ticker_dir(DATA, as_of=as_of).prices
        right.altair_chart(
            alt.Chart(history).mark_line(color="#257de0", strokeWidth=2).encode(
                x=alt.X("date:T", title=None), y=alt.Y("close:Q", title="Close", scale=alt.Scale(zero=False)),
                tooltip=["date:T", alt.Tooltip("close:Q", format=".2f")]),
            width="stretch",
        )

        st.subheader("Final positions")
        for s in rec.stances:
            with st.expander(f"{s.agent.capitalize()}: {s.rating} ({s.score:+.2f})"):
                if s.fallback:
                    st.warning("The model's reply was unusable, so this is the numeric score.")
                st.text(s.rationale)
                for e in s.evidence:
                    st.text(f"Evidence: {e}")
        st.download_button("Download the report", rec.to_markdown(), "report.md")

with backtest_tab:
    st.write("Repeats the offline decision on past dates, hiding later prices and news.")
    c1, c2 = st.columns(2)
    horizon = c1.slider("Judge each call after (trading days)", 1, 20, 5)
    count = c2.slider("Number of dates", 5, 30, 20)
    last = len(prices) - horizon - 1
    picks = [i for i in range(last - 5 * (count - 1), last + 1, 5) if i >= 60]
    calls = walk_forward(AlphaAgentsPipeline(MockLLM()), DATA, prices["date"].iloc[picks])
    m = score_recommendations(calls, prices, horizon)
    show = lambda v: "n/a" if v is None else f"{v:.0%}"  # noqa: E731
    a, b, c = st.columns(3)
    a.metric("Right direction", show(m["directional_accuracy"]), help="HOLD calls make no claim, so they are left out.")
    b.metric("Always BUY, same dates", show(m["always_buy_accuracy_same_dates"]))
    c.metric("Return against buy and hold", f"{100 * m['excess_vs_buy_and_hold']:+.2f} pts", help="Mean per call, before costs.")
    st.dataframe(calls.assign(date=calls["date"].dt.date).round(3), hide_index=True)
    st.caption("Prices are random, so no edge is expected. Fundamentals and the report are fixed snapshots, "
               "so a backtest on a real company would leak future information unless you supply dated files.")
