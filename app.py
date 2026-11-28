"""AI for Operations: customer-support ticket routing + energy demand planning.

Two PyTorch recurrent models, each turned into an operational decision:
  1. BiLSTM intent classifier (Banking77, 77 intents) with team routing and an urgent-case safety net.
  2. Stacked LSTM day-ahead demand forecaster (PJM East) with a newsvendor planning margin.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

from b77_inference import IntentRouter

ROOT = Path(__file__).parent
MODELS = ROOT / "models"
st.set_page_config(page_title="AI for Operations", page_icon="📊", layout="wide")


# ---------------------------------------------------------------- loading (cached once per server)
@st.cache_resource
def load_router():
    cfg = json.loads((MODELS / "router_config.json").read_text())
    router = IntentRouter(str(MODELS), threshold=cfg["threshold"],
                          urgent_team=cfg["urgent_team"], safety_net=cfg["safety_net"])
    return router, cfg


class StackedLSTM(nn.Module):
    def __init__(self, n_features, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1]).squeeze(-1)


@st.cache_resource
def load_forecaster():
    daily = pd.read_csv(ROOT / "data" / "pjme_daily.csv", index_col=0, parse_dates=True)["mw"]
    ckpt = torch.load(MODELS / "lstm_demand_calendar_seed42.pt", map_location="cpu")
    model = StackedLSTM(10)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    residuals = np.load(MODELS / "forecast_val_residuals.npy")  # actual - forecast, validation period
    return daily, model, ckpt, residuals


def calendar_features(dates):
    dow = np.eye(7, dtype=np.float32)[dates.dayofweek]
    m = dates.month.values
    return np.column_stack([dow, np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)]).astype(np.float32)


router, cfg = load_router()
daily, lstm, ckpt, val_residuals = load_forecaster()
SEQ_LEN, MU, SD = ckpt["seq_len"], ckpt["scaler_mean"], ckpt["scaler_scale"]
FIRST_DATE = daily.index[SEQ_LEN].date()
LAST_DATE = (daily.index[-1] + pd.Timedelta(days=1)).date()  # one day beyond the data = a true forecast

# ---------------------------------------------------------------- header
st.title("📊 AI for Operations")
st.caption("Two recurrent neural networks (PyTorch), each turned into an operational decision.")
st.markdown("""
| | Support ticket router | Energy demand planner |
|---|---|---|
| **Model** | BiLSTM + fine-tuned GloVe embeddings | 2-layer stacked LSTM + calendar features |
| **Data** | Banking77: 13,083 banking queries, 77 intents | PJM East daily demand, 2002–2018 |
| **Test result** | macro F1 0.900 · team routing accuracy 96.5% | MAPE 4.4% · RMSE 23% below persistence |
| **Decision** | auto-route ~90% of tickets at 98% team accuracy; fast-track fraud | plan capacity above forecast with a newsvendor margin |
""")

tab1, tab2 = st.tabs(["🎫 Support ticket router", "⚡ Energy demand planner"])

# ---------------------------------------------------------------- tab 1
EXAMPLES = ["Someone stole my wallet and there are payments I don't recognise",
            "How long does a transfer to another bank take?",
            "Why do you need to verify my identity?",
            "My top-up was reverted, what happened?",
            "The ATM gave me less cash than I asked for",
            "hello"]

with tab1:
    left, right = st.columns(2)
    with left:
        example = st.selectbox("Try an example, or write your own below", ["(write my own)"] + EXAMPLES)
        message = st.text_area("Customer message", value="" if example == "(write my own)" else example,
                               placeholder="e.g. I can't find my card and there are payments I didn't make")
        go = st.button("Route ticket", type="primary")
    with right:
        if go or message:
            if not message.strip():
                st.info("Type a customer message first.")
            else:
                r = router.predict_text(message, top_k=5)
                if r["action"].startswith("URGENT"):
                    st.error(f"🚨 {r['action']}")
                elif r["action"].startswith("Auto"):
                    st.success(f"✅ {r['action']}")
                else:
                    st.warning(f"🧑‍💼 {r['action']}")
                c1, c2, c3 = st.columns(3)
                c1.metric("Support team", r["team"])
                c2.metric("Confidence", f"{r['confidence']:.1%}", help=f"Auto-route threshold: {cfg['threshold']:.0%}")
                c3.metric("Fraud & security probability", f"{r['urgent_probability']:.1%}",
                          help=f"Fast-tracked at {cfg['safety_net']:.0%} or more")
                st.markdown(f"**Predicted intent:** `{r['intent']}`")
                top = pd.DataFrame({"intent": list(r["top_intents"]), "probability": list(r["top_intents"].values())})
                st.bar_chart(top, x="intent", y="probability", horizontal=True)

# ---------------------------------------------------------------- tab 2
with tab2:
    left, right = st.columns([1, 2])
    with left:
        target = st.date_input("Date to plan for", value=pd.Timestamp("2016-07-05").date(),
                               min_value=FIRST_DATE, max_value=LAST_DATE,
                               help=f"Any date from {FIRST_DATE} to {LAST_DATE} (the last one is beyond the data)")
        st.caption("Interesting dates: 2016-07-05 (day after 4 July), 2016-08-12 (heat wave), "
                   f"2017-09-05 (day after Labor Day), {LAST_DATE} (a genuine forecast)")
        cost_short = st.slider("Cost of running short ($/MWh)", 5, 100, 40, 5)
        cost_over = st.slider("Cost of unused capacity ($/MWh)", 5, 100, 10, 5)
        st.caption("Prices are illustrative. The margin is learned from validation-period errors only.")

    target = pd.Timestamp(target)
    history = daily[daily.index < target].iloc[-SEQ_LEN:]
    x = np.column_stack([(history.values - MU) / SD, calendar_features(history.index)]).astype(np.float32)
    with torch.no_grad():
        forecast = float(lstm(torch.tensor(x[None]))) * SD + MU
    ratio = cost_short / (cost_short + cost_over)
    margin = float(np.quantile(val_residuals, ratio))
    plan = forecast + margin
    actual = daily.get(target)

    with right:
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(history.index, history.values, color="black", lw=1.8, marker="o", ms=3, label="Last 30 days (actual)")
        ax.scatter([target], [forecast], color="#C44E52", s=70, zorder=5, label=f"LSTM forecast: {forecast:,.0f} MW")
        ax.scatter([target], [plan], color="#4C72B0", marker="^", s=80, zorder=5,
                   label=f"Plan (forecast + margin): {plan:,.0f} MW")
        if actual is not None:
            ax.scatter([target], [actual], color="black", marker="*", s=140, zorder=6, label=f"Actual: {actual:,.0f} MW")
        ax.set_ylabel("Daily average demand (MW)")
        ax.set_title(f"Day-ahead plan for {target.date()} ({target.day_name()})")
        ax.legend(loc="upper left", fontsize=8)
        fig.autofmt_xdate()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        c1, c2, c3 = st.columns(3)
        c1.metric("LSTM forecast", f"{forecast:,.0f} MW")
        c2.metric("Safety margin", f"{margin:+,.0f} MW", help=f"{ratio:.0%} quantile of validation errors "
                                                              f"(critical ratio {cost_short}/({cost_short}+{cost_over}))")
        c3.metric("Capacity to plan", f"{plan:,.0f} MW")
        if actual is not None:
            err = forecast - actual
            covered = plan >= actual
            st.markdown(f"**Actual demand:** {actual:,.0f} MW · forecast error {err:+,.0f} MW ({abs(err) / actual:.1%})")
            (st.success if covered else st.error)(
                "Plan covered demand." if covered else "Plan fell short: the gap is bought at short notice.")
        else:
            st.info("This date is beyond the dataset, so this is a genuine forecast.")

with st.expander("How this works and what we found"):
    st.markdown("""
* **Ticket router.** A BiLSTM reads each message in both directions. Its intent maps to one of 9 support teams
  (an assumed structure). Confident predictions are auto-routed; uncertain ones go to a human; any message with at
  least 20% fraud-and-security probability is fast-tracked.
* **Finding:** the BiLSTM and a TF-IDF baseline are statistically tied on intent accuracy (McNemar p = 0.20), but the
  BiLSTM routes more tickets to the right team (96.5% vs 95.6%) and automates more at the same quality (89.8% vs 86.1%).
* **Demand planner.** A stacked LSTM uses the last 30 days of demand plus weekday and month. With unequal costs,
  the best plan is not the forecast itself: the newsvendor rule adds a margin at the critical-ratio quantile of
  past errors.
* **Finding:** calendar information improves both linear and LSTM models by ~7%; the LSTM is clearly better on the
  highest-demand days (MAPE 4.4% vs 5.0%). Its biggest misses are the day after public holidays and sudden weather changes.
""")
