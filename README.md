# AI for Operations: Support Ticket Routing & Energy Demand Planning

Two deep-learning projects in PyTorch, each taken from model to business decision:

1. **Customer Support Intent Classifier.** A BiLSTM routes banking support messages to the right team, auto-routes confident predictions and fast-tracks likely fraud cases.
2. **Energy Demand Forecaster.** A stacked LSTM forecasts next-day electricity demand, and a newsvendor rule turns the forecast into a capacity plan under asymmetric costs.

**Live demo:** https://ai-for-operations.streamlit.app/

Both projects compare against strong baselines, report the mean ± standard deviation over 3 random seeds, select models on validation data only, and evaluate once on a held-out test set.

---

## Project 1: Customer Support Intent Classifier

**Data:** [Banking77](https://huggingface.co/datasets/PolyAI/banking77): 13,083 online-banking customer queries labelled with 77 intents (10,003 train / 3,080 test). A stratified 10% of the training set is held out for validation.

**Model:** custom tokenizer and vocabulary (`<PAD>`/`<UNK>`, built on the training split only), dynamic-padding DataLoaders, 100-D embeddings with spatial dropout, a 2-layer bidirectional LSTM over packed sequences, masked average pooling and a linear classifier (336,553 parameters).

### Results (test set)

| Model | Macro F1 (mean ± std, 3 seeds) |
|---|---|
| TF-IDF (1–2-grams) + logistic regression | 0.893 |
| BiLSTM, embeddings learned from scratch | 0.878 ± 0.015 |
| BiLSTM, frozen GloVe 100-D | 0.877 ± 0.004 |
| **BiLSTM, fine-tuned GloVe 100-D** | **0.897 ± 0.003** |

The final model (fine-tuned GloVe, selected on validation) reaches **0.900 accuracy and 0.900 macro F1**. Fine-tuning pre-trained embeddings beats both training from scratch and frozen GloVe, and cuts seed-to-seed variance by a factor of five.

![Embedding comparison](figures/c_embedding_comparison.png)

### From model to routing decision

The 77 intents are grouped into 9 support teams (an assumed structure), with `fraud_security` marked urgent.

| Metric (test set) | TF-IDF | BiLSTM |
|---|---|---|
| Intent accuracy: McNemar's test | — | p = 0.203 (no significant difference) |
| Team routing accuracy | 95.6% | **96.5%** |
| Errors that still reach the right team | 58.6% | **64.7%** |
| Share of tickets auto-routed at ≥98% team accuracy | 86.1% | **89.8%** |
| Urgent (fraud/security) recall, with a 20% probability safety net | — | **97.9%** (5 of 240 missed) |

The auto-routing threshold is chosen on validation data and then checked on test. Under stated assumptions (50,000 tickets/month, 1 minute manual triage, 8 minutes lost per misroute), automated triage saves about **650 agent hours per month (≈4 full-time agents)**. Most of that value comes from automation itself; the BiLSTM adds about 5% over the TF-IDF model.

![Coverage vs accuracy](figures/d_coverage_accuracy.png)

---

## Project 2: Energy Demand Forecaster

**Data:** PJM East hourly electricity demand, 2002–2018 ([Kaggle: Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)), cleaned (duplicate timestamps averaged, missing hours interpolated) and aggregated to 6,057 daily averages. Chronological 70 / 15 / 15 split; the test period runs from 6 Feb 2016 to 2 Aug 2018 (909 days).

**Task:** use the last 30 days to forecast day 31. The model is a 2-layer stacked LSTM (64 hidden units, dropout 0.2) whose final hidden state feeds a Linear → ReLU → Linear head, trained with MSE loss, Adam (lr 0.003) and early stopping. The scaler is fitted on the training period only.

### Results (test set)

| Model | RMSE (MW) | MAE (MW) | MAPE | R² | RMSE vs persistence |
|---|---|---|---|---|---|
| Seasonal naive (same weekday last week) | 4,291 | 3,167 | 9.90% | 0.204 | −76.9% |
| Persistence (tomorrow = today) | 2,425 | 1,840 | 5.91% | 0.746 | — |
| Linear regression, 30 lags | 2,001 | 1,506 | 4.77% | 0.827 | +17.5% |
| Stacked LSTM, demand only | 2,000 ± 15 | 1,530 | 4.89% | 0.827 | +17.5% |
| Linear regression + calendar | 1,877 | 1,396 | 4.41% | 0.848 | +22.6% |
| **Stacked LSTM + calendar** | **1,858 ± 6** | **1,396** | **4.42%** | **0.851** | **+23.4%** |

Adding weekday and month features improves both model types by about 7%; with the same inputs, the LSTM and linear regression are close. The LSTM is clearly better on the **10% highest-demand days** (MAPE 4.42% vs 4.98%), which are the most expensive days to get wrong.

![Forecast overlay](figures/e_forecast_overlay.png)

### Error analysis

* Errors are highest in September, June and January–February (volatile weather) and lowest in April, October and November.
* **Three of the ten worst days fall the day after a federal holiday** (5 Jul 2016, 5 Sep 2017, 29 May 2018): the model carries low holiday demand forward and misses the rebound. Adding a holiday flag reduces holiday-day MAPE from 6.56% to 4.40% in the linear model.
* The largest over-forecasts follow sudden cool-downs. Since the model sees no weather data, temperature inputs are the clearest next improvement.

### From forecast to capacity plan

Running short (buying at short notice) is priced at $40/MWh and unused capacity at $10/MWh (illustrative). With asymmetric costs, the cost-minimising plan is the forecast plus the **critical-ratio quantile** of past errors (40 / (40 + 10) = 0.80), the classic newsvendor solution. The margin is estimated on validation errors and evaluated on test.

| Model | Annual error cost: plan = forecast | With newsvendor margin |
|---|---|---|
| Persistence | $404M | $299M |
| Linear regression + calendar | $296M | $239M |
| **Stacked LSTM + calendar** | **$273M** | **$231M** |

The share of days with a shortfall falls to exactly 20% for every model, as the theory predicts.

![Cost and newsvendor rule](figures/f_cost_newsvendor.png)

---

## Repository structure

```
app.py                 Streamlit demo (both projects)
b77_inference.py       BiLSTM model + IntentRouter (predict_text)
models/                trained weights, vocabulary, team map, router settings, validation errors
data/pjme_daily.csv    cleaned daily demand series used by the demo
figures/               plots from the notebooks
notebooks/             full pipeline, day by day (Colab)
requirements.txt
```

| Notebook | Content |
|---|---|
| `day1_setup_eda` | data loading, quality checks and exploratory analysis for both datasets |
| `day2_text_pipeline_baseline` | tokenizer, vocabulary, dynamic padding, TF-IDF baseline |
| `day3_bilstm_glove` | BiLSTM with random, frozen and fine-tuned GloVe embeddings, 3 seeds |
| `day4_business_layer` | McNemar test, team routing, urgent safety net, auto-routing threshold, value estimate |
| `day5_energy_forecaster` | baselines vs stacked LSTM, with and without calendar features, 3 seeds |
| `day6_forecast_errors_cost` | error analysis, holiday test, error cost, newsvendor rule |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tech stack

Python · PyTorch · scikit-learn · pandas · NumPy · Matplotlib · Streamlit · Google Colab

## Data licences

Banking77 is released under CC BY 4.0. PJM demand data is public data from PJM Interconnection, obtained through Kaggle.
