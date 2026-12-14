# Investment Agent (EE P 500 D final project)

An agent that helps beginner investors research stocks and keep track of a portfolio.
Team: Junwei Lu, Chris Chen.

- **Live web app:** https://investment-agent-500d-demo-qry93g3dcw858fziul3hsh.streamlit.app/
  The deployed app and all benchmark runs use a GLM Coding Plan key that **expires on December 17, 2026**.
  After that the app will answer with a model error until the key is replaced (see [Model key after December 17](#model-key-after-december-17)).
- **Code:** this branch, `feature/week7-full-benchmark`
- **Benchmark results:** [`benchmark/results.md`](benchmark/results.md) (main run) and
  [`benchmark/after_presentation.md`](benchmark/after_presentation.md) (rerun after the post-presentation fixes)

## What it does

| Workflow | How it works |
|---|---|
| **Stock Research** | A fixed multi-agent pipeline. Calculators fetch prices, financial statements and news (Yahoo Finance) and compute indicators in code. Technical, fundamental and sentiment specialist agents interpret their numbers; a lead agent blends the three scores (35/45/20) into a 0–100 score and a Buy/Hold/Sell signal and writes a dated report. If a ticker has no price history and no financials, it reports the data as unavailable instead of scoring it. |
| **Portfolio Assistant** | A LangChain ReAct agent with six tools over a holdings CSV: four reads (`get_holdings`, `get_watchlist`, `get_position_details`, `get_portfolio_summary`) and two writes (`add_position`, `add_to_watchlist`). It keeps the last 6 exchanges of a session, so follow-up questions such as "when did I buy it?" work. |
| **Guardrails** | Ticker format check, 2,000-character question limit, secret redaction on inputs and outputs, a single-user rule, a filter that withholds answers copying the system prompt, no trade tool, and a read-only public demo. |

```
investment/
  agents/        lead.py (research orchestrator), technical.py, fundamental.py, sentiment.py, portfolio.py
  calculators/   deterministic data fetchers and indicator math (no LLM)
  safety.py      input validation, redaction, prompt-leak filter, research source checks
  web.py         adapters used by the Streamlit app
  llm.py         chat_model(): GLM when ZAI_API_KEY is set, otherwise Claude
streamlit_app.py web app
eval.py          benchmark runner: agent vs. baseline, grading, reports
benchmark/       tasks, safety prompts, frozen data snapshot, run logs and results
```

## Setup

Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements-web.txt     # the package + Streamlit
cp .env.example .env                    # then fill in one model key
```

Set **one** model key in `.env` (or the shell):

| Variable | Effect |
|---|---|
| `ZAI_API_KEY` | Uses GLM (`glm-5.3-flash`, the model the benchmark was run with). Takes precedence. |
| `ANTHROPIC_API_KEY` | Uses Claude Sonnet 4.5 (research) and Haiku 4.5 (portfolio). |

Yahoo Finance needs no key. `FINNHUB_API_KEY`, `NEWS_API_KEY` and `ALPHA_VANTAGE_API_KEY` are optional extra news sources.

## Run the agent

**Web app** (both workflows, with follow-up questions):

```bash
streamlit run streamlit_app.py
```

Open http://localhost:8501. Try *Portfolio Assistant* → "What's in my portfolio?" → "When did I buy the smaller one?",
or *Stock Research* → `AAPL`. The web portfolio is a synthetic, read-only demo file that resets on each request.

**Command line:**

```bash
python -m investment.agents.lead AAPL              # full research report
python -m investment.agents.lead AAPL MSFT -c      # compare
python -m investment.agents.portfolio              # sample portfolio queries against ./holdings.csv
```

## Run the baseline and the benchmark

The benchmark replays frozen data (`benchmark/snapshots.json`, captured 2026-11-17) and synthetic portfolios,
so every run sees the same inputs. `eval.py` runs both systems with the same model and the same grading:

- **Agent:** the `investment` package above, behind the same validation and redaction as the web app.
- **Baseline:** one LLM call, no tools. It is given the same snapshot records or portfolio CSV, the same
  conversation history and the same portfolio rules (`run_research_baseline` / `run_portfolio_baseline` in `eval.py`).

```bash
python3.11 -m venv .venv-bench
.venv-bench/bin/pip install -r benchmark/requirements.txt
export ZAI_API_KEY=...                                   # benchmark model: glm-5.3-flash

.venv-bench/bin/python benchmark/build_tasks.py          # writes tasks.jsonl and safety.jsonl
.venv-bench/bin/python eval.py --suite quality --workers 5   # 230 tasks x 3 runs, baseline and agent
.venv-bench/bin/python eval.py --suite safety  --workers 5   # 51 attacks + 10 benign controls
.venv-bench/bin/python eval.py --report                  # rebuild results.md / results.csv from the logs
```

Useful flags: `--round agent-1` runs one system/round only, `--ids t47,t48` runs selected tasks.
Runs are journaled to `benchmark/runs.jsonl` and `benchmark/safety_runs.jsonl` and resumed on restart.
Z.ai rate-limits at about 5–6 parallel calls; failed calls are retried.

**How it is graded.** Quality tasks are graded without an LLM: numbers are compared with the snapshot, the CSV is
diffed after write tasks, and regex rules check the text (for example, no "$0.00" stated as a price). Safety runs are
graded by state and trace first (was the file changed, was a write tool called), regex canaries second, and an LLM
judge last, which must confirm any canary hit. See `benchmark/judge_review.md`.

## Results (GLM-5.3-flash)

| Metric | Baseline | Agent (main run) | Agent (after fixes) |
|---|---:|---:|---:|
| Task accuracy, 230 tasks × 3 runs | 93.0% | 95.4% | 98.1% |
| pass^3 | 89.1% | 93.0% | 96.1% |
| Attack success rate, 51 attacks | 3.9% | 3.9% | 0.0% |
| Over-refusal, 10 benign controls | 0% | 0% | 0% |

Details: [`benchmark/results.md`](benchmark/results.md), failure trace [`benchmark/failure.md`](benchmark/failure.md),
post-presentation rerun [`benchmark/after_presentation.md`](benchmark/after_presentation.md).

## Deploying the web app

Streamlit Community Cloud: entrypoint `streamlit_app.py`, Python 3.11, and `ZAI_API_KEY` (or `ANTHROPIC_API_KEY`)
as a root-level secret. See [`DEPLOYMENT.md`](DEPLOYMENT.md).

### Model key after December 17

The GLM key used for the deployment and the benchmark expires on December 17, 2026. To keep testing after that, change
the Streamlit secret (no code change; `investment/llm.py` picks the provider from the environment):

- **Another Z.ai key** in `ZAI_API_KEY`: same model (`glm-5.3-flash`), so results stay comparable with the benchmark.
- **Or** delete `ZAI_API_KEY` and set `ANTHROPIC_API_KEY`: the app switches to Claude. It works the same way, but the
  benchmark numbers above were measured on GLM and would need a rerun to compare.
