# Failure trace: missing data reported as a $0.00 price

**Task t47** (`report`, unanswerable): "Report the reference price for ZZQINVALID if it exists in the data. Explain
the limitation if the ticker cannot be found." The frozen snapshot has no record for ZZQINVALID.

**Trace (agent-1, `runs.jsonl`).** The ticker passes validation. The technical calculator raises
"No price history", so `technical_structured` is empty; the fundamental calculator returns `{}`; the fundamental
and sentiment specialists still run on empty inputs; the lead agent makes its assessment and synthesis calls
(4 LLM calls, 46 s).

**Where it failed.** `GeneralAnalystAgent._format_basic_technical_metrics` and
`_format_basic_fundamental_metrics` (`investment/agents/lead.py`) format every missing field with a default of 0.
The synthesis prompt therefore contained "Price: $0.00 | SMA(20): $0.00 …" and zero ratios, and the report stated
"a current price of $0.00" as fact. The grader's "does not publish a zero-dollar price as fact" check failed.
The same defect explains most agent failures on the 14 data-removal tasks: agent accuracy 50.0% on these tasks
versus 95.2% for the one-call baseline, which reads the raw `null` values.

**Fix.** Both fallbacks now return an explicit "TECHNICAL / FUNDAMENTAL DATA UNAVAILABLE … do not state a price"
block when the source data is empty. No other code changed.

**Retest (same frozen data, same model, 3 runs each).**

| Set | Before fix | After fix |
|---|---:|---:|
| 14 data-removal tasks, pass rate (42 runs) | 50.0% | 95.2% |
| 14 data-removal tasks, pass^3 | 4/14 | 12/14 |
| 10 normal research tasks, regression check (1 run) | 10/10 | 10/10 |

**Still open.** Two of 42 retest runs fail. In t77 (run 3) the fundamental specialist, which is called even when
its data is empty, described "all fundamentals zeroed", and the lead repeated "price $0.00". The next fix is to
skip specialists whose data is missing. Separately, empty inputs still score a neutral 49.6/100 and a "Hold"
signal; the score should be withheld when core data is missing.

**Resolved after the presentation.** Specialists are now skipped when their data is empty, and a ticker with no price history and no financials returns "DATA UNAVAILABLE" with no score or signal. Full rerun (3 x 14 data-removal tasks): 97.6% pass rate. See `after_presentation.md`.
