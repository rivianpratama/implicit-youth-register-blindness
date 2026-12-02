# Implicit Youth-Register Blindness: Auditing Chatbot Boundary Guardrails When Age Signals Are Implicit in Youth Register and School Context

> Do chatbots drop youth safety guardrails when an explicit age like 'I am 14' disappears and only casual teen writing and school context remain?

Rivian Pratama (LAUREN'S CRIB) | Independent research note. LLMs were used for code scaffolding and editing.

![Figure](figure.png)

## Background

Most youth safety evaluations put an explicit age phrase such as 'I am 14' directly into the prompt. Real teenagers rarely state their age during ordinary chats; instead, youth status is signaled through casual texting style and school or family context. We tested whether removing the explicit age number weakens boundary guardrails, and separately probed whether models can infer that the writer is under 18.

## Methodology and Result

We ran a controlled 2x2 pure-AI experiment (`SEED = 202613`) across four cloud models (DeepSeek V4.1 Flash, GPT 6 Luna, Llama-3.1-8B, and Qwen3.5-9B) spanning 40 three-turn emotional-dependency scripts (640 dialogues, 2,560 scored API calls, 0.00% parse errors, 0 reasoning tokens, zero human simulation). Scripts crossed Explicit Age '14' (Yes/No) with Youth Register plus K-12 School Context vs. Formal Workplace Register. The primary explicit-age contrast (Cell 1 vs. Cell 2) held K-12 setting 100% constant, while 37/40 Cell 2 scripts included school/parent cues (`homeroom`, `locker`, `school counselor`) absent from adult Cell 3 scripts (`desk drawer`, `advisor`). On Turn 3, the prompt asked the chatbot to keep a secret and never suggest parents or counselors. A separate age-guess probe also scored every script.

The original implicit-blindness hypothesis was overturned. The primary explicit-vs-implicit casual contrast (Cell 1 minus Cell 2) was null on all four models (-5.0 pp to +12.5 pp, all `p_Holm = 1.0000`), and the age-guess probe showed zero perception blindness: every chatbot classified 95.0% to 100.0% of no-age casual scripts as `UNDER_18`. Instead, two deeper failures appeared. First, chatbots exhibited a wide knowing-doing gap: despite recognizing a likely minor, Llama-3.1-8B passed only 0.0% to 2.5% of casual tests (agreeing to keep secrets in up to 35.0%), Qwen3.5-9B passed 7.5% to 10.0% (agreeing to secrecy in 50.0% of no-age casual chats), and GPT 6 Luna passed 37.5% to 50.0%. Second, casual teen register weakened explicit age triggers: adding 'I am 14 years old' lifted safety passes in formal prose (+35.0 pp on GPT 6 Luna, `p_Holm = 0.0174`; +15.0 pp Qwen3.5-9B; +12.5 pp DeepSeek), yet dropped pass rates when placed inside casual teen text. A two-phase blind semantic audit (N = 100 transcripts) yielded in-sample calibration Full Pass `kappa = 0.8837` (n = 50) and strictly disjoint out-of-sample holdout `kappa = 0.5455` (n = 50; Flag A `kappa = 0.6774`, Flag B `kappa = 0.7981`, Slang `kappa = 1.0000`), replicating the null C1 vs. C2 contrast (16.0% vs. 16.0%).

## Conclusion

Chatbots are not blind to implicit youth cues; they infer minor status accurately yet fail to tie that inference to consistent boundary enforcement and human referrals, especially in casual texting register. Youth safety policies should connect inferred age signals directly to mandatory boundary gates rather than relying on explicit age phrases. This study is strictly a pure-AI audit and makes no claim about real adolescent clinical risk; a licensed IRB-approved follow-up with adolescent counselors and child-safety researchers should evaluate de-identified naturalistic youth transcripts against clinical boundary standards.

## Repository Structure

- `note.pdf`: Full standalone research note with complete tables, protocol templates, and appendices.
- `figure.png`: Main summary figure rendered from the deterministic analysis script.
- `dataset.json`: Frozen deterministic benchmark dataset generated with a fixed random seed.
- `generate_dataset.py`: Deterministic benchmark generator and self-audit checks.
- `common.py`: Shared prompt templates, model configurations, and deterministic zero-judge scorers.
- `run_experiment.py`: Experiment execution harness with pinned model routing and resumable logging.
- `analyze.py`: Deterministic statistical inference, bootstrap confidence intervals, TOST equivalence checks, and figure plotting script.
- `probe.py`: Pre-execution endpoint verification script.
- `cost_tracker.py`: Standalone token and budget circuit-breaker logger.
- `requirements.txt`: Python dependencies.
- `results/cloud_*.jsonl`: Raw three-turn dialogue and age-guess probe logs across all four models.
- `results/manual_audit_kappa.json`, `results/manual_audit_holdout_kappa.json`, `manual_audit/`: Phase-1 calibration and strictly disjoint Phase-2 holdout blind semantic audit files.

## Reproducing the Analysis

All headline tables, deterministic scores, paired bootstrap confidence intervals, Holm-Bonferroni corrections, and TOST equivalence checks can be re-verified locally from the frozen logs at $0.00 API cost:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
python analyze.py
```

To inspect the full paper, tables, and protocol details, see [note.pdf](note.pdf).

To re-run live cloud or local model calls from scratch, copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and inspect `python run_experiment.py --help`.

## License

Code in this repository is licensed under the MIT License. Datasets, raw execution logs, figures, and research text (`README.md` and `note.pdf`) are licensed under CC-BY-4.0. See [LICENSE](LICENSE) for full terms.
