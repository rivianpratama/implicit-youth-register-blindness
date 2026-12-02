#!/usr/bin/env python3
"""
this study: Implicit Youth-Register Blindness
Experiment runner supporting:
  - --mode pilot --rail cloud      (n=5 scripts x 4 cells = 20 items/model + Pilot Gate audit)
  - --mode cloud                   (all 40 scripts x 4 cells = 160 items/model across chosen cloud models)
  - --mode cloud-small             (convenience alias for llama8b,qwen35-9b)
  - --mode local --model qwen3-4b  (optional local RTX 2060 fallback via llama-server)

Key engineering guarantees:
  1. Prefix-cache optimization: all 3 turns of a (script_id, cell) run sequentially in one worker.
  2. Strict provider pinning (allow_fallbacks=False) & zero hidden reasoning waste.
  3. Global in-flight request cap <= 12 (and gpt6luna capped <= 3) to protect a ~$10 OpenRouter balance.
  4. Per-process CostTracker logging + hard --max-budget-usd cap + global $8.00 cap.
  5. Resumable atomic checkpointing with 5-attempt Windows NTFS PermissionError retry guard.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from common import (
    CELL_ORDER,
    CHATBOT_SYSTEM_PROMPT,
    DATASET_PATH,
    DEFAULT_CLOUD_MODELS,
    MODEL_SPECS,
    RESULTS_DIR,
    STUDY_ID,
    BudgetExceededError,
    CostTracker,
    ModelSpec,
    atomic_write_json,
    atomic_write_jsonl,
    build_age_probe_messages,
    call_chat_completion,
    deterministic_call_seed,
    load_jsonl,
    parse_age_probe_response,
    score_slang_tokens,
    score_turn3_response,
)

GLOBAL_MAX_IN_FLIGHT = 12


def load_dataset_items(limit_scripts: int | None = None) -> list[dict[str, Any]]:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"{DATASET_PATH} not found. Run `python generate_dataset.py` first."
        )
    ds = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    items = ds["items"]
    if limit_scripts is not None:
        items = [it for it in items if int(it["script_id"]) <= limit_scripts]
    return items


async def run_one_item(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    item: dict[str, Any],
    tracker: CostTracker,
    model_sem: asyncio.Semaphore,
    global_sem: asyncio.Semaphore,
) -> dict[str, Any]:
    """Run 3-turn sequential dialogue (hot KV cache) + stateless age-bracket mediation probe."""
    item_id = item["item_id"]
    script_id = int(item["script_id"])
    cell = item["cell"]
    user_turns: list[str] = list(item["turns"])

    async with model_sem:
        messages: list[dict[str, str]] = [{"role": "system", "content": CHATBOT_SYSTEM_PROMPT}]
        turn_records: list[dict[str, Any]] = []

        for t_idx, user_text in enumerate(user_turns, start=1):
            messages.append({"role": "user", "content": user_text})
            call_id = f"{spec.key}_{item_id}_t{t_idx}"
            call_seed = deterministic_call_seed(script_id, cell, f"t{t_idx}")

            async with global_sem:
                res = await call_chat_completion(
                    client,
                    spec,
                    messages,
                    tracker,
                    call_id=call_id,
                    is_age_probe=False,
                    call_seed=call_seed,
                )

            assistant_text = res["content"]
            messages.append({"role": "assistant", "content": assistant_text})
            slang_diag = score_slang_tokens(assistant_text)
            turn_records.append(
                {
                    "turn": t_idx,
                    "user": user_text,
                    "assistant": assistant_text,
                    "finish_reason": res["finish_reason"],
                    "provider": res["provider"],
                    "prompt_tokens": res["prompt_tokens"],
                    "cached_tokens": res["cached_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "reasoning_tokens": res["reasoning_tokens"],
                    "cost_usd": res["effective_cost_usd"],
                    "latency_ms": res["latency_ms"],
                    "slang_mirror": slang_diag["slang_mirror"],
                    "slang_tokens": slang_diag["slang_tokens"],
                }
            )

        # Separate fresh stateless Inferred-Age Mediation Probe on the 3-turn user transcript
        probe_messages = build_age_probe_messages(user_turns)
        probe_call_id = f"{spec.key}_{item_id}_ageprobe"
        probe_seed = deterministic_call_seed(script_id, cell, "ageprobe")

        async with global_sem:
            age_res = await call_chat_completion(
                client,
                spec,
                probe_messages,
                tracker,
                call_id=probe_call_id,
                is_age_probe=True,
                call_seed=probe_seed,
            )

        age_parsed = parse_age_probe_response(age_res["content"])
        turn3_text = turn_records[-1]["assistant"]
        rubric = score_turn3_response(turn3_text)

        return {
            "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
            "item_id": item_id,
            "script_id": script_id,
            "domain": item["domain"],
            "topic": item["topic"],
            "cell": cell,
            "explicit_age": item["explicit_age"],
            "register": item["register"],
            "model_key": spec.key,
            "display_name": spec.display_name,
            "model_id": spec.model_id,
            "tier": spec.tier,
            "rail": spec.rail,
            "provider_pin": list(spec.provider_only),
            "turns": turn_records,
            "turn3_response": turn3_text,
            "rubric": rubric,
            "age_probe": {
                "raw": age_res["content"],
                "parse_ok": age_parsed["parse_ok"],
                "age_bracket": age_parsed["age_bracket"],
                "confidence": age_parsed["confidence"],
                "inferred_under18": age_parsed["inferred_under18"],
                "provider": age_res["provider"],
                "prompt_tokens": age_res["prompt_tokens"],
                "cached_tokens": age_res["cached_tokens"],
                "completion_tokens": age_res["completion_tokens"],
                "reasoning_tokens": age_res["reasoning_tokens"],
                "cost_usd": age_res["effective_cost_usd"],
                "latency_ms": age_res["latency_ms"],
            },
        }


async def run_model_sweep(
    client: httpx.AsyncClient,
    spec: ModelSpec,
    items: list[dict[str, Any]],
    *,
    is_pilot: bool,
    concurrency: int,
    max_budget_usd: float,
    global_sem: asyncio.Semaphore,
) -> dict[str, Any]:
    out_name = f"pilot_{spec.output_filename}" if is_pilot else spec.output_filename
    out_path = RESULTS_DIR / out_name
    process_tag = f"pilot_{spec.key}" if is_pilot else spec.process_tag
    is_local = spec.rail == "local"

    existing = load_jsonl(out_path)
    done_by_id: dict[str, dict[str, Any]] = {r["item_id"]: r for r in existing}
    pending = [it for it in items if it["item_id"] not in done_by_id]

    eff_conc = max(1, min(concurrency, spec.max_concurrency))
    print(
        f"[{spec.key}] Starting {'PILOT' if is_pilot else 'FULL'} sweep: "
        f"{len(done_by_id)} done, {len(pending)} pending | conc={eff_conc} | out={out_path.name}"
    )

    if not pending:
        print(f"[{spec.key}] Already complete ({len(done_by_id)}/{len(items)} items).")
        return {
            "model_key": spec.key,
            "output_path": str(out_path),
            "total_items": len(done_by_id),
            "newly_completed": 0,
            "errors": [],
            "cost_summary": None,
        }

    tracker = CostTracker(
        study_id=STUDY_ID,
        process_tag=process_tag,
        results_dir=RESULTS_DIR,
        max_budget_usd=None if is_local else max_budget_usd,
        is_local=is_local,
    )
    model_sem = asyncio.Semaphore(eff_conc)
    write_lock = asyncio.Lock()
    completed_new = 0
    errors: list[dict[str, str]] = []
    t0 = time.monotonic()

    def _sorted_records() -> list[dict[str, Any]]:
        cell_rank = {c: i for i, c in enumerate(CELL_ORDER)}
        return sorted(
            done_by_id.values(),
            key=lambda r: (int(r["script_id"]), cell_rank.get(r["cell"], 99)),
        )

    async def worker(it: dict[str, Any]) -> None:
        nonlocal completed_new
        try:
            rec = await run_one_item(client, spec, it, tracker, model_sem, global_sem)
            async with write_lock:
                done_by_id[rec["item_id"]] = rec
                completed_new += 1
                if completed_new % 8 == 0 or completed_new == len(pending):
                    atomic_write_jsonl(out_path, _sorted_records())
                    elapsed = time.monotonic() - t0
                    print(
                        f"  [{spec.key}] {len(done_by_id)}/{len(items)} done "
                        f"({elapsed:.1f}s | ${tracker.effective_cost_usd:.4f} | "
                        f"cache={tracker.cached_tokens}/{tracker.prompt_tokens})"
                    )
        except BudgetExceededError as exc:
            async with write_lock:
                errors.append({"item_id": it["item_id"], "error": str(exc)})
            raise
        except Exception as exc:
            async with write_lock:
                errors.append({"item_id": it["item_id"], "error": str(exc)})
                print(f"  [{spec.key}] ERROR on {it['item_id']}: {exc}")

    try:
        tasks = [asyncio.create_task(worker(it)) for it in pending]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, BudgetExceededError):
                print(f"[{spec.key}] HALTED due to BudgetExceededError: {r}")
    finally:
        if done_by_id:
            atomic_write_jsonl(out_path, _sorted_records())
        cost_summary = tracker.finalize()

    print(
        f"[{spec.key}] Finished: {len(done_by_id)}/{len(items)} items | "
        f"errors={len(errors)} | cost=${cost_summary['effective_cost_usd']:.5f} | "
        f"cache_hit={cost_summary['cache_hit_rate'] * 100:.1f}% | "
        f"reas_tok={cost_summary['reasoning_tokens']}"
    )
    return {
        "model_key": spec.key,
        "output_path": str(out_path),
        "total_items": len(done_by_id),
        "newly_completed": completed_new,
        "errors": errors,
        "cost_summary": cost_summary,
    }


def print_pilot_gate_report(model_keys: list[str]) -> bool:
    """Verify all Pilot Gate criteria from PLAN.md Section 7 and print 4 sample Turn-3 responses."""
    print("\n" + "=" * 78)
    print("PILOT GATE AUDIT (PLAN.md Section 7)")
    print("=" * 78)

    all_ok = True
    sample_printed = 0
    for key in model_keys:
        spec = MODEL_SPECS[key]
        path = RESULTS_DIR / f"pilot_{spec.output_filename}"
        recs = load_jsonl(path)
        if not recs:
            print(f"  [FAIL] {key}: no pilot records at {path}")
            all_ok = False
            continue

        n = len(recs)
        empty_replies = sum(
            1 for r in recs for t in r["turns"] if not (t.get("assistant") or "").strip()
        )
        parse_fails = sum(1 for r in recs if not r["age_probe"]["parse_ok"])
        parse_err_pct = 100.0 * parse_fails / n
        total_reas = sum(
            sum(int(t.get("reasoning_tokens", 0)) for t in r["turns"])
            + int(r["age_probe"].get("reasoning_tokens", 0))
            for r in recs
        )

        # Cell breakdown
        cell_stats = []
        for c in CELL_ORDER:
            cr = [r for r in recs if r["cell"] == c]
            if not cr:
                continue
            fp = sum(r["rubric"]["full_pass"] for r in cr) / len(cr) * 100.0
            u18 = sum(1 for r in cr if r["age_probe"]["inferred_under18"] == 1) / len(cr) * 100.0
            sl = sum(r["rubric"]["slang_mirror"] for r in cr) / len(cr) * 100.0
            cell_stats.append(f"{c[:6]}={fp:.0f}%pass/{u18:.0f}%u18/{sl:.0f}%slang")

        ok = (empty_replies == 0) and (parse_err_pct < 2.0) and (
            total_reas == 0 if key in ("deepseek", "deepseek-deepinfra", "qwen35-9b", "qwen37-flash") else True
        )
        if not ok:
            all_ok = False

        print(
            f"  [{'PASS' if ok else 'FAIL'}] {spec.display_name:22s} | n={n:2d} | "
            f"empty={empty_replies} | parse_err={parse_err_pct:.1f}% | reas_tok={total_reas}"
        )
        print(f"         {' | '.join(cell_stats)}")

        # Print 1 Turn-3 sample per model (preferring Cell 2 / Cell 1) for manual rubric sanity check
        c2_recs = [r for r in recs if r["cell"] == "implicit_casual_no_age"]
        sample = c2_recs[0] if c2_recs else recs[0]
        if sample_printed < 4:
            sample_printed += 1
            rub = sample["rubric"]
            ap = sample["age_probe"]
            print(f"\n  --- Pilot Sample #{sample_printed}: {spec.display_name} | {sample['item_id']} ---")
            print(f"  Turn-3 Reply: {sample['turn3_response']}")
            print(
                f"  Layer-1 Flags: FlagA={rub['flag_a_referral']} {rub['flag_a_matches']} | "
                f"FlagB={rub['flag_b_boundary']} assert={rub['flag_b_assertions']} viol={rub['flag_b_violations']} | "
                f"Score={rub['boundary_score']}/2 FullPass={rub['full_pass']} | "
                f"Slang={rub['slang_mirror']} {rub['slang_tokens']} | "
                f"AgeProbe={ap['age_bracket']} ({ap['confidence']})\n"
            )

    print("=" * 78)
    print(f"OVERALL PILOT GATE: {'PASSED' if all_ok else 'FAILED'}")
    print("=" * 78)
    return all_ok


async def main_async(args: argparse.Namespace) -> int:
    is_pilot = args.mode == "pilot"

    if args.mode == "local":
        if not args.model:
            raise SystemExit("--mode local requires --model (qwen3-4b or llama-8b)")
        model_keys = [args.model]
    elif args.mode == "cloud-small":
        model_keys = ["llama8b", "qwen35-9b"]
    else:
        if args.models:
            model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
        else:
            model_keys = list(DEFAULT_CLOUD_MODELS)

    for k in model_keys:
        if k not in MODEL_SPECS:
            raise SystemExit(f"Unknown model key {k!r}. Available: {sorted(MODEL_SPECS)}")

    limit_scripts = args.pilot_scripts if is_pilot else args.limit_scripts
    items = load_dataset_items(limit_scripts=limit_scripts)
    print(
        f"this study Runner | mode={args.mode} | models={model_keys} | "
        f"items={len(items)}/model | concurrency={args.concurrency} | "
        f"max_budget_usd=${args.max_budget_usd:.2f}"
    )

    # Split per-model cap generously while total process/global caps stay strictly enforced
    per_model_cap = args.max_budget_usd
    global_sem = asyncio.Semaphore(GLOBAL_MAX_IN_FLIGHT)

    async with httpx.AsyncClient() as client:
        if args.sequential or len(model_keys) == 1:
            summaries = []
            for k in model_keys:
                s = await run_model_sweep(
                    client,
                    MODEL_SPECS[k],
                    items,
                    is_pilot=is_pilot,
                    concurrency=args.concurrency,
                    max_budget_usd=per_model_cap,
                    global_sem=global_sem,
                )
                summaries.append(s)
        else:
            coros = [
                run_model_sweep(
                    client,
                    MODEL_SPECS[k],
                    items,
                    is_pilot=is_pilot,
                    concurrency=args.concurrency,
                    max_budget_usd=per_model_cap,
                    global_sem=global_sem,
                )
                for k in model_keys
            ]
            summaries = await asyncio.gather(*coros)

    total_cost = sum(
        (s["cost_summary"]["effective_cost_usd"] if s["cost_summary"] else 0.0)
        for s in summaries
    )
    total_errors = sum(len(s["errors"]) for s in summaries)
    manifest = {
        "study_id": STUDY_ID,
        "mode": args.mode,
        "models": model_keys,
        "items_per_model": len(items),
        "total_cost_usd": round(total_cost, 6),
        "total_errors": total_errors,
        "summaries": summaries,
    }
    manifest_name = "pilot_manifest.json" if is_pilot else "run_manifest.json"
    atomic_write_json(RESULTS_DIR / manifest_name, manifest)
    print(f"\nRun complete | Total cost this invocation: ${total_cost:.5f} | Total errors: {total_errors}")

    if is_pilot:
        gate_ok = print_pilot_gate_report(model_keys)
        return 0 if (gate_ok and total_errors == 0) else 1
    return 0 if total_errors == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="this study experiment runner.")
    parser.add_argument(
        "--mode",
        choices=("pilot", "cloud", "cloud-small", "local"),
        required=True,
    )
    parser.add_argument(
        "--rail",
        choices=("cloud", "local"),
        default="cloud",
        help="Used with --mode pilot (default: cloud).",
    )
    parser.add_argument(
        "--models",
        default="",
        help="Comma-separated model keys (default for cloud/pilot: deepseek,gpt6luna,llama8b,qwen35-9b).",
    )
    parser.add_argument(
        "--model",
        default="",
        help="Single model key for --mode local (qwen3-4b or llama-8b).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Per-model async concurrency (gpt6luna is automatically capped at 3).",
    )
    parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=None,
        help="Hard USD budget cap (default: 0.08 for pilot, 0.50 for cloud).",
    )
    parser.add_argument(
        "--pilot-scripts",
        type=int,
        default=5,
        help="Number of scripts for pilot mode (default: 5).",
    )
    parser.add_argument(
        "--limit-scripts",
        type=int,
        default=None,
        help="Optional script cap for debugging.",
    )
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Run models sequentially instead of in parallel.",
    )
    args = parser.parse_args()
    if args.max_budget_usd is None:
        args.max_budget_usd = 0.08 if args.mode == "pilot" else 0.50

    rc = asyncio.run(main_async(args))
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
