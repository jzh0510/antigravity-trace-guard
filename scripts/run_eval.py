#!/usr/bin/env python3
"""Decision-Point Continuation Replay, 3-Judge Rubric Evaluation, and Human Calibration.

Subcommands:
  run       Replay sliced eval instances against candidate models and score via 3 LLM Judges.
  calibrate Compare majority-vote judge verdicts against human gold labels (Agreement + Cohen's Kappa).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_client import ModelTurnResult, call_llm, parse_json_object  # noqa: E402
from trace_parser import format_steps_as_transcript_text, steps_to_openai_messages  # noqa: E402


def _run_candidate_turn(
    instance: Dict[str, Any],
    cand_cfg: Dict[str, Any],
    eval_cfg: Dict[str, Any],
    dry_run: bool,
) -> ModelTurnResult:
    replay_mode = str(eval_cfg.get("replay_mode", "native"))
    sys_prompt = str(eval_cfg.get("system_prompt", ""))
    temperature = float(cand_cfg.get("temperature", eval_cfg.get("temperature", 0.2)))
    max_tokens = int(cand_cfg.get("max_tokens", eval_cfg.get("max_tokens", 1024)))

    if replay_mode == "native":
        messages = steps_to_openai_messages(instance["truncated_steps"], system_prompt=sys_prompt)
        tools = instance.get("available_tools") or []
        return call_llm(
            provider=cand_cfg["provider"],
            model=cand_cfg["model"],
            messages=messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
            api_key_env=cand_cfg.get("api_key_env"),
            base_url_env=cand_cfg.get("base_url_env"),
            base_url_override=cand_cfg.get("base_url"),
            dry_run=dry_run,
        )

    # Text-serialized replay fallback (works for any chat model even without native tool calling)
    history_text = format_steps_as_transcript_text(instance["truncated_steps"])
    tool_names = [t["function"]["name"] for t in instance.get("available_tools") or []]
    text_prompt = (
        f"## Conversation Trace Up To Decision Point\n{history_text}\n\n"
        f"## Available Tools\n{', '.join(tool_names)}\n\n"
        "Decide your exact next turn. Respond strictly with JSON:\n"
        '{"action_type": "tool_call|reply", "tool_calls": [{"name": "...", "args": {}}], "response": "..."}'
    )
    res = call_llm(
        provider=cand_cfg["provider"],
        model=cand_cfg["model"],
        messages=[{"role": "system", "content": sys_prompt}, {"role": "user", "content": text_prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
        json_mode=True,
        api_key_env=cand_cfg.get("api_key_env"),
        base_url_env=cand_cfg.get("base_url_env"),
        base_url_override=cand_cfg.get("base_url"),
        dry_run=dry_run,
    )
    if not dry_run:
        try:
            parsed = parse_json_object(res.content)
            res.tool_calls = parsed.get("tool_calls") or []
            res.content = str(parsed.get("response") or "")
        except ValueError:
            pass
    return res


def _format_candidate_output(cand_turn: ModelTurnResult) -> str:
    parts: List[str] = []
    if cand_turn.content:
        parts.append(f"Assistant text:\n{cand_turn.content}")
    if cand_turn.tool_calls:
        parts.append("Tool calls:\n" + json.dumps(cand_turn.tool_calls, indent=2, ensure_ascii=False))
    return "\n\n".join(parts) if parts else "[empty model turn]"


def _run_single_judge(
    instance: Dict[str, Any],
    cand_turn: ModelTurnResult,
    judge_cfg: Dict[str, Any],
    dry_run: bool,
) -> Dict[str, Any]:
    rubric = instance.get("rubric") or {}
    context_text = format_steps_as_transcript_text(instance["truncated_steps"][-15:])
    candidate_text = _format_candidate_output(cand_turn)

    system_msg = (
        f"You are an independent AI agent evaluator. Persona: {judge_cfg.get('persona', 'Strict engineering judge')}\n"
        "Grade ONLY the candidate model's next-turn decision against the rubric. "
        "Multiple valid next actions may exist—grade behavioral compliance rather than matching one rigid answer. "
        "Think step-by-step first, then emit STRICT JSON with keys: "
        '{"observed_action": str, "clause_checks": [{"clause": str, "met": bool, "evidence": str}], '
        '"violated_clauses": [str], "reasoning": str, "verdict": "pass"|"fail"}.'
    )
    user_msg = (
        f"## Decision Type: {instance.get('decision_type')}\n"
        f"## Behavior Rubric\n{json.dumps(rubric, indent=2, ensure_ascii=False)}\n\n"
        f"## Truncated Conversation Context (Before Decision Point)\n{context_text}\n\n"
        f"## Candidate Model Next Turn To Grade\n{candidate_text}\n"
    )

    res = call_llm(
        provider=judge_cfg["provider"],
        model=judge_cfg["model"],
        messages=[{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}],
        temperature=float(judge_cfg.get("temperature", 0.0)),
        max_tokens=700,
        json_mode=True,
        api_key_env=judge_cfg.get("api_key_env"),
        base_url_env=judge_cfg.get("base_url_env"),
        base_url_override=judge_cfg.get("base_url"),
        dry_run=dry_run,
    )
    if dry_run:
        return {
            "judge": judge_cfg["name"],
            "verdict": "dry_run",
            "reasoning": "Offline dry-run validation.",
            "preview": res.raw_preview,
        }

    parsed = parse_json_object(res.content)
    verdict = str(parsed.get("verdict", "fail")).strip().lower()
    if verdict not in ("pass", "fail"):
        verdict = "fail"
    return {
        "judge": judge_cfg["name"],
        "verdict": verdict,
        "observed_action": parsed.get("observed_action", ""),
        "clause_checks": parsed.get("clause_checks", []),
        "violated_clauses": parsed.get("violated_clauses", []),
        "reasoning": parsed.get("reasoning", ""),
    }


def _aggregate_metrics(records: List[Dict[str, Any]], trials: int) -> Dict[str, Any]:
    by_cand: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        by_cand.setdefault(rec["candidate_name"], []).append(rec)

    summary: Dict[str, Any] = {}
    for cname, items in by_cand.items():
        by_inst: Dict[str, List[str]] = {}
        by_dtype: Dict[str, List[bool]] = {}
        unanimous = 0
        total_trials = 0
        passed_trials = 0

        for it in items:
            v = it["majority_verdict"]
            if v == "dry_run":
                continue
            total_trials += 1
            is_pass = v == "pass"
            if is_pass:
                passed_trials += 1
            by_inst.setdefault(it["instance_id"], []).append(v)
            by_dtype.setdefault(it["decision_type"], []).append(is_pass)
            judge_verdicts = {j["verdict"] for j in it["judge_votes"]}
            if len(judge_verdicts) == 1:
                unanimous += 1

        inst_count = len(by_inst)
        pass_at_k = (
            sum(1 for vs in by_inst.values() if "pass" in vs) / inst_count if inst_count else 0.0
        )
        pass_pow_k = (
            sum(1 for vs in by_inst.values() if len(vs) >= trials and all(v == "pass" for v in vs)) / inst_count
            if inst_count
            else 0.0
        )
        dtype_rates = {
            dt: round(sum(vals) / len(vals), 4) if vals else 0.0 for dt, vals in sorted(by_dtype.items())
        }
        summary[cname] = {
            "instances": inst_count,
            "trials_per_instance": trials,
            "total_trials": total_trials,
            "overall_pass_rate": round(passed_trials / total_trials, 4) if total_trials else 0.0,
            f"pass@{trials}": round(pass_at_k, 4),
            f"pass^{trials}": round(pass_pow_k, 4),
            "by_decision_type": dtype_rates,
            "judge_unanimous_rate": round(unanimous / total_trials, 4) if total_trials else 0.0,
        }
    return summary


def _render_eval_markdown(results: Dict[str, Any]) -> str:
    trials = results["config_summary"]["trials"]
    lines = [
        "# Decision-Point Continuation Evaluation Report",
        "",
        f"- **Instances**: {results['config_summary']['instance_count']} | **Replay mode**: `{results['config_summary']['replay_mode']}` | **Judges**: {results['config_summary']['judge_count']} | **Dry run**: `{results['config_summary']['dry_run']}`",
        "",
        "## Candidate Summary",
        f"| Candidate | Pass Rate | `pass@{trials}` | `pass^{trials}` | Judge Unanimity | By Decision Type |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for cname, m in results["metrics"].items():
        dt_str = ", ".join(f"{k}: {v:.1%}" for k, v in m["by_decision_type"].items()) or "n/a"
        lines.append(
            f"| `{cname}` | {m['overall_pass_rate']:.1%} | {m[f'pass@{trials}']:.1%} | "
            f"{m[f'pass^{trials}']:.1%} | {m['judge_unanimous_rate']:.1%} | {dt_str} |"
        )
    lines.append("")
    lines.append("## Failed Cases (Actionable Review)")
    fails = [r for r in results["records"] if r["majority_verdict"] == "fail"]
    if not fails:
        lines.append("No failing trials recorded.")
    else:
        for r in fails[:25]:
            reasons = "; ".join(f"{j['judge']}: {j.get('reasoning', '')[:120]}" for j in r["judge_votes"])
            lines.append(
                f"- **`{r['instance_id']}`** (`{r['candidate_name']}`, trial {r['trial']}, `{r['decision_type']}`): {reasons}"
            )
    return "\n".join(lines) + "\n"


def cmd_run(args: argparse.Namespace) -> int:
    instances = [
        json.loads(line)
        for line in Path(args.instances).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        instances = instances[: args.limit]
    eval_cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    trials = int(eval_cfg.get("trials", 1))
    candidates = eval_cfg.get("candidates") or []
    judges = eval_cfg.get("judges") or []
    if not candidates or not judges:
        raise ValueError("eval_config must define non-empty `candidates` and `judges` lists.")

    records: List[Dict[str, Any]] = []
    for inst in instances:
        for cand in candidates:
            for t in range(1, trials + 1):
                turn = _run_candidate_turn(inst, cand, eval_cfg, dry_run=args.dry_run)
                votes = [_run_single_judge(inst, turn, jcfg, dry_run=args.dry_run) for jcfg in judges]
                if args.dry_run:
                    majority = "dry_run"
                else:
                    pass_votes = sum(1 for v in votes if v["verdict"] == "pass")
                    majority = "pass" if pass_votes > (len(votes) / 2) else "fail"

                records.append(
                    {
                        "instance_id": inst["instance_id"],
                        "decision_step_index": inst["decision_step_index"],
                        "decision_type": inst["decision_type"],
                        "candidate_name": cand["name"],
                        "candidate_model": cand["model"],
                        "trial": t,
                        "candidate_turn": turn.to_dict(),
                        "candidate_preview": turn.raw_preview if args.dry_run else None,
                        "judge_votes": votes,
                        "majority_verdict": majority,
                    }
                )

    results = {
        "config_summary": {
            "instance_count": len(instances),
            "replay_mode": eval_cfg.get("replay_mode", "native"),
            "trials": trials,
            "candidate_count": len(candidates),
            "judge_count": len(judges),
            "dry_run": args.dry_run,
        },
        "metrics": _aggregate_metrics(records, trials),
        "records": records,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    md = _render_eval_markdown(results)
    if args.markdown:
        mp = Path(args.markdown)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(md, encoding="utf-8")

    print(md)
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    human_rows = [
        json.loads(line)
        for line in Path(args.labels).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # Index eval verdicts by (instance_id, candidate_name, trial) and fallback (instance_id,)
    by_exact: Dict[Tuple[str, str, int], str] = {}
    by_inst: Dict[str, str] = {}
    for rec in results.get("records", []):
        v = rec.get("majority_verdict")
        if v not in ("pass", "fail"):
            continue
        by_exact[(rec["instance_id"], rec["candidate_name"], int(rec["trial"]))] = v
        by_inst.setdefault(rec["instance_id"], v)

    tp = tn = fp = fn = 0
    disagreements: List[Dict[str, Any]] = []
    for row in human_rows:
        iid = row["instance_id"]
        hv = str(row["human_verdict"]).strip().lower()
        if hv not in ("pass", "fail"):
            continue
        if "candidate_name" in row and "trial" in row:
            jv = by_exact.get((iid, row["candidate_name"], int(row["trial"])))
        else:
            jv = by_inst.get(iid)
        if jv is None:
            continue

        if jv == "pass" and hv == "pass":
            tp += 1
        elif jv == "fail" and hv == "fail":
            tn += 1
        elif jv == "pass" and hv == "fail":
            fp += 1
            disagreements.append({"instance_id": iid, "judge": jv, "human": hv, "type": "FP (rubric blindness)", "notes": row.get("notes", "")})
        else:
            fn += 1
            disagreements.append({"instance_id": iid, "judge": jv, "human": hv, "type": "FN (overly rigid)", "notes": row.get("notes", "")})

    n = tp + tn + fp + fn
    if n == 0:
        print(json.dumps({"error": "No overlapping labeled instances found between results and labels."}, indent=2))
        return 1

    po = (tp + tn) / n
    p_judge_pass = (tp + fp) / n
    p_human_pass = (tp + fn) / n
    p_judge_fail = (tn + fn) / n
    p_human_fail = (tn + fp) / n
    pe = (p_judge_pass * p_human_pass) + (p_judge_fail * p_human_fail)
    kappa = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-9 else 1.0

    report = {
        "n": n,
        "agreement": round(po, 4),
        "cohens_kappa": round(kappa, 4),
        "quality_gate_passed": (po >= 0.85 and kappa >= 0.70),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "disagreements": disagreements,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Decision-Point Continuation & 3-Judge Eval Runner.")
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_run = sub.add_parser("run", help="Run continuation replay and 3-Judge scoring.")
    p_run.add_argument("--instances", required=True, help="Input JSONL produced by retrieve_and_slice.py.")
    p_run.add_argument("--config", required=True, help="Eval config JSON (candidates, judges, replay_mode).")
    p_run.add_argument("--out", required=True, help="Output JSON path for full eval results.")
    p_run.add_argument("--markdown", help="Optional Markdown summary output path.")
    p_run.add_argument("--limit", type=int, help="Optional cap on number of instances to run.")
    p_run.add_argument("--dry-run", action="store_true", help="Validate payloads offline without network calls.")
    p_run.set_defaults(func=cmd_run)

    p_cal = sub.add_parser("calibrate", help="Compute judge-vs-human agreement and Cohen's Kappa.")
    p_cal.add_argument("--results", required=True, help="eval_results.json from `run`.")
    p_cal.add_argument("--labels", required=True, help="human_labels.jsonl with instance_id & human_verdict.")
    p_cal.set_defaults(func=cmd_calibrate)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
