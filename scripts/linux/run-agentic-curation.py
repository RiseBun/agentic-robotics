#!/usr/bin/env python3
"""Autonomous LLM Curator Agent for multi-round closed-loop Agentic Data Curation (P1).

Reads ONLY non-privileged telemetry (student rollout failure taxonomy, stall coordinates, raw trajectory
proprioceptive stats, and prior curation round history), calls the local VLM/LLM server (Qwen3.8-27B-FP8)
to diagnose root causes and synthesize a concrete curation_policy.json, then runs build -> train -> eval.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path


def _detect_model(base_url: str, explicit_model: str | None) -> str:
    if explicit_model:
        return explicit_model
    url = base_url.rstrip('/') + '/models'
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            models = data.get('data') or []
            if models:
                return str(models[0]['id'])
    except Exception as exc:
        print(f"[Curator] Warning: could not query {url}: {exc}", file=sys.stderr)
    return 'Qwen/Qwen3.8-27B-FP8'


def _extract_json_block(text: str) -> dict:
    cleaned = re.sub(r'<think>.*?</think>', '', text, flags=re.S).strip()
    m = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', cleaned, flags=re.S)
    if m:
        return json.loads(m.group(1))
    start = cleaned.find('{')
    end = cleaned.rfind('}')
    if start != -1 and end > start:
        return json.loads(cleaned[start:end + 1])
    raise ValueError(f"Could not extract JSON from LLM output:\n{text[:800]}")


def _call_curator_llm(
    base_url: str,
    model: str,
    diag: dict,
    manifest: dict,
    prior_rounds: list[dict],
    fixed_arch: str | None,
    fixed_epochs: int | None,
) -> dict:
    safe_raw_pool = [
        {k: v for k, v in row.items() if 'offline' not in k and 'sr_audit' not in k}
        for row in manifest.get('raw_pool_telemetry', [])
    ]
    safe_demos = [
        {k: v for k, v in row.items() if 'offline' not in k and 'sr_audit' not in k}
        for row in manifest.get('demos', [])
    ]

    safe_diag = {
        'arch': diag.get('arch'),
        'num_training_demos': diag.get('num_training_demos'),
        'suite': diag.get('suite'),
        'task_id': diag.get('task_id'),
        'language': diag.get('language'),
        'max_steps': diag.get('max_steps', 420),
        'episodes': diag.get('episodes'),
        'success_count': diag.get('success_count'),
        'success_rate': diag.get('success_rate'),
        'seen_success_rate': diag.get('seen_success_rate'),
        'unseen_success_rate': diag.get('unseen_success_rate'),
        'avg_steps': diag.get('avg_steps'),
        'avg_stalled_steps': diag.get('avg_stalled_steps'),
        'avg_wall_sec': diag.get('avg_wall_sec'),
        'failure_taxonomy': diag.get('failure_taxonomy'),
        'per_seed': diag.get('per_seed'),
    }

    system_prompt = (
        "You are an expert Robot Learning & Agentic Data Curation Engineer.\n"
        "You iteratively improve a vision-conditioned imitation student policy (ACT or Diffusion Policy) by inspecting "
        "ONLY non-privileged proprioceptive rollout diagnostics, raw trajectory telemetry, and prior curation round history.\n\n"
        "Critical Robotics Control & Data Curation Physics:\n"
        "1. Retry-polluted / multi-attempt demonstrations (`grip_flip_count > 2` for single pick-and-place, or length "
        "outliers `raw_steps > 1.25 * median`) inject multi-modal hesitation and should be removed with `max_grip_flips` "
        "and/or `max_length_ratio`.\n"
        "2. Dead-stop settle attractors: when raw demos pause motionless (`max |dq| < 0.0015 rad`) at pre-grasp or "
        "pre-place waypoints, BC/ACT policies learn a stationary fixed-point attractor (`a ≈ q`) and stall hovering over "
        "the target (`carried_without_releasing`). Surgically removing ONLY true dead-stop settle frames with "
        "`min_joint_delta` in `0.001..0.002` (NEVER >= 0.004, because normal 20Hz motion is only ~0.007 rad/tick!) "
        "eliminates fixed-point stalls while preserving smooth dynamics.\n"
        "3. Control-frequency preservation: `temporal_stride` MUST stay `1` for 20Hz joint-position PD tracking unless "
        "explicitly proven safe — `temporal_stride=2` breaks 20Hz PD step scaling and causes mid-transit covariate shift.\n"
        "4. Optimizer step budget: when curation reduces total samples (e.g. from 3377 to ~2100), increase `epochs` "
        "(e.g. 110–130) so total gradient updates remain >= baseline (~4000 updates).\n"
        "5. Learn explicitly from `prior_rounds`: if a prior round regressed SR (e.g., due to aggressive striding or "
        "over-pruning), diagnose why and revert the harmful knob while keeping beneficial filters.\n\n"
        "Return ONLY valid JSON with exact top-level keys:\n"
        "{\n"
        "  \"root_cause_diagnosis\": \"concise 2-4 sentence technical diagnosis citing exact metrics & prior round lessons\",\n"
        "  \"evidence_cited\": [\"bullet 1\", \"bullet 2\"],\n"
        "  \"curation_policy\": {\n"
        "    \"max_grip_flips\": <int or null>,\n"
        "    \"max_length_ratio\": <float or null>,\n"
        "    \"min_joint_delta\": <float in 0.0..0.003>,\n"
        "    \"grip_guard_before\": <int in 4..10>,\n"
        "    \"grip_guard_after\": <int in 8..16>,\n"
        "    \"max_tail_after_release\": <int in 15..40 or null>,\n"
        "    \"temporal_stride\": <int 1 or 2>,\n"
        "    \"exclude_seeds\": []\n"
        "  },\n"
        "  \"training_config\": {\n"
        "    \"arch\": \"act\" or \"diffusion\",\n"
        "    \"epochs\": <int 80..140>,\n"
        "    \"batch_size\": 64,\n"
        "    \"lr\": 0.0003\n"
        "  },\n"
        "  \"expected_effect\": \"1-2 sentences explaining expected trajectory quality & SR improvement\"\n"
        "}"
    )

    user_payload = {
        'baseline_or_latest_diagnosis': safe_diag,
        'prior_rounds_history': prior_rounds,
        'dataset_manifest': {
            'num_demos': manifest.get('num_demos'),
            'total_steps': manifest.get('total_steps'),
            'avg_steps_per_demo': manifest.get('avg_steps_per_demo'),
            'raw_median_steps': manifest.get('raw_median_steps'),
            'previous_policy': manifest.get('curation_policy'),
            'raw_pool_telemetry': safe_raw_pool,
            'kept_demos': safe_demos,
        },
        'constraints': {
            'fixed_arch': fixed_arch,
            'fixed_epochs': fixed_epochs,
            'note': 'Respect fixed_arch and fixed_epochs if non-null.',
        },
    }

    body = json.dumps({
        'model': model,
        'temperature': 0.1,
        'max_tokens': 2048,
        'chat_template_kwargs': {'enable_thinking': False},
        'messages': [
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': json.dumps(user_payload, indent=2)},
        ],
    }).encode('utf-8')

    req = urllib.request.Request(
        base_url.rstrip('/') + '/chat/completions',
        data=body,
        headers={'Content-Type': 'application/json', 'Authorization': f"Bearer {os.environ.get('OPENAI_API_KEY', 'local')}"},
        method='POST',
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        resp_json = json.loads(resp.read().decode('utf-8'))
    msg = resp_json['choices'][0]['message']
    content = msg.get('content') or msg.get('reasoning_content') or ''
    decision = _extract_json_block(content)

    pol = decision.setdefault('curation_policy', {})
    pol['min_joint_delta'] = float(max(0.0, min(0.015, float(pol.get('min_joint_delta') or 0.0))))
    pol['grip_guard_before'] = int(max(4, min(12, int(pol.get('grip_guard_before') or 6))))
    pol['grip_guard_after'] = int(max(8, min(18, int(pol.get('grip_guard_after') or 12))))
    pol['temporal_stride'] = int(max(1, min(2, int(pol.get('temporal_stride') or 1))))
    if pol.get('max_tail_after_release') is not None:
        pol['max_tail_after_release'] = int(max(10, min(60, int(pol['max_tail_after_release']))))
    if pol.get('max_grip_flips') is not None:
        pol['max_grip_flips'] = int(max(2, int(pol['max_grip_flips'])))
    if pol.get('max_length_ratio') is not None:
        pol['max_length_ratio'] = float(max(1.10, min(2.0, float(pol['max_length_ratio']))))
    pol.setdefault('exclude_seeds', [])

    tcfg = decision.setdefault('training_config', {})
    tcfg['arch'] = fixed_arch or (tcfg.get('arch') if tcfg.get('arch') in ('act', 'diffusion') else 'act')
    tcfg['epochs'] = int(fixed_epochs or max(40, min(160, int(tcfg.get('epochs') or 100))))
    tcfg['batch_size'] = int(tcfg.get('batch_size') or 64)
    tcfg['lr'] = float(tcfg.get('lr') or 3e-4)

    decision['_llm_meta'] = {
        'model': model,
        'usage': resp_json.get('usage'),
    }
    return decision


def _run_cmd(cmd: list[str], label: str):
    print(f"\n[Agentic Curation] >>> {label}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{label} failed with exit code {proc.returncode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True, help='Raw RUA v3 run directories (arm_verified_v3)')
    ap.add_argument('--work-dir', required=True, help='Directory holding round artifacts')
    ap.add_argument('--round-tag', default='r1', help='Tag for this curated round (e.g. r1, r2)')
    ap.add_argument('--prev-diagnosis', required=True, help='Baseline or previous round diagnosis JSON')
    ap.add_argument('--prev-manifest', required=True, help='Previous round manifest JSON')
    ap.add_argument('--prior-summaries', nargs='*', default=[], help='Optional prior curation_round_summary_*.json files')
    ap.add_argument('--suite', default='libero_spatial')
    ap.add_argument('--task-id', type=int, default=2)
    ap.add_argument('--eval-seeds', default='1,2,3,4,5,6,7,8,9,10,11,12')
    ap.add_argument('--max-steps', type=int, default=420)
    ap.add_argument('--exec-horizon', type=int, default=8)
    ap.add_argument('--temporal-ensemble', action='store_true')
    ap.add_argument('--fixed-arch', choices=['act', 'diffusion'], default=None)
    ap.add_argument('--fixed-epochs', type=int, default=None)
    ap.add_argument('--llm-base-url', default='http://127.0.0.1:8000/v1')
    ap.add_argument('--llm-model', default=None)
    ap.add_argument('--policy-override', default=None)
    args = ap.parse_args()

    scripts_dir = Path(__file__).resolve().parent
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    prev_diag = json.loads(Path(args.prev_diagnosis).read_text(encoding='utf-8'))
    prev_manifest = json.loads(Path(args.prev_manifest).read_text(encoding='utf-8'))
    prior_rounds = [json.loads(Path(p).read_text(encoding='utf-8')) for p in args.prior_summaries if Path(p).exists()]

    if 'raw_pool_telemetry' not in prev_manifest:
        probe_h5 = work_dir / f'_probe_raw_{args.round_tag}.h5'
        _run_cmd([py, str(scripts_dir / 'build-curation-dataset.py'), '--runs', *args.runs, '--out', str(probe_h5)], 'Telemetry probe')
        probe_manifest = json.loads(probe_h5.with_suffix('.manifest.json').read_text(encoding='utf-8'))
        prev_manifest['raw_pool_telemetry'] = probe_manifest.get('raw_pool_telemetry', [])
        prev_manifest['raw_median_steps'] = probe_manifest.get('raw_median_steps')
        probe_h5.unlink(missing_ok=True)
        probe_h5.with_suffix('.manifest.json').unlink(missing_ok=True)

    if args.policy_override:
        pol = json.loads(Path(args.policy_override).read_text(encoding='utf-8'))
        decision = {
            'root_cause_diagnosis': 'Manual policy override for ablation.',
            'evidence_cited': [],
            'curation_policy': pol,
            'training_config': {
                'arch': args.fixed_arch or 'act',
                'epochs': args.fixed_epochs or 120,
                'batch_size': 64,
                'lr': 3e-4,
            },
            'expected_effect': 'Policy override run.',
        }
    else:
        model = _detect_model(args.llm_base_url, args.llm_model)
        print(f"[Agentic Curation] Consulting Curator Agent ({model}) with {len(prior_rounds)} prior round(s) ...", flush=True)
        decision = _call_curator_llm(
            args.llm_base_url, model, prev_diag, prev_manifest, prior_rounds, args.fixed_arch, args.fixed_epochs
        )

    decision_path = work_dir / f'curation_decision_{args.round_tag}.json'
    policy_path = work_dir / f'curation_policy_{args.round_tag}.json'
    decision_path.write_text(json.dumps(decision, indent=2), encoding='utf-8')
    policy_path.write_text(json.dumps(decision['curation_policy'], indent=2), encoding='utf-8')

    print("\n=== CURATOR AGENT DECISION ===")
    print("Diagnosis:", decision.get('root_cause_diagnosis'))
    print("Policy:   ", json.dumps(decision['curation_policy']))
    print("Training: ", json.dumps(decision['training_config']))

    h5_out = work_dir / f'curated_{args.round_tag}.h5'
    _run_cmd(
        [py, str(scripts_dir / 'build-curation-dataset.py'), '--runs', *args.runs, '--policy', str(policy_path), '--out', str(h5_out)],
        f'Build curated dataset ({args.round_tag})',
    )
    cur_manifest = json.loads(h5_out.with_suffix('.manifest.json').read_text(encoding='utf-8'))
    train_seeds_csv = ','.join(str(s) for s in cur_manifest.get('train_seeds', []))

    tcfg = decision['training_config']
    ckpt_out = work_dir / f"{tcfg['arch']}_{args.round_tag}.pt"
    _run_cmd(
        [
            py, str(scripts_dir / 'train-student-policy.py'),
            '--dataset', str(h5_out),
            '--out', str(ckpt_out),
            '--arch', str(tcfg['arch']),
            '--epochs', str(tcfg['epochs']),
            '--batch-size', str(tcfg['batch_size']),
            '--lr', str(tcfg['lr']),
        ],
        f"Train student ({tcfg['arch']}, {args.round_tag})",
    )

    diag_out = work_dir / f'diagnosis_{args.round_tag}.json'
    eval_cmd = [
        py, str(scripts_dir / 'eval-student-policy.py'),
        '--ckpt', str(ckpt_out),
        '--suite', args.suite,
        '--task-id', str(args.task_id),
        '--seeds', args.eval_seeds,
        '--train-seeds', train_seeds_csv,
        '--max-steps', str(args.max_steps),
        '--exec-horizon', str(args.exec_horizon),
        '--out', str(diag_out),
    ]
    if args.temporal_ensemble:
        eval_cmd.append('--temporal-ensemble')
    _run_cmd(eval_cmd, f'Evaluate student ({args.round_tag})')

    cur_diag = json.loads(diag_out.read_text(encoding='utf-8'))
    summary = {
        'round_tag': args.round_tag,
        'prev_sr': prev_diag.get('success_rate'),
        'curr_sr': cur_diag.get('success_rate'),
        'sr_delta': round(float(cur_diag.get('success_rate', 0)) - float(prev_diag.get('success_rate', 0)), 4),
        'curr_seen_sr': cur_diag.get('seen_success_rate'),
        'curr_unseen_sr': cur_diag.get('unseen_success_rate'),
        'prev_num_demos': prev_manifest.get('num_demos'),
        'curr_num_demos': cur_manifest.get('num_demos'),
        'curr_rejected_count': cur_manifest.get('rejected_count'),
        'prev_avg_steps_per_demo': prev_manifest.get('avg_steps_per_demo'),
        'curr_avg_steps_per_demo': cur_manifest.get('avg_steps_per_demo'),
        'prev_avg_eval_wall_sec': prev_diag.get('avg_wall_sec'),
        'curr_avg_eval_wall_sec': cur_diag.get('avg_wall_sec'),
        'prev_taxonomy': prev_diag.get('failure_taxonomy'),
        'curr_taxonomy': cur_diag.get('failure_taxonomy'),
        'curation_policy': decision['curation_policy'],
        'training_config': tcfg,
        'root_cause_diagnosis': decision.get('root_cause_diagnosis'),
    }
    summary_path = work_dir / f'curation_round_summary_{args.round_tag}.json'
    summary_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print("\n=== AGENTIC CURATION ROUND DELTA ===")
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
