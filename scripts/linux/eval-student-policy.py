#!/usr/bin/env python3
"""Closed-loop 20Hz LIBERO evaluator & structured failure diagnostician for Agentic Data Curation (P1)."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from student_policy import build_student_policy


def _ensure_libero_config():
    cfg_dir = Path.home() / '.libero'
    cfg_dir.mkdir(exist_ok=True)
    cfg_file = cfg_dir / 'config.yaml'
    if not cfg_file.exists():
        repo_root = Path(__file__).resolve().parents[2]
        libero_root = repo_root / 'third_party' / 'libero-pro' / 'libero' / 'libero'
        cfg_file.write_text(
            f"benchmark_root: {libero_root}\n"
            f"bddl_files: {libero_root / 'bddl_files'}\n"
            f"init_states: {libero_root / 'init_files'}\n"
            f"datasets: {libero_root.parent / 'datasets'}\n"
            f"assets: {libero_root / 'assets'}\n",
            encoding='utf-8',
        )


def classify_failure_phase(trace_stats):
    """Heuristic phase-level failure taxonomy strictly from rollout proprioception (no privileged object pose)."""
    if trace_stats['success']:
        return 'success'
    if trace_stats['min_tcp_z'] > 0.14:
        return 'never_descended_to_workspace'
    if not trace_stats['ever_closed_gripper']:
        return 'approached_without_closing_gripper'
    if not trace_stats['lifted_after_close']:
        return 'missed_grasp_or_stalled_low'
    if not trace_stats['ever_reopened_after_lift']:
        return 'carried_without_releasing'
    return 'released_off_target_or_dropped'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True, help='Trained student checkpoint (.pt)')
    ap.add_argument('--suite', default='libero_spatial')
    ap.add_argument('--task-id', type=int, default=0)
    ap.add_argument('--seeds', default='1,2,3,4,5,6,7,8,9,10')
    ap.add_argument('--max-steps', type=int, default=420)
    ap.add_argument('--exec-horizon', type=int, default=8, help='Steps executed per predicted chunk')
    ap.add_argument('--img-size', type=int, default=128)
    ap.add_argument('--out', required=True, help='Output student_diagnosis.json path')
    args = ap.parse_args()

    _ensure_libero_config()
    from cap_harness.contracts import ArmCommand, RobotAction
    from cap_harness.libero.adapter import LiberoAdapter

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = build_student_policy(
        ckpt['arch'], state_dim=ckpt['state_dim'], action_dim=ckpt['action_dim'], horizon=ckpt['horizon']
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    state_mean = ckpt['state_mean'].astype(np.float32)
    state_std = ckpt['state_std'].astype(np.float32)
    act_min = ckpt['act_min'].astype(np.float32)
    act_span = ckpt['act_span'].astype(np.float32)

    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    ad = LiberoAdapter(camera_height=240, camera_width=320, horizon=args.max_steps + 50, init_mode='saved')
    task_ref = f'{args.suite}:{args.task_id}'

    rows = []
    phase_counts = {}
    for seed in seeds:
        t0 = time.time()
        obs = ad.reset(task_ref, seed=seed)
        lang = ad.task_metadata.language
        min_z = 9.0
        ever_closed = False
        lifted_after_close = False
        ever_reopened = False
        closed_tcp_xy = None
        reopen_tcp_xy = None
        success = False
        steps_taken = 0

        chunk = None
        chunk_idx = 0
        for step in range(args.max_steps):
            st = obs.robot_state
            qpos = np.asarray(st.joint_positions['primary'], dtype=np.float32)
            grip = float(st.gripper_positions['primary'])
            tcp = np.asarray(st.end_effector_poses['primary'].position, dtype=np.float32)
            min_z = min(min_z, float(tcp[2]))

            if chunk is None or chunk_idx >= args.exec_horizon:
                ov = np.asarray(Image.fromarray(obs.cameras['agentview'].rgb).resize((args.img_size, args.img_size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                wr = np.asarray(Image.fromarray(obs.cameras['robot0_eye_in_hand'].rgb).resize((args.img_size, args.img_size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                state_vec = np.concatenate([qpos, [grip], tcp]).astype(np.float32)
                state_norm = (state_vec - state_mean) / state_std
                ov_t = torch.from_numpy(ov).permute(2, 0, 1).unsqueeze(0).to(device)
                wr_t = torch.from_numpy(wr).permute(2, 0, 1).unsqueeze(0).to(device)
                st_t = torch.from_numpy(state_norm).unsqueeze(0).to(device)
                pred_norm = model.predict_chunk(ov_t, wr_t, st_t)[0].cpu().numpy()
                chunk = (pred_norm + 1.0) * 0.5 * act_span + act_min
                chunk_idx = 0

            act = chunk[chunk_idx]
            chunk_idx += 1
            q_tgt = act[:7].astype(np.float64)
            g_cmd = 1.0 if float(act[7]) > 0.5 else 0.0

            if g_cmd < 0.5 and not ever_closed:
                ever_closed = True
                closed_tcp_xy = [round(float(tcp[0]), 3), round(float(tcp[1]), 3)]
            if ever_closed and float(tcp[2]) > 0.14:
                lifted_after_close = True
            if lifted_after_close and g_cmd > 0.5 and not ever_reopened:
                ever_reopened = True
                reopen_tcp_xy = [round(float(tcp[0]), 3), round(float(tcp[1]), 3)]

            res = ad.step(RobotAction(arms={'primary': ArmCommand(
                mode='joint_position', target=q_tgt, gripper_position=g_cmd, embodiment='libero'
            )}))
            obs = res.observation
            steps_taken = step + 1
            if ad.check_success():
                success = True
                break

        wall_s = round(time.time() - t0, 2)
        stats = dict(
            seed=seed, success=success, steps=steps_taken, wall_sec=wall_s,
            min_tcp_z=round(min_z, 4), ever_closed_gripper=ever_closed,
            lifted_after_close=lifted_after_close, ever_reopened_after_lift=ever_reopened,
            first_close_tcp_xy=closed_tcp_xy, first_release_tcp_xy=reopen_tcp_xy,
        )
        phase = classify_failure_phase(stats)
        stats['diagnosis_phase'] = phase
        phase_counts[phase] = phase_counts.get(phase, 0) + 1
        rows.append(stats)
        print(f"  {task_ref} seed={seed:2d} | SR={str(success):5s} | steps={steps_taken:3d} | wall={wall_s:4.2f}s | phase={phase}")

    ad.close()
    n = len(rows)
    sr = sum(1 for r in rows if r['success']) / max(1, n)
    report = dict(
        ckpt=str(args.ckpt),
        arch=ckpt['arch'],
        num_training_demos=ckpt.get('num_demos'),
        suite=args.suite,
        task_id=args.task_id,
        language=lang,
        episodes=n,
        success_count=sum(1 for r in rows if r['success']),
        success_rate=round(sr, 4),
        avg_wall_sec=round(sum(r['wall_sec'] for r in rows) / max(1, n), 2),
        avg_steps=round(sum(r['steps'] for r in rows) / max(1, n), 1),
        failure_taxonomy=phase_counts,
        per_seed=rows,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f"\n[Eval Student] {task_ref} | SR={report['success_count']}/{n} ({sr*100:.1f}%) | avg_wall={report['avg_wall_sec']}s | taxonomy={phase_counts}")


if __name__ == '__main__':
    main()
