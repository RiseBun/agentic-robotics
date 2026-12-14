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
    ap.add_argument('--v2s-scene', default=None, help='Optional Video2Sim scene_spec.json path')
    ap.add_argument('--seeds', default='1,2,3,4,5,6,7,8,9,10')
    ap.add_argument('--train-seeds', default='', help='Optional comma-separated training seeds for seen/unseen split')
    ap.add_argument('--max-steps', type=int, default=420)
    ap.add_argument('--exec-horizon', type=int, default=8, help='Steps executed per predicted chunk (when not ensembling)')
    ap.add_argument('--temporal-ensemble', action='store_true', help='Enable ACT exponential temporal ensembling')
    ap.add_argument('--ensemble-k', type=float, default=0.05, help='Temporal ensembling decay factor k')
    ap.add_argument('--img-size', type=int, default=128)
    ap.add_argument('--out', required=True, help='Output student_diagnosis.json path')
    args = ap.parse_args()

    _ensure_libero_config()
    from cap_harness.contracts import ArmCommand, RobotAction
    from cap_harness.libero.adapter import LiberoAdapter

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    horizon = int(ckpt['horizon'])
    model = build_student_policy(
        ckpt['arch'], state_dim=ckpt['state_dim'], action_dim=ckpt['action_dim'], horizon=horizon
    ).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    state_mean = ckpt['state_mean'].astype(np.float32)
    state_std = ckpt['state_std'].astype(np.float32)
    act_min = ckpt['act_min'].astype(np.float32)
    act_span = ckpt['act_span'].astype(np.float32)

    seeds = [int(s.strip()) for s in args.seeds.split(',') if s.strip()]
    train_seed_set = set(int(s.strip()) for s in args.train_seeds.split(',') if s.strip())
    if args.v2s_scene:
        repo_root = Path(__file__).resolve().parents[2]
        cap_rt = str(repo_root / 'cap-runtime')
        if cap_rt not in sys.path:
            sys.path.insert(0, cap_rt)
        from agentic_cap.video2sim_env import make_video2sim_adapter
        cam_h, cam_w = (256, 256) if args.suite == 'scene_factory' else (240, 320)
        ad = make_video2sim_adapter(args.v2s_scene, camera_height=cam_h, camera_width=cam_w, horizon=args.max_steps + 50)
        task_ref = f'video2sim:{Path(args.v2s_scene).parent.name}'
        if args.suite == 'scene_factory':
            if seeds != [ad.registry.spec['seed']]:
                raise ValueError("evaluate each factory manifest at its own seed")
            task_ref = "scene_factory:0"
    else:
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
        stable_steps = 0
        steps_taken = 0
        stalled_steps = 0
        prev_tcp = None
        prev_g_cmd = 1.0
        eval_grip_flips = 0
        final_tcp = None

        chunk = None
        chunk_idx = 0
        # Buffer for optional temporal ensembling: list of (start_step, chunk)
        history_chunks = []

        for step in range(args.max_steps):
            st = obs.robot_state
            qpos = np.asarray(st.joint_positions['primary'], dtype=np.float32)
            grip = float(st.gripper_positions['primary'])
            tcp = np.asarray(st.end_effector_poses['primary'].position, dtype=np.float32)
            final_tcp = tcp
            min_z = min(min_z, float(tcp[2]))
            if prev_tcp is not None and float(np.linalg.norm(tcp - prev_tcp)) < 0.001:
                stalled_steps += 1
            prev_tcp = tcp.copy()

            if args.temporal_ensemble:
                ov = np.asarray(Image.fromarray(obs.cameras['agentview'].rgb).resize((args.img_size, args.img_size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                wr = np.asarray(Image.fromarray(obs.cameras['robot0_eye_in_hand'].rgb).resize((args.img_size, args.img_size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                state_vec = np.concatenate([qpos, [grip], tcp]).astype(np.float32)
                state_norm = (state_vec - state_mean) / state_std
                ov_t = torch.from_numpy(ov).permute(2, 0, 1).unsqueeze(0).to(device)
                wr_t = torch.from_numpy(wr).permute(2, 0, 1).unsqueeze(0).to(device)
                st_t = torch.from_numpy(state_norm).unsqueeze(0).to(device)
                pred_norm = model.predict_chunk(ov_t, wr_t, st_t)[0].cpu().numpy()
                pred_chunk = (pred_norm + 1.0) * 0.5 * act_span + act_min
                history_chunks.append((step, pred_chunk))
                # Prune expired chunks
                history_chunks = [(s0, ch) for (s0, ch) in history_chunks if step - s0 < horizon]
                preds = np.stack([ch[step - s0] for (s0, ch) in history_chunks], axis=0)
                ages = np.asarray([step - s0 for (s0, _) in history_chunks], dtype=np.float32)
                w = np.exp(-args.ensemble_k * ages)
                w = w / w.sum()
                act = (preds * w[:, None]).sum(axis=0)
            else:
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
            if abs(g_cmd - prev_g_cmd) > 0.5:
                eval_grip_flips += 1
            prev_g_cmd = g_cmd

            if g_cmd < 0.5 and not ever_closed:
                ever_closed = True
                closed_tcp_xy = [round(float(tcp[0]), 3), round(float(tcp[1]), 3)]
            if ever_closed and float(tcp[2]) > (min_z + 0.07):
                lifted_after_close = True
            if lifted_after_close and g_cmd > 0.5 and not ever_reopened:
                ever_reopened = True
                reopen_tcp_xy = [round(float(tcp[0]), 3), round(float(tcp[1]), 3)]

            res = ad.step(RobotAction(arms={'primary': ArmCommand(
                mode='joint_position', target=q_tgt, gripper_position=g_cmd, embodiment='libero'
            )}))
            obs = res.observation
            steps_taken = step + 1
            stable_steps = stable_steps + 1 if ad.check_success() else 0
            if stable_steps >= (10 if args.suite == 'scene_factory' else 1):
                success = True
                break

        wall_s = round(time.time() - t0, 2)
        stats = dict(
            seed=seed,
            seen_in_train=(seed in train_seed_set) if train_seed_set else None,
            success=success,
            steps=steps_taken,
            wall_sec=wall_s,
            stalled_steps=stalled_steps,
            eval_grip_flips=eval_grip_flips,
            min_tcp_z=round(min_z, 4),
            final_tcp_xyz=[round(float(x), 3) for x in final_tcp] if final_tcp is not None else None,
            ever_closed_gripper=ever_closed,
            lifted_after_close=lifted_after_close,
            ever_reopened_after_lift=ever_reopened,
            first_close_tcp_xy=closed_tcp_xy,
            first_release_tcp_xy=reopen_tcp_xy,
        )
        phase = classify_failure_phase(stats)
        stats['diagnosis_phase'] = phase
        phase_counts[phase] = phase_counts.get(phase, 0) + 1
        rows.append(stats)
        tag = ''
        if train_seed_set:
            tag = ' [seen]  ' if seed in train_seed_set else ' [unseen]'
        print(f"  {task_ref} seed={seed:2d}{tag} | SR={str(success):5s} | steps={steps_taken:3d} | stall={stalled_steps:3d} | wall={wall_s:4.2f}s | phase={phase}")

    ad.close()
    n = len(rows)
    sr = sum(1 for r in rows if r['success']) / max(1, n)
    seen_rows = [r for r in rows if r['seen_in_train'] is True]
    unseen_rows = [r for r in rows if r['seen_in_train'] is False]
    report = dict(
        ckpt=str(args.ckpt),
        arch=ckpt['arch'],
        num_training_demos=ckpt.get('num_demos'),
        suite=args.suite,
        task_id=args.task_id,
        language=lang,
        max_steps=args.max_steps,
        exec_horizon=args.exec_horizon,
        temporal_ensemble=bool(args.temporal_ensemble),
        episodes=n,
        success_count=sum(1 for r in rows if r['success']),
        success_rate=round(sr, 4),
        seen_success_count=sum(1 for r in seen_rows if r['success']) if seen_rows else None,
        seen_episodes=len(seen_rows) if seen_rows else None,
        seen_success_rate=round(sum(1 for r in seen_rows if r['success']) / len(seen_rows), 4) if seen_rows else None,
        unseen_success_count=sum(1 for r in unseen_rows if r['success']) if unseen_rows else None,
        unseen_episodes=len(unseen_rows) if unseen_rows else None,
        unseen_success_rate=round(sum(1 for r in unseen_rows if r['success']) / len(unseen_rows), 4) if unseen_rows else None,
        avg_wall_sec=round(sum(r['wall_sec'] for r in rows) / max(1, n), 2),
        avg_steps=round(sum(r['steps'] for r in rows) / max(1, n), 1),
        avg_stalled_steps=round(sum(r['stalled_steps'] for r in rows) / max(1, n), 1),
        failure_taxonomy=phase_counts,
        per_seed=rows,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    extra = ''
    if seen_rows and unseen_rows:
        extra = f" | seen={report['seen_success_count']}/{len(seen_rows)} ({report['seen_success_rate']*100:.1f}%) | unseen={report['unseen_success_count']}/{len(unseen_rows)} ({report['unseen_success_rate']*100:.1f}%)"
    print(f"\n[Eval Student] {task_ref} | SR={report['success_count']}/{n} ({sr*100:.1f}%){extra} | avg_wall={report['avg_wall_sec']}s | taxonomy={phase_counts}")


if __name__ == '__main__':
    main()
