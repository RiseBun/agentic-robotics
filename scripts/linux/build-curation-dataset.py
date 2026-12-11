#!/usr/bin/env python3
"""Aggregate pause-free verified RUA v3 trajectories into a normalized multi-episode HDF5 dataset.

Strictly filters episodes by PUBLIC 3-valued completion (`finalStatus == "completed_verified"`),
never reading simulator ground-truth `check_success()` to select training data.
"""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True, help='One or more arm_verified_v3 directories')
    ap.add_argument('--out', required=True, help='Output curated_dataset.h5 path')
    ap.add_argument('--allow-unverified', action='store_true', help='Include non-verified episodes (for ablation only)')
    ap.add_argument('--min-steps', type=int, default=30)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kept = []
    all_qpos = []
    all_tcp = []
    all_grip = []
    all_actions = []

    for run_dir_str in args.runs:
        run_dir = Path(run_dir_str)
        for ep_json in sorted(run_dir.glob('ep_*.json')):
            meta = json.loads(ep_json.read_text(encoding='utf-8'))
            pub_ok = meta.get('finalStatus') == 'completed_verified' and bool(meta.get('publicClaimedSuccess'))
            if not args.allow_unverified and not pub_ok:
                continue
            ep_id = meta['episodeId']
            h5_path = run_dir / 'runtime-records' / ep_id / 'demo_trajectory.h5'
            if not h5_path.exists():
                continue
            with h5py.File(h5_path, 'r') as src:
                n_steps = int(src['actions'].shape[0])
                if n_steps < args.min_steps:
                    continue
                kept.append((ep_json, meta, h5_path, n_steps))
                all_qpos.append(src['obs/qpos'][:])
                all_tcp.append(src['obs/tcp_xyz'][:])
                all_grip.append(src['obs/gripper_pos'][:])
                all_actions.append(src['actions'][:])

    if not kept:
        raise RuntimeError('No eligible recorded demo_trajectory.h5 episodes found!')

    qpos_cat = np.concatenate(all_qpos, axis=0)
    tcp_cat = np.concatenate(all_tcp, axis=0)
    grip_cat = np.concatenate(all_grip, axis=0)
    act_cat = np.concatenate(all_actions, axis=0)

    state_cat = np.concatenate([qpos_cat, grip_cat, tcp_cat], axis=1)
    state_mean = state_cat.mean(axis=0).astype(np.float32)
    state_std = np.maximum(state_cat.std(axis=0), 1e-3).astype(np.float32)
    act_min = act_cat.min(axis=0).astype(np.float32)
    act_max = act_cat.max(axis=0).astype(np.float32)
    act_span = np.maximum(act_max - act_min, 1e-3).astype(np.float32)

    manifest_rows = []
    with h5py.File(out_path, 'w') as dst:
        data_g = dst.create_group('data')
        norm_g = dst.create_group('norm')
        norm_g.create_dataset('state_mean', data=state_mean)
        norm_g.create_dataset('state_std', data=state_std)
        norm_g.create_dataset('action_min', data=act_min)
        norm_g.create_dataset('action_max', data=act_max)
        norm_g.create_dataset('action_span', data=act_span)

        for idx, (ep_json, meta, h5_path, n_steps) in enumerate(kept):
            demo_g = data_g.create_group(f'demo_{idx}')
            with h5py.File(h5_path, 'r') as src:
                obs_g = demo_g.create_group('obs')
                for k in ('agentview_rgb', 'wrist_rgb', 'qpos', 'tcp_xyz', 'tcp_wxyz', 'gripper_pos'):
                    comp = 'gzip' if 'rgb' in k else None
                    obs_g.create_dataset(k, data=src[f'obs/{k}'][:], compression=comp)
                demo_g.create_dataset('actions', data=src['actions'][:])
                demo_g.attrs['suite'] = str(meta.get('suite', ''))
                demo_g.attrs['task_id'] = int(meta.get('taskId', -1))
                demo_g.attrs['seed'] = int(meta.get('seed', -1))
                demo_g.attrs['language'] = str(meta.get('language', ''))
                demo_g.attrs['episode_id'] = str(meta['episodeId'])
                demo_g.attrs['num_steps'] = int(n_steps)
                demo_g.attrs['public_verified'] = bool(meta.get('finalStatus') == 'completed_verified')
            manifest_rows.append(dict(
                demo_key=f'demo_{idx}',
                episode_id=meta['episodeId'],
                suite=meta.get('suite'),
                task_id=meta.get('taskId'),
                seed=meta.get('seed'),
                language=meta.get('language'),
                num_steps=n_steps,
                public_verified=bool(meta.get('finalStatus') == 'completed_verified'),
                offline_sr_audit_only=bool(meta.get('offlineSuccess')),
            ))

        dst.attrs['num_demos'] = len(kept)
        dst.attrs['total_steps'] = int(act_cat.shape[0])
        dst.attrs['action_dim'] = int(act_cat.shape[1])
        dst.attrs['state_dim'] = int(state_cat.shape[1])

    manifest = dict(
        dataset_path=str(out_path),
        num_demos=len(kept),
        total_steps=int(act_cat.shape[0]),
        avg_steps_per_demo=round(act_cat.shape[0] / len(kept), 1),
        public_verified_only=not args.allow_unverified,
        offline_purity_audit=round(sum(1 for r in manifest_rows if r['offline_sr_audit_only']) / len(manifest_rows), 4),
        demos=manifest_rows,
    )
    manifest_path = out_path.with_suffix('.manifest.json')
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f"Built {out_path}: {len(kept)} demos, {act_cat.shape[0]} active steps (avg {manifest['avg_steps_per_demo']}/demo, offline purity audit={manifest['offline_purity_audit']*100:.1f}%)")


if __name__ == '__main__':
    main()
