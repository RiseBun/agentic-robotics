#!/usr/bin/env python3
"""Aggregate & curate pause-free verified RUA v3 trajectories into a normalized multi-episode HDF5 dataset.

Strictly filters episodes by PUBLIC 3-valued completion (`finalStatus == "completed_verified"`),
never reading simulator ground-truth `check_success()` to select or curate training data.
Supports non-privileged Agentic Data Curation policies (JSON) operating purely on proprioception & actions:
  - max_grip_flips: reject retry-polluted / multi-attempt demos (e.g. 2 for single pick-and-place)
  - max_length_ratio: reject length-outlier demos (> ratio * median_raw_steps)
  - min_joint_delta: strip stagnant micro-creep frames (max |dq| < thr) outside gripper transition guard windows
  - grip_guard_before / grip_guard_after: frames preserved around every gripper flip
  - max_tail_after_release: trim redundant post-release retract frames after the last gripper flip
  - temporal_stride: optional subsampling stride (preserving gripper flip windows)
  - exclude_seeds: explicit seed exclusion list
"""
import argparse
import json
from pathlib import Path
import h5py
import numpy as np


def _detect_grip_flips(grip_cmd: np.ndarray) -> list[int]:
    if len(grip_cmd) < 2:
        return []
    diff = np.abs(np.diff(grip_cmd.astype(np.float32)))
    return [int(i) for i in np.where(diff > 0.5)[0]]


def _compute_raw_telemetry(qpos: np.ndarray, tcp_xyz: np.ndarray, actions: np.ndarray) -> dict:
    n = int(len(actions))
    flips = _detect_grip_flips(actions[:, 7]) if n > 1 else []
    dq = np.max(np.abs(np.diff(qpos, axis=0)), axis=1) if n > 1 else np.zeros((0,), dtype=np.float32)
    dtcp = np.linalg.norm(np.diff(tcp_xyz, axis=0), axis=1) if n > 1 else np.zeros((0,), dtype=np.float32)
    tail = (n - flips[-1]) if flips else 0
    return dict(
        raw_steps=n,
        grip_flip_count=len(flips),
        grip_flip_indices=flips,
        creep_dq_lt_001=int(np.sum(dq < 0.001)),
        creep_dq_lt_003=int(np.sum(dq < 0.003)),
        creep_dq_lt_005=int(np.sum(dq < 0.005)),
        creep_dtcp_lt_1mm=int(np.sum(dtcp < 0.001)),
        tail_after_last_flip=int(tail),
    )


def _curate_indices(qpos: np.ndarray, actions: np.ndarray, policy: dict) -> tuple[np.ndarray, dict]:
    n = int(len(actions))
    flips = _detect_grip_flips(actions[:, 7])
    end_idx = n
    max_tail = policy.get('max_tail_after_release')
    tail_trimmed = 0
    if max_tail is not None and len(flips) >= 2:
        cut = min(n, int(flips[-1]) + int(max_tail) + 1)
        if cut < end_idx:
            tail_trimmed = end_idx - cut
            end_idx = cut

    # Build gripper guard mask so close/open transitions are never dropped
    guard = np.zeros(end_idx, dtype=bool)
    guard[: min(5, end_idx)] = True
    guard[max(0, end_idx - 5): end_idx] = True
    g_before = int(policy.get('grip_guard_before', 6))
    g_after = int(policy.get('grip_guard_after', 12))
    for fl in flips:
        if fl < end_idx:
            lo = max(0, fl - g_before)
            hi = min(end_idx, fl + g_after + 1)
            guard[lo:hi] = True

    min_dq = float(policy.get('min_joint_delta', 0.0) or 0.0)
    keep = []
    creep_removed = 0
    last_kept_q = None
    for t in range(end_idx):
        if guard[t] or last_kept_q is None or min_dq <= 0.0:
            keep.append(t)
            last_kept_q = qpos[t]
        else:
            dq = float(np.max(np.abs(qpos[t] - last_kept_q)))
            if dq >= min_dq:
                keep.append(t)
                last_kept_q = qpos[t]
            else:
                creep_removed += 1

    stride = max(1, int(policy.get('temporal_stride', 1) or 1))
    stride_removed = 0
    if stride > 1 and len(keep) > 2:
        strided = []
        for pos, t in enumerate(keep):
            if guard[t] or (pos % stride == 0) or (pos == len(keep) - 1):
                strided.append(t)
            else:
                stride_removed += 1
        keep = strided

    return np.asarray(keep, dtype=np.int64), dict(
        tail_frames_trimmed=int(tail_trimmed),
        creep_frames_removed=int(creep_removed),
        stride_frames_removed=int(stride_removed),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True, help='One or more arm_verified_v3 directories')
    ap.add_argument('--out', required=True, help='Output curated_dataset.h5 path')
    ap.add_argument('--policy', default=None, help='Optional curation_policy.json path')
    ap.add_argument('--allow-unverified', action='store_true', help='Include non-verified episodes (for ablation only)')
    ap.add_argument('--min-steps', type=int, default=30)
    ap.add_argument('--max-grip-flips', type=int, default=None)
    ap.add_argument('--max-length-ratio', type=float, default=None)
    ap.add_argument('--min-joint-delta', type=float, default=None)
    ap.add_argument('--max-tail-after-release', type=int, default=None)
    ap.add_argument('--temporal-stride', type=int, default=None)
    args = ap.parse_args()

    policy = {
        'min_steps': args.min_steps,
        'max_grip_flips': None,
        'max_length_ratio': None,
        'min_joint_delta': 0.0,
        'grip_guard_before': 6,
        'grip_guard_after': 12,
        'max_tail_after_release': None,
        'temporal_stride': 1,
        'exclude_seeds': [],
    }
    if args.policy:
        loaded = json.loads(Path(args.policy).read_text(encoding='utf-8'))
        policy.update(loaded)
    # Explicit CLI flags override policy JSON
    if args.max_grip_flips is not None:
        policy['max_grip_flips'] = args.max_grip_flips
    if args.max_length_ratio is not None:
        policy['max_length_ratio'] = args.max_length_ratio
    if args.min_joint_delta is not None:
        policy['min_joint_delta'] = args.min_joint_delta
    if args.max_tail_after_release is not None:
        policy['max_tail_after_release'] = args.max_tail_after_release
    if args.temporal_stride is not None:
        policy['temporal_stride'] = args.temporal_stride

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Pass 1: scan all publicly verified eligible raw demos & compute non-privileged telemetry
    candidates = []
    seen_ep_ids = set()
    for run_dir_str in args.runs:
        run_dir = Path(run_dir_str)
        for ep_json in sorted(run_dir.glob('ep_*.json')):
            meta = json.loads(ep_json.read_text(encoding='utf-8'))
            ep_id = meta['episodeId']
            if ep_id in seen_ep_ids:
                continue
            pub_ok = meta.get('finalStatus') == 'completed_verified' and bool(meta.get('publicClaimedSuccess'))
            if not args.allow_unverified and not pub_ok:
                continue
            if meta.get('suite') == 'scene_factory' and not meta.get('offlineSuccess'):
                continue
            h5_path = run_dir / 'runtime-records' / ep_id / 'demo_trajectory.h5'
            if not h5_path.exists():
                continue
            with h5py.File(h5_path, 'r') as src:
                qpos = src['obs/qpos'][:]
                tcp_xyz = src['obs/tcp_xyz'][:]
                actions = src['actions'][:]
            telem = _compute_raw_telemetry(qpos, tcp_xyz, actions)
            seen_ep_ids.add(ep_id)
            candidates.append((ep_json, meta, h5_path, telem))

    if not candidates:
        raise RuntimeError('No eligible recorded demo_trajectory.h5 episodes found!')

    raw_lengths = [c[3]['raw_steps'] for c in candidates]
    median_raw_len = float(np.median(raw_lengths))
    exclude_seeds = set(int(s) for s in (policy.get('exclude_seeds') or []))

    # Pass 2: apply episode-level & frame-level curation filters
    kept = []
    rejected = []
    all_qpos, all_tcp, all_grip, all_actions = [], [], [], []
    raw_pool_rows = []

    for ep_json, meta, h5_path, telem in candidates:
        seed = int(meta.get('seed', -1))
        raw_row = dict(
            episode_id=meta['episodeId'],
            suite=meta.get('suite'),
            task_id=meta.get('taskId'),
            seed=seed,
            **telem,
        )
        raw_pool_rows.append(raw_row)

        reason = None
        if telem['raw_steps'] < int(policy.get('min_steps', 30)):
            reason = f"too_short({telem['raw_steps']}<{policy.get('min_steps', 30)})"
        elif seed in exclude_seeds:
            reason = f"excluded_seed({seed})"
        elif policy.get('max_grip_flips') is not None and telem['grip_flip_count'] > int(policy['max_grip_flips']):
            reason = f"retry_polluted_grip_flips({telem['grip_flip_count']}>{policy['max_grip_flips']})"
        elif policy.get('max_length_ratio') is not None and telem['raw_steps'] > float(policy['max_length_ratio']) * median_raw_len:
            reason = f"length_outlier({telem['raw_steps']}>{float(policy['max_length_ratio']) * median_raw_len:.1f})"

        if reason is not None:
            rejected.append(dict(raw_row, reject_reason=reason))
            continue

        with h5py.File(h5_path, 'r') as src:
            qpos = src['obs/qpos'][:]
            tcp_xyz = src['obs/tcp_xyz'][:]
            grip_pos = src['obs/gripper_pos'][:]
            actions = src['actions'][:]

        keep_idx, frame_stats = _curate_indices(qpos, actions, policy)
        if len(keep_idx) < int(policy.get('min_steps', 30)):
            rejected.append(dict(raw_row, reject_reason=f"curated_too_short({len(keep_idx)})"))
            continue

        kept.append((ep_json, meta, h5_path, telem, keep_idx, frame_stats))
        all_qpos.append(qpos[keep_idx])
        all_tcp.append(tcp_xyz[keep_idx])
        all_grip.append(grip_pos[keep_idx])
        all_actions.append(actions[keep_idx])

    if not kept:
        raise RuntimeError(f'All {len(candidates)} candidate demos were rejected by curation policy: {policy}')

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

        for idx, (ep_json, meta, h5_path, telem, keep_idx, frame_stats) in enumerate(kept):
            demo_g = data_g.create_group(f'demo_{idx}')
            with h5py.File(h5_path, 'r') as src:
                obs_g = demo_g.create_group('obs')
                for k in ('agentview_rgb', 'wrist_rgb', 'qpos', 'tcp_xyz', 'tcp_wxyz', 'gripper_pos'):
                    comp = 'gzip' if 'rgb' in k else None
                    arr = src[f'obs/{k}'][:][keep_idx]
                    obs_g.create_dataset(k, data=arr, compression=comp)
                demo_g.create_dataset('actions', data=src['actions'][:][keep_idx])
                if 'delta_eef_xyz' in src:
                    demo_g.create_dataset('delta_eef_xyz', data=src['delta_eef_xyz'][:][keep_idx])
                    for key in ('delta_eef_xyz_frame', 'delta_eef_xyz_units', 'scene_name'):
                        if key in src.attrs:
                            demo_g.attrs[key] = src.attrs[key]
                demo_g.attrs['suite'] = str(meta.get('suite', ''))
                demo_g.attrs['task_id'] = int(meta.get('taskId', -1))
                demo_g.attrs['seed'] = int(meta.get('seed', -1))
                demo_g.attrs['language'] = str(meta.get('language', ''))
                demo_g.attrs['episode_id'] = str(meta['episodeId'])
                demo_g.attrs['num_steps'] = int(len(keep_idx))
                demo_g.attrs['raw_steps'] = int(telem['raw_steps'])
                demo_g.attrs['public_verified'] = bool(meta.get('finalStatus') == 'completed_verified')
            manifest_rows.append(dict(
                demo_key=f'demo_{idx}',
                episode_id=meta['episodeId'],
                suite=meta.get('suite'),
                task_id=meta.get('taskId'),
                seed=int(meta.get('seed', -1)),
                language=meta.get('language'),
                raw_steps=int(telem['raw_steps']),
                num_steps=int(len(keep_idx)),
                grip_flip_count=int(telem['grip_flip_count']),
                **frame_stats,
                public_verified=bool(meta.get('finalStatus') == 'completed_verified'),
                offline_sr_audit_only=bool(meta.get('offlineSuccess')),
            ))

        dst.attrs['num_demos'] = len(kept)
        dst.attrs['total_steps'] = int(act_cat.shape[0])
        dst.attrs['action_dim'] = int(act_cat.shape[1])
        dst.attrs['state_dim'] = int(state_cat.shape[1])
        dst.attrs['curation_policy_json'] = json.dumps(policy)

    manifest = dict(
        dataset_path=str(out_path),
        curation_policy=policy,
        raw_pool_count=len(candidates),
        raw_median_steps=round(median_raw_len, 1),
        num_demos=len(kept),
        rejected_count=len(rejected),
        total_steps=int(act_cat.shape[0]),
        avg_steps_per_demo=round(act_cat.shape[0] / len(kept), 1),
        train_seeds=sorted([r['seed'] for r in manifest_rows]),
        public_verified_only=not args.allow_unverified,
        offline_purity_audit=round(sum(1 for r in manifest_rows if r['offline_sr_audit_only']) / len(manifest_rows), 4),
        rejected_demos=rejected,
        demos=manifest_rows,
        raw_pool_telemetry=raw_pool_rows,
    )
    manifest_path = out_path.with_suffix('.manifest.json')
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(
        f"Built {out_path}: kept {len(kept)}/{len(candidates)} demos (rejected={len(rejected)}), "
        f"{act_cat.shape[0]} curated steps (avg {manifest['avg_steps_per_demo']}/demo, "
        f"raw median={manifest['raw_median_steps']}, offline purity audit={manifest['offline_purity_audit']*100:.1f}%)"
    )


if __name__ == '__main__':
    main()
