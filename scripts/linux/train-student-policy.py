#!/usr/bin/env python3
"""Train a fast vision-conditioned student policy (ACT or Diffusion Policy) on curated RUA v3 HDF5 data."""
import argparse
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from student_policy import build_student_policy


class CuratedChunkDataset(Dataset):
    def __init__(self, h5_path, horizon=16, augment=True):
        self.horizon = horizon
        self.augment = augment
        self.episodes = []
        self.indices = []

        with h5py.File(h5_path, 'r') as hf:
            self.state_mean = hf['norm/state_mean'][:].astype(np.float32)
            self.state_std = hf['norm/state_std'][:].astype(np.float32)
            self.act_min = hf['norm/action_min'][:].astype(np.float32)
            self.act_span = hf['norm/action_span'][:].astype(np.float32)
            for dk in sorted(hf['data'].keys()):
                g = hf['data'][dk]
                ov = g['obs/agentview_rgb'][:]
                wr = g['obs/wrist_rgb'][:]
                state = np.concatenate([g['obs/qpos'][:], g['obs/gripper_pos'][:], g['obs/tcp_xyz'][:]], axis=1).astype(np.float32)
                state_norm = (state - self.state_mean) / self.state_std
                acts = g['actions'][:].astype(np.float32)
                # Normalize actions to [-1, 1]
                acts_norm = np.clip(2.0 * (acts - self.act_min) / self.act_span - 1.0, -1.0, 1.0)
                ep_idx = len(self.episodes)
                self.episodes.append((ov, wr, state_norm, acts_norm))
                n = len(acts_norm)
                for t in range(n):
                    self.indices.append((ep_idx, t))

    def __len__(self):
        return len(self.indices)

    def _aug_img(self, img_t):
        if not self.augment:
            return img_t
        # Random shift +/- 4 pixels (SpatialSoftmax-friendly crop augmentation)
        dy = int(torch.randint(-4, 5, (1,)).item())
        dx = int(torch.randint(-4, 5, (1,)).item())
        img_t = torch.roll(img_t, shifts=(dy, dx), dims=(1, 2))
        # Mild brightness/contrast jitter
        scale = float(torch.empty(1).uniform_(0.90, 1.10).item())
        bias = float(torch.empty(1).uniform_(-0.04, 0.04).item())
        return torch.clamp(img_t * scale + bias, 0.0, 1.0)

    def __getitem__(self, idx):
        ep_idx, t = self.indices[idx]
        ov, wr, state, acts = self.episodes[ep_idx]
        n = len(acts)
        ov_t = torch.from_numpy(ov[t]).permute(2, 0, 1).float() / 255.0
        wr_t = torch.from_numpy(wr[t]).permute(2, 0, 1).float() / 255.0
        ov_t = self._aug_img(ov_t)
        wr_t = self._aug_img(wr_t)
        st_t = torch.from_numpy(state[t])
        # Pad tail by repeating final action (hold steady at episode end)
        chunk = np.zeros((self.horizon, acts.shape[1]), dtype=np.float32)
        for k in range(self.horizon):
            chunk[k] = acts[min(n - 1, t + k)]
        return ov_t, wr_t, st_t, torch.from_numpy(chunk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, help='Path to curated_dataset.h5')
    ap.add_argument('--out', required=True, help='Output checkpoint path (.pt)')
    ap.add_argument('--arch', choices=['act', 'diffusion'], default='act')
    ap.add_argument('--horizon', type=int, default=16)
    ap.add_argument('--epochs', type=int, default=80)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    ds = CuratedChunkDataset(args.dataset, horizon=args.horizon, augment=True)
    loader = DataLoader(ds, batch_size=min(args.batch_size, len(ds)), shuffle=True, drop_last=False, num_workers=4, pin_memory=True, persistent_workers=True)

    state_dim = ds.state_mean.shape[0]
    action_dim = ds.act_min.shape[0]
    model = build_student_policy(args.arch, state_dim=state_dim, action_dim=action_dim, horizon=args.horizon).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    t0 = time.time()
    best_loss = 1e9
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    history = []

    print(f"[Train Student] arch={args.arch} device={device} demos={len(ds.episodes)} samples={len(ds)} epochs={args.epochs}")
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss, n_b = 0.0, 0
        for ov, wr, st, act in loader:
            ov, wr, st, act = ov.to(device), wr.to(device), st.to(device), act.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                loss = model.compute_loss(ov, wr, st, act)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            n_b += 1
        sched.step()
        avg_loss = tot_loss / max(1, n_b)
        history.append(dict(epoch=ep, loss=round(avg_loss, 6)))
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(dict(
                arch=args.arch,
                horizon=args.horizon,
                state_dim=state_dim,
                action_dim=action_dim,
                model_state_dict=model.state_dict(),
                state_mean=ds.state_mean,
                state_std=ds.state_std,
                act_min=ds.act_min,
                act_span=ds.act_span,
                dataset=str(args.dataset),
                num_demos=len(ds.episodes),
                epoch=ep,
                loss=avg_loss,
            ), out_path)
        if ep == 1 or ep % max(1, args.epochs // 10) == 0 or ep == args.epochs:
            print(f"  epoch {ep:3d}/{args.epochs} | loss={avg_loss:.5f} | best={best_loss:.5f} | elapsed={time.time()-t0:.1f}s")

    log_path = out_path.with_suffix('.train_log.json')
    log_path.write_text(json.dumps(dict(
        arch=args.arch, epochs=args.epochs, best_loss=best_loss,
        wall_sec=round(time.time() - t0, 2), num_demos=len(ds.episodes),
        num_samples=len(ds), history=history,
    ), indent=2), encoding='utf-8')
    print(f"[Train Student] Saved best checkpoint to {out_path} (best_loss={best_loss:.5f}, wall={time.time()-t0:.1f}s)")


if __name__ == '__main__':
    main()
