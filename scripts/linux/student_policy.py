"""Fast vision-conditioned student policies (ACT & 1D Conditional DDPM Diffusion Policy) for LIBERO.

Self-contained PyTorch implementation requiring only torch, numpy, h5py.
Uses dual SpatialSoftmax CNN encoders (overview + wrist RGB 128x128) + 11D proprioception
to predict 8-DoF joint-position + gripper action chunks (horizon H=16) for 20Hz closed-loop control.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialSoftmax(nn.Module):
    def __init__(self, height, width, temperature=1.0):
        super().__init__()
        self.temperature = temperature
        pos_y, pos_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing='ij',
        )
        self.register_buffer('pos_x', pos_x.reshape(-1))
        self.register_buffer('pos_y', pos_y.reshape(-1))

    def forward(self, x):
        b, c, h, w = x.shape
        logits = x.reshape(b * c, h * w) / self.temperature
        attn = F.softmax(logits, dim=-1)
        ex = torch.sum(attn * self.pos_x, dim=-1)
        ey = torch.sum(attn * self.pos_y, dim=-1)
        return torch.stack([ex, ey], dim=-1).reshape(b, c * 2)


class VisionEncoder(nn.Module):
    """Lightweight SpatialSoftmax CNN preserving exact 2D object coordinates (128x128 -> 128-D)."""

    def __init__(self, out_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),   # 64x64
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 32x32
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 16x16
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),  # 8x8
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.ssm = SpatialSoftmax(8, 8)
        self.proj = nn.Sequential(nn.Linear(128, out_dim), nn.LayerNorm(out_dim), nn.SiLU())

    def forward(self, x):
        return self.proj(self.ssm(self.conv(x)))


class ObsEncoder(nn.Module):
    def __init__(self, state_dim=11, cond_dim=256):
        super().__init__()
        self.ov_enc = VisionEncoder(128)
        self.wr_enc = VisionEncoder(128)
        self.state_mlp = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.fuse = nn.Sequential(
            nn.Linear(128 + 128 + 64, cond_dim),
            nn.LayerNorm(cond_dim),
            nn.SiLU(),
        )

    def forward(self, ov_rgb, wr_rgb, state):
        f_ov = self.ov_enc(ov_rgb)
        f_wr = self.wr_enc(wr_rgb)
        f_st = self.state_mlp(state)
        return self.fuse(torch.cat([f_ov, f_wr, f_st], dim=-1))


class ACTStudentPolicy(nn.Module):
    """Action Chunking Transformer student policy: fast deterministic chunk prediction (H=16)."""

    def __init__(self, state_dim=11, action_dim=8, horizon=16, d_model=256, nhead=4, num_layers=3):
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.obs_enc = ObsEncoder(state_dim=state_dim, cond_dim=d_model)
        self.query_embed = nn.Parameter(torch.randn(1, horizon, d_model) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.1, activation='gelu', batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, action_dim)

    def forward(self, ov_rgb, wr_rgb, state):
        mem = self.obs_enc(ov_rgb, wr_rgb, state).unsqueeze(1)  # (B, 1, D)
        q = self.query_embed.expand(ov_rgb.shape[0], -1, -1)    # (B, H, D)
        out = self.decoder(q, mem)
        return torch.tanh(self.head(out))  # normalized actions in [-1, 1]

    def compute_loss(self, ov_rgb, wr_rgb, state, target_actions):
        pred = self.forward(ov_rgb, wr_rgb, state)
        return F.l1_loss(pred, target_actions) + 0.5 * F.mse_loss(pred, target_actions)

    @torch.no_grad()
    def predict_chunk(self, ov_rgb, wr_rgb, state):
        return self.forward(ov_rgb, wr_rgb, state)


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half = self.dim // 2
        emb = math.log(10000) / max(1, half - 1)
        emb = torch.exp(torch.arange(half, device=x.device, dtype=torch.float32) * -emb)
        emb = x.float().unsqueeze(-1) * emb.unsqueeze(0)
        return torch.cat([emb.sin(), emb.cos()], dim=-1)


class FiLMResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, cond_dim):
        super().__init__()
        self.conv1 = nn.Sequential(nn.Conv1d(in_ch, out_ch, 3, padding=1), nn.GroupNorm(8, out_ch), nn.Mish())
        self.conv2 = nn.Sequential(nn.Conv1d(out_ch, out_ch, 3, padding=1), nn.GroupNorm(8, out_ch), nn.Mish())
        self.cond_proj = nn.Linear(cond_dim, out_ch * 2)
        self.res_conv = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, cond):
        h = self.conv1(x)
        scale, bias = self.cond_proj(cond).chunk(2, dim=-1)
        h = h * (1.0 + scale.unsqueeze(-1)) + bias.unsqueeze(-1)
        return self.conv2(h) + self.res_conv(x)


class DiffusionStudentPolicy(nn.Module):
    """1D Conditional UNet DDPM Diffusion Policy (Chi et al. RSS 2023) with cosine schedule."""

    def __init__(self, state_dim=11, action_dim=8, horizon=16, cond_dim=256, num_steps=50):
        super().__init__()
        self.horizon = horizon
        self.action_dim = action_dim
        self.num_steps = num_steps
        self.obs_enc = ObsEncoder(state_dim=state_dim, cond_dim=cond_dim)
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(64),
            nn.Linear(64, cond_dim),
            nn.Mish(),
            nn.Linear(cond_dim, cond_dim),
        )
        c_total = cond_dim * 2
        self.in_block = FiLMResBlock1D(action_dim, 128, c_total)
        self.down1 = FiLMResBlock1D(128, 256, c_total)
        self.pool = nn.Conv1d(256, 256, 3, stride=2, padding=1)
        self.mid = FiLMResBlock1D(256, 256, c_total)
        self.up = nn.ConvTranspose1d(256, 256, 4, stride=2, padding=1)
        self.up1 = FiLMResBlock1D(512, 128, c_total)
        self.out_conv = nn.Conv1d(128, action_dim, 1)

        # Cosine noise schedule
        s = 0.008
        t = torch.linspace(0, num_steps, num_steps + 1) / num_steps
        alphas_cumprod = torch.cos((t + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = torch.clip(1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1]), 1e-4, 0.999)
        alphas = 1.0 - betas
        ac = torch.cumprod(alphas, dim=0)
        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alphas_cumprod', ac)
        self.register_buffer('sqrt_ac', torch.sqrt(ac))
        self.register_buffer('sqrt_one_minus_ac', torch.sqrt(1.0 - ac))

    def _denoise(self, noisy_actions, timesteps, obs_cond):
        t_emb = self.time_mlp(timesteps)
        cond = torch.cat([obs_cond, t_emb], dim=-1)
        x = noisy_actions.transpose(1, 2)  # (B, A, H)
        h1 = self.in_block(x, cond)
        h2 = self.down1(h1, cond)
        m = self.mid(self.pool(h2), cond)
        u = self.up(m)
        if u.shape[-1] != h2.shape[-1]:
            u = F.interpolate(u, size=h2.shape[-1], mode='linear', align_corners=False)
        h = self.up1(torch.cat([u, h2], dim=1), cond)
        return self.out_conv(h).transpose(1, 2)  # (B, H, A)

    def compute_loss(self, ov_rgb, wr_rgb, state, target_actions):
        b = target_actions.shape[0]
        obs_cond = self.obs_enc(ov_rgb, wr_rgb, state)
        t = torch.randint(0, self.num_steps, (b,), device=target_actions.device)
        noise = torch.randn_like(target_actions)
        sa = self.sqrt_ac[t].view(b, 1, 1)
        soma = self.sqrt_one_minus_ac[t].view(b, 1, 1)
        noisy = sa * target_actions + soma * noise
        pred_noise = self._denoise(noisy, t, obs_cond)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def predict_chunk(self, ov_rgb, wr_rgb, state):
        b = ov_rgb.shape[0]
        obs_cond = self.obs_enc(ov_rgb, wr_rgb, state)
        x = torch.randn((b, self.horizon, self.action_dim), device=ov_rgb.device)
        for step in reversed(range(self.num_steps)):
            t = torch.full((b,), step, device=ov_rgb.device, dtype=torch.long)
            pred_noise = self._denoise(x, t, obs_cond)
            alpha = self.alphas[step]
            ac = self.alphas_cumprod[step]
            beta = self.betas[step]
            mean = (1.0 / torch.sqrt(alpha)) * (x - ((1.0 - alpha) / torch.sqrt(1.0 - ac)) * pred_noise)
            if step > 0:
                x = mean + torch.sqrt(beta) * torch.randn_like(x)
            else:
                x = mean
        return torch.clamp(x, -1.0, 1.0)


def build_student_policy(arch='act', state_dim=11, action_dim=8, horizon=16):
    if arch == 'diffusion':
        return DiffusionStudentPolicy(state_dim=state_dim, action_dim=action_dim, horizon=horizon)
    if arch == 'act':
        return ACTStudentPolicy(state_dim=state_dim, action_dim=action_dim, horizon=horizon)
    raise ValueError(f'Unknown student arch {arch!r}')
