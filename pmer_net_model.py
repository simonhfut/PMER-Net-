import argparse
import math
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_args():
    parser = argparse.ArgumentParser(description='PMER-Net: Physics-guided Multi-expert Evidence Redistribution Network')

    parser.add_argument('--num_classes', type=int, default='', help='Number of fault classes')
    parser.add_argument('--sequence_length', type=int, default=2048, help='Input signal length')
    parser.add_argument('--input_channels', type=int, default'', help='Input signal channels')
    parser.add_argument('--num_domains', type=int, default='', help='Number of source domains')
    parser.add_argument('--feature_dim', type=int, default=512, help='Feature dimension d')

    parser.add_argument('--physics_win_sizes', type=int, nargs='+', default=[128, 256, 512],
                        help='Multi-scale window sizes for physics branch')
    parser.add_argument('--physics_stride_ratio', type=float, default=0.25, help='Stride ratio for physics windows')
    parser.add_argument('--alpha_init', type=float, default=0.1, help='Initial value of learnable scalar alpha')
    parser.add_argument('--se_reduction', type=int, default=16, help='SE block reduction ratio')

    parser.add_argument('--kappa', type=float, default=0.8, help='Fixed keep ratio for DIFM mask')
    parser.add_argument('--beta', type=float, default=4.0, help='Entropy sensitivity for reliability weight')
    parser.add_argument('--rho', type=float, default=0.3, help='Expert-level reliability threshold')

    parser.add_argument('--lambda_o', type=float, default=0.25, help='Orthogonality constraint weight')
    parser.add_argument('--lambda_v', type=float, default=0.25, help='Variance constraint weight')
    parser.add_argument('--lambda_d', type=float, default=1.2, help='Distillation weight')
    parser.add_argument('--lambda_r', type=float, default=0.05, help='DIFM redistribution weight')
    parser.add_argument('--var_threshold', type=float, default=0.3, help='Variance threshold tau')
    parser.add_argument('--label_smoothing', type=float, default=0.08, help='Label smoothing coefficient')
    parser.add_argument('--warmup_threshold', type=int, default=15, help='Epoch E_w to activate DEGD and DIFM')

    args = parser.parse_args()
    return args


# =========================================================================
#  Building Blocks
# =========================================================================
class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation module embedded in every residual block."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid, bias=False), nn.ReLU(True),
            nn.Linear(mid, channels, bias=False), nn.Sigmoid())

    def forward(self, x):
        b, c, _ = x.shape
        w = self.fc(self.pool(x).view(b, c))
        return x * w.view(b, c, 1)


class BasicBlock1D(nn.Module):
    """1-D residual block with SE attention."""
    def __init__(self, in_ch, out_ch, stride=1, se_reduction=16):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch, se_reduction)
        self.relu = nn.ReLU(True)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride, bias=False),
                nn.BatchNorm1d(out_ch))

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return self.relu(out + self.shortcut(x))


# =========================================================================
#  Physics-statistics Branch  (Section 3.3.2)
# =========================================================================
class MultiScalePhysicsBranch(nn.Module):
    """
    Extracts six physics-statistics descriptors (kurtosis, skewness,
    impulse factor, clearance factor, shape factor, crest factor) at
    multiple temporal scales and projects them into R^d.
    Returns v^p (before alpha scaling).
    """
    def __init__(self, input_channels, out_dim=512,
                 win_sizes=(128, 256, 512), stride_ratio=0.25):
        super().__init__()
        self.win_sizes = win_sizes
        self.strides = [max(16, int(w * stride_ratio)) for w in win_sizes]
        total_desc = input_channels * 6 * len(win_sizes)   # 6QS
        self.proj = nn.Sequential(
            nn.Linear(total_desc, 256), nn.ReLU(True), nn.Dropout(0.1),
            nn.Linear(256, out_dim), nn.LayerNorm(out_dim), nn.ReLU(True))

    @staticmethod
    def _six_stats(x):
        """phi(w) = [Kur, Ske, IF, CLF, SF, CrF] """
        eps = 1e-8
        mu = x.mean(-1, keepdim=True)
        sd = x.std(-1, keepdim=True) + eps
        rms = ((x ** 2).mean(-1, keepdim=True) + eps).sqrt()
        ma = x.abs().mean(-1, keepdim=True) + eps
        pk = x.abs().max(-1, keepdim=True)[0]
        c = x - mu
        sqm = x.abs().sqrt().mean(-1, keepdim=True) ** 2 + eps
        return torch.cat([
            (c ** 4).mean(-1, keepdim=True) / (sd ** 4 + eps),   # kurtosis
            (c ** 3).mean(-1, keepdim=True) / (sd ** 3 + eps),   # skewness
            pk / ma,                                               # impulse factor
            pk / sqm,                                              # clearance factor
            rms / ma,                                              # shape factor
            pk / rms,                                              # crest factor
        ], dim=-1).view(x.size(0), -1)

    def _one_scale(self, x, win, stride):
        B, C, L = x.shape
        if L < win:
            return self._six_stats(x)
        u = x.unfold(2, win, stride)                              # (B, C, n_win, win)
        stats = self._six_stats(u.permute(0, 2, 1, 3).reshape(-1, C, win))
        return stats.view(B, u.size(2), -1).mean(dim=1)           # average over windows

    def forward(self, x):
        """Returns v^p = g^p_{theta_p}(u) in R^d."""
        cat = torch.cat([self._one_scale(x, w, s)
                         for w, s in zip(self.win_sizes, self.strides)], dim=1)
        return self.proj(cat)


# =========================================================================
#  1-D ResNet Backbone (shared by target model and experts)
# =========================================================================
class ResNetBackbone1D(nn.Module):
    """
    Initial conv + 4 residual stages  with SE blocks.
    Returns feature map F^d of shape (B, 512, T') without global pooling.
    """
    def __init__(self, input_channels=3, se_reduction=16):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv1d(input_channels, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(True)
        self.maxpool = nn.MaxPool1d(3, 2, 1)
        self.layer1 = self._make_layer(64,  2, 1, se_reduction)
        self.layer2 = self._make_layer(128, 2, 2, se_reduction)
        self.layer3 = self._make_layer(256, 2, 2, se_reduction)
        self.layer4 = self._make_layer(512, 2, 2, se_reduction)

    def _make_layer(self, planes, nblocks, stride, se_r):
        layers = []
        for s in [stride] + [1] * (nblocks - 1):
            layers.append(BasicBlock1D(self.in_planes, planes, s, se_r))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return x                                                   # (B, 512, T')


# =========================================================================
#  Dual-Stream Feature Extractor  (Section 3.3)
# =========================================================================
class DualStreamExtractor(nn.Module):
    """
    Shared extractor g_theta that fuses a deep CNN branch with a
    physics-statistics branch through a learnable scalar alpha.
    """
    def __init__(self, input_channels=3, feature_dim=512,
                 physics_wins=(128, 256, 512), physics_sr=0.25,
                 se_reduction=16, alpha_init=0.1):
        super().__init__()
        self.deep_branch = ResNetBackbone1D(input_channels, se_reduction)
        self.physics_branch = MultiScalePhysicsBranch(
            input_channels, feature_dim, physics_wins, physics_sr)
        self.alpha = nn.Parameter(torch.tensor(alpha_init))
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.feature_dim = feature_dim

    def forward(self, x):
        """
        Returns:
            z   : GAP(F^d + P)   — fused representation for classification
            z_d : GAP(F^d)       — deep branch only, for orthogonal reg
            z_p : v^p            — physics branch only, for orthogonal reg
        """
        F_d = self.deep_branch(x)                                  # (B, d, T')
        v_p = self.physics_branch(x)                               # (B, d)

        T_prime = F_d.shape[-1]
        P = (self.alpha * v_p).unsqueeze(-1).expand(-1, -1, T_prime)   # broadcast

        z = self.avgpool(F_d + P).flatten(1)                       # Eq. 7
        z_d = self.avgpool(F_d).flatten(1)                         # Eq. 8
        z_p = v_p                                                   # Eq. 8 (no alpha)
        return z, z_d, z_p


# =========================================================================
#  Domain Expert  (Section 3.4.1)
# =========================================================================
class DomainExpert(nn.Module):
    """
    Structurally complete and parameter-independent expert e_{phi_k}.
    Owns its own ResNet backbone and classification head.
    """
    def __init__(self, input_channels=3, num_classes=7, se_reduction=16):
        super().__init__()
        self.backbone = ResNetBackbone1D(input_channels, se_reduction)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        """Returns logits (B, C)."""
        feat = self.avgpool(self.backbone(x)).flatten(1)
        return self.classifier(feat)


# =========================================================================
#  Mask Generator  (Section 3.5.1)
# =========================================================================
class MaskGenerator(nn.Module):
    """Lightweight mask generator r_psi: z -> importance scores a in R^d."""
    def __init__(self, feature_dim=512, hidden_ratio=0.5):
        super().__init__()
        h = max(int(feature_dim * hidden_ratio), 64)
        self.net = nn.Sequential(
            nn.Linear(feature_dim, h), nn.ReLU(True), nn.Dropout(0.1),
            nn.Linear(h, feature_dim), nn.Sigmoid())

    def forward(self, z):
        return self.net(z)


# =========================================================================
#  PMER-Net  (Section 3)
# =========================================================================
class PMERNet(nn.Module):
    """
    Physics-guided Multi-expert Evidence Redistribution Network.

    Components
    ----------
    1. DualStreamExtractor      — physics-guided complementary evidence
    2. DomainExpert × K         — local source-domain experts
    3. MaskGenerator + aux_cls  — dynamic invariant feature masking
    4. Unified classifier h_w   — final deployed head

    At inference only the extractor and unified classifier are retained.
    """
    def __init__(self, num_classes, input_channels, sequence_length,
                 num_domains=3, feature_dim=512,
                 physics_wins=(128, 256, 512), physics_sr=0.25,
                 se_reduction=16, alpha_init=0.1, kappa=0.8):
        super().__init__()
        self.num_classes = num_classes
        self.num_domains = num_domains
        self.feature_dim = feature_dim
        self.kappa = kappa

        # --- shared dual-stream extractor g_theta ---
        self.extractor = DualStreamExtractor(
            input_channels, feature_dim, physics_wins, physics_sr,
            se_reduction, alpha_init)

        # --- unified classifier h_omega ---
        self.classifier = nn.Linear(feature_dim, num_classes)

        # --- K structurally independent domain experts ---
        self.experts = nn.ModuleList([
            DomainExpert(input_channels, num_classes, se_reduction)
            for _ in range(num_domains)])

        # --- DIFM: mask generator r_psi + auxiliary classifier h_{omega_r} ---
        self.mask_generator = MaskGenerator(feature_dim)
        self.aux_classifier = nn.Linear(feature_dim, num_classes)

    # -----------------------------------------------------------------
    #  Forward (full training-time computation graph)
    # -----------------------------------------------------------------
    def forward(self, x, domains=None, phase2=False):
        """
        Parameters
        ----------
        x       : (B, C, L)  raw vibration signal
        domains : (B,)       domain index per sample (needed for expert routing)
        phase2  : bool       whether DEGD + DIFM are active (epoch >= E_w)

        Returns
        -------
        dict with all intermediate quantities needed for loss computation.
        """
        B = x.size(0)
        D = self.feature_dim

        # ── 1. Dual-stream feature extraction (Section 3.3) ──
        z, z_d, z_p = self.extractor(x)

        # ── 2. Domain experts (Section 3.4.1) ──
        expert_probs = {}
        if domains is not None:
            for k, expert in enumerate(self.experts):
                mask_k = (domains == k)
                if mask_k.sum() == 0:
                    continue
                logits_k = expert(x[mask_k])
                expert_probs[k] = {
                    "logits": logits_k,
                    "probs": F.softmax(logits_k, dim=1),
                    "mask": mask_k,
                }


        if phase2:
            with torch.no_grad():
                scores = self.mask_generator(z.detach())
                keep_k = max(1, int(self.kappa * D))
                _, topk_idx = torch.topk(scores, keep_k, dim=1)
                m = torch.zeros(B, D, device=x.device)
                m.scatter_(1, topk_idx, 1.0)
            z_m = m * z                             # dominant subspace
            z_r = (1 - m) * z                       # complementary subspace
        else:
            z_m = z                                  # Phase I: m ≡ 1
            z_r = None

        # ── 4. Unified classifier on dominant subspace  ──
        logits_main = self.classifier(z_m)

        # ── 5. Auxiliary classifier on complementary subspace (Eq. 19) ──
        logits_aux = self.aux_classifier(z_r) if phase2 and z_r is not None else None

        return {
            "z": z, "z_d": z_d, "z_p": z_p,
            "z_m": z_m, "z_r": z_r,
            "logits_main": logits_main,
            "logits_aux": logits_aux,
            "expert_probs": expert_probs,
        }

    # -----------------------------------------------------------------
    #  Mask generator forward for its own update
    # -----------------------------------------------------------------
    def mask_generator_forward(self, z_detached, labels):
        """
        Recomputes mask with gradient tracking through r_psi for
        the adversarial objective L_mask = L_main - L_aux .
        Uses straight-through estimator for the top-K operation.
        """
        D = self.feature_dim
        scores = self.mask_generator(z_detached)
        keep_k = max(1, int(self.kappa * D))
        threshold = torch.topk(scores, keep_k, dim=1)[0][:, -1:]
        hard_mask = (scores >= threshold).float()
        ste_mask = hard_mask - scores.detach() + scores           # STE

        z_m = ste_mask * z_detached
        z_r = (1 - ste_mask) * z_detached

        logits_main = self.classifier(z_m)
        logits_aux = self.aux_classifier(z_r)

        return logits_main, logits_aux

    # -----------------------------------------------------------------
    #  Inference  
    # -----------------------------------------------------------------
    def inference(self, x):
        """ŷ = argmax h_omega(g_theta(x))  — no experts, no mask."""
        z, _, _ = self.extractor(x)
        return self.classifier(z)

    # -----------------------------------------------------------------
    #  Loss Utilities
    # -----------------------------------------------------------------
    @staticmethod
    def orthogonality_loss(z_d, z_p, var_threshold=0.3):
        """
        L_orth = mean(|cos_sim(z_d, z_p)|)
        L_var  = mean(max(0, tau - Var_B(z_p_j)))
        """
        cos = F.cosine_similarity(z_d, z_p, dim=1)
        l_orth = cos.abs().mean()
        l_var = torch.relu(var_threshold - z_p.var(dim=0)).mean()
        return l_orth, l_var

    @staticmethod
    def distillation_loss(target_probs, expert_probs_dict, beta=2.0, rho=0.3):
        """
        Reliability-aware distillation
        Squared L2 distance weighted by sample-level reliability,
        with expert-level filtering via delta_k = I(r_bar >= rho).
        """
        B, C = target_probs.shape
        device = target_probs.device
        eps = 1e-8
        log_C = math.log(C)

        all_r = torch.zeros(B, device=device)
        all_ep = torch.zeros(B, C, device=device)
        all_valid = torch.zeros(B, dtype=torch.bool, device=device)

        for k, data in expert_probs_dict.items():
            probs_e = data["probs"]
            mask_k = data["mask"]
            if mask_k.sum() == 0:
                continue
            # normalised predictive entropy
            h_norm = -(probs_e * torch.log(probs_e + eps)).sum(1) / log_C
            # sample-wise reliability weight
            r_k = torch.exp(-beta * h_norm)
            # expert-level filtering
            if r_k.mean() < rho:
                continue
            all_r[mask_k] = r_k
            all_ep[mask_k] = probs_e.detach()             # stop-gradient
            all_valid[mask_k] = True

        if all_valid.sum() == 0:
            return torch.tensor(0.0, device=device)

        vr = all_r[all_valid]
        vt = target_probs[all_valid]
        ve = all_ep[all_valid]
        #  reliability-weighted squared L2
        sq = ((vt - ve) ** 2).sum(dim=1)
        return (vr * sq).sum() / (vr.sum() + eps)


# =========================================================================
#  Quick sanity check
# =========================================================================
if __name__ == '__main__':
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = PMERNet(
        num_classes=args.num_classes,
        input_channels=args.input_channels,
        sequence_length=args.sequence_length,
        num_domains=args.num_domains,
        feature_dim=args.feature_dim,
        physics_wins=args.physics_win_sizes,
        physics_sr=args.physics_stride_ratio,
        se_reduction=args.se_reduction,
        alpha_init=args.alpha_init,
        kappa=args.kappa,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    target_params = (sum(p.numel() for p in model.extractor.parameters())
                     + sum(p.numel() for p in model.classifier.parameters())) / 1e6
    expert_params = sum(p.numel() for p in model.experts.parameters()) / 1e6

    print(f"\nPMER-Net Architecture Summary")
    print(f"{'='*50}")
    print(f"  Classes:          {args.num_classes}")
    print(f"  Input channels:   {args.input_channels}")
    print(f"  Sequence length:  {args.sequence_length}")
    print(f"  Feature dim:      {args.feature_dim}")
    print(f"  Source domains:   {args.num_domains}")
    print(f"  Kappa:            {args.kappa}")
    print(f"{'='*50}")
    print(f"  Total params:     {total_params:.2f}M")
    print(f"  Deployed params:  {target_params:.2f}M  (extractor + classifier)")
    print(f"  Expert params:    {expert_params:.2f}M  (discarded at inference)")
    print(f"{'='*50}")

    # --- Phase I forward ---
    x = torch.randn(4, args.input_channels, args.sequence_length).to(device)
    domains = torch.tensor([0, 0, 1, 2]).to(device)

    out = model(x, domains=domains, phase2=False)
    print(f"\n[Phase I]  logits_main: {out['logits_main'].shape}  "
          f"logits_aux: {out['logits_aux']}")

    # --- Phase II forward ---
    out2 = model(x, domains=domains, phase2=True)
    print(f"[Phase II] logits_main: {out2['logits_main'].shape}  "
          f"logits_aux: {out2['logits_aux'].shape}")

    # --- Inference ---
    pred = model.inference(x)
    print(f"[Inference] predictions: {pred.argmax(1).tolist()}")

    # --- Loss utilities ---
    l_orth, l_var = PMERNet.orthogonality_loss(
        out2['z_d'], out2['z_p'], args.var_threshold)
    print(f"\nL_orth={l_orth.item():.4f}  L_var={l_var.item():.4f}")

    if out2['expert_probs']:
        l_dist = PMERNet.distillation_loss(
            F.softmax(out2['logits_main'], dim=1),
            out2['expert_probs'], args.beta, args.rho)
        print(f"L_dist={l_dist.item():.4f}")

    # --- Mask generator STE forward ---
    lm, la = model.mask_generator_forward(
        out2['z'].detach(), torch.zeros(4, dtype=torch.long, device=device))
    print(f"L_mask components: main_logits={lm.shape}  aux_logits={la.shape}")

    print(f"\nAll checks passed.")
