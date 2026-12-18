"""
HPA-UDE main model.

Includes the static hyper-network and end-to-end daily model.
"""
from typing import Optional, Tuple

from dataset_config import load_settings

import torch
import torch.nn.functional as F
from torch import nn

# Import all core components from model_components.
from model_components import (
    FiLMFluxNN,
    KANBlock,
    PhysicsHead,
    ReconstructionHead,
    SpatialKANEncoder,
    TemporalKANEncoder,
    euler_integrate_jit,
)

class GeoHyperNet(nn.Module):
    """Static encoder with external cluster physics priors."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        physics: dict,
        soil_dim: int = 5,  # Clay, Sand, BD, OC, Porosity
        terrain_dim: int = 2,  # Dem, Slope
        lonlat_dim: int = 2,  # Lon, Lat
        cluster_dim: int = 4,  # K-means one-hot (K=4)
    ) -> None:
        super().__init__()

        # Register physics bias buffer (no gradient updates).
        bias = torch.as_tensor(physics["cluster_physics_bias"], dtype=torch.float32)
        if bias.shape != (cluster_dim, 3) or not torch.isfinite(bias).all():
            raise ValueError("cluster_physics_bias must contain a finite row per cluster and three columns.")
        self.register_buffer("cluster_physics_bias", bias)
        self.physics = physics

        # Explicit slices for robust indexing.
        self.soil_slice = slice(0, soil_dim)
        self.terrain_slice = slice(soil_dim, soil_dim + terrain_dim)
        self.lonlat_slice = slice(soil_dim + terrain_dim, soil_dim + terrain_dim + lonlat_dim)
        self.cluster_slice = slice(
            soil_dim + terrain_dim + lonlat_dim,
            soil_dim + terrain_dim + lonlat_dim + cluster_dim,
        )

        # Save dimensions
        self.soil_dim = soil_dim
        self.terrain_dim = terrain_dim
        self.lonlat_dim = lonlat_dim
        self.cluster_dim = cluster_dim
        terrain_hidden = 32
        spatial_out_dim = 64

        # ===== Branch 1: learnable spatial encoder (Lon, Lat) =====
        self.spatial_kan = SpatialKANEncoder(
            in_dim=lonlat_dim, hidden_dim=32, out_dim=spatial_out_dim
        )

        # ===== Branch 2: soil properties =====
        self.soil_kan = KANBlock(soil_dim, hidden_dim)

        # ===== Branch 3: terrain + gating =====
        self.terrain_kan = KANBlock(terrain_dim, terrain_hidden)
        # Terrain controls which soil dimensions are emphasized.
        self.terrain_gate = nn.Sequential(
            nn.Linear(terrain_hidden, hidden_dim),
            nn.Sigmoid(),
        )

        # ===== Branch 4: cluster conditioning =====
        self.cluster_embed = nn.Linear(cluster_dim, hidden_dim, bias=False)

        # Learnable modulation on top of static physics priors.
        self.cluster_theta_mod = nn.Linear(cluster_dim, 3, bias=False)
        nn.init.zeros_(self.cluster_theta_mod.weight)

        # Deep KAN after branch fusion:
        # modulated_soil(hidden) + terrain(32) + spatial(64) + cluster(hidden)
        self.block1 = KANBlock(hidden_dim + terrain_hidden + spatial_out_dim + hidden_dim, hidden_dim)
        self.block2 = KANBlock(hidden_dim, hidden_dim)
        self.block3 = KANBlock(hidden_dim, hidden_dim)

        self.theta_head = nn.Linear(hidden_dim, 3)
        self.film_head = nn.Linear(hidden_dim, hidden_dim * 2)

        # FiLM initialization: gamma=1, beta=0.
        nn.init.zeros_(self.film_head.weight)
        nn.init.constant_(self.film_head.bias, 0.0)
        with torch.no_grad():
            self.film_head.bias[:hidden_dim].fill_(1.0)

    def forward(self, x_stat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass with explicit physics-prior injection.

        Strategy:
        1. Decode cluster ID from one-hot input.
        2. Lookup cluster-specific bias [K_sat_bias, S_max_bias, c_exp_bias].
        3. Add bias to learned theta logits.
        4. Add a learnable micro-adjustment via cluster_theta_mod.
        """
        # Explicit branch split
        soil = x_stat[:, self.soil_slice]  # (B, 5)
        terrain = x_stat[:, self.terrain_slice]  # (B, 2)
        lon_lat = x_stat[:, self.lonlat_slice]  # (B, 2)
        cluster = x_stat[:, self.cluster_slice]  # (B, 4), one-hot

        # Branch feature extraction
        pos_feat = self.spatial_kan(lon_lat)  # (B, 64)
        soil_feat = self.soil_kan(soil)  # (B, hidden_dim)
        terrain_feat = self.terrain_kan(terrain)  # (B, 32)
        cluster_feat = self.cluster_embed(cluster)  # (B, hidden_dim)

        # Terrain gating on soil features
        gate = self.terrain_gate(terrain_feat)  # (B, hidden_dim)
        modulated_soil = soil_feat * gate

        # Fuse branches -> deep KAN
        h = torch.cat([modulated_soil, terrain_feat, pos_feat, cluster_feat], dim=-1)
        h = self.block3(self.block2(self.block1(h)))

        # Base physics logits learned from data
        theta_raw = self.theta_head(h)  # (B, 3)

        # Physics-prior injection from cluster lookup table
        physics_bias = torch.matmul(cluster, self.cluster_physics_bias)  # (B, 3)

        # Learnable fine-tuning (initialized to zeros)
        learned_mod = self.cluster_theta_mod(cluster)  # (B, 3)

        # Final logit = learned + prior + learned adjustment
        theta_logits = theta_raw + physics_bias + learned_mod

        # ================================================================
        # Physical-unit mapping + safety clamps:
        # logits -> absolute units (mm / mm·day^-1)
        # ================================================================

        settings = self.physics
        k_sat = (F.softplus(theta_logits[:, 0:1]) * settings["ksat_scale"]).clamp(
            *settings["ksat_bounds"]
        )
        low, high = settings["capacity_bounds"]
        s_max = low + torch.sigmoid(theta_logits[:, 1:2]) * (high - low)
        c_exp = (
            F.softplus(theta_logits[:, 2:3]) * settings["exponent_scale"] + settings["exponent_offset"]
        ).clamp(*settings["exponent_bounds"])

        theta_phy = torch.cat([k_sat, s_max, c_exp], dim=-1)

        # FiLM parameters
        film = self.film_head(h)
        gamma, beta = torch.chunk(film, 2, dim=-1)
        return theta_phy, gamma, beta


class HPA_UDE_Model(nn.Module):
    """HPA-UDE: static hyper-network + temporal KAN + FiLM backbone + physical ODE."""

    def __init__(
        self,
        static_dim: int = 13,
        dynamic_dim: int = 9,  # 6 meteo + 3 temporal raw [DOY_sin, DOY_cos, Year_norm]
        hidden_dim: Optional[int] = None,
        meteo_dim: int = 6,  # normalized meteorological feature dimensions
        temporal_raw_dim: int = 3,  # raw temporal feature dimensions
        temporal_embed_dim: int = 4,  # temporal KAN embedding output dimensions
        dyn_mean: Optional[torch.Tensor] = None,
        dyn_scale: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        model = load_settings("model")
        physics = model["physics"]
        hidden_dim = model["hidden_dim"] if hidden_dim is None else hidden_dim
        for key in ("ksat_bounds", "capacity_bounds", "exponent_bounds"):
            low, high = physics[key]
            if not 0 < low < high < float("inf"):
                raise ValueError(f"{key} must contain ascending positive finite bounds.")
        for key in ("ksat_scale", "exponent_scale", "maximum_neural_drainage"):
            if not 0 < physics[key] < float("inf"):
                raise ValueError(f"{key} must be positive and finite.")
        if not 0 <= physics["initial_storage_fraction"] <= 1:
            raise ValueError("initial_storage_fraction must be between zero and one.")
        self.initial_storage_fraction = physics["initial_storage_fraction"]
        self.mask_ratio = model["mask_ratio"]
        self.hypernet = GeoHyperNet(static_dim, hidden_dim, physics)
        self.temporal_encoder = TemporalKANEncoder(
            in_dim=temporal_raw_dim,
            hidden_dim=model["temporal_hidden_dim"],
            out_dim=temporal_embed_dim,
        )
        backbone_in_dim = meteo_dim + temporal_embed_dim
        self.backbone = FiLMFluxNN(backbone_in_dim, hidden_dim)
        self.pretrain_head = ReconstructionHead(hidden_dim, meteo_dim)  # reconstruct meteo only
        self.physics_head = PhysicsHead(hidden_dim, physics["maximum_neural_drainage"])
        self.dynamic_dim = dynamic_dim
        self.meteo_dim = meteo_dim
        self.temporal_raw_dim = temporal_raw_dim

        # Residual compensation branch: start near zero so ODE dominates early.
        self.res_weight = nn.Parameter(torch.tensor(float(model["residual_logit_init"])))
        self.residual_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Dynamic normalization statistics for de-normalizing to physical units.
        if dyn_mean is None:
            dyn_mean = torch.zeros(dynamic_dim)
        if dyn_scale is None:
            dyn_scale = torch.ones(dynamic_dim)
        self.register_buffer("dyn_mean", torch.as_tensor(dyn_mean).float())
        self.register_buffer("dyn_scale", torch.as_tensor(dyn_scale).float())

    def set_dyn_stats(self, dyn_mean: torch.Tensor, dyn_scale: torch.Tensor) -> None:
        # Allow updating stats without rebuilding model.
        dyn_mean_t = torch.as_tensor(dyn_mean).float()
        dyn_scale_t = torch.as_tensor(dyn_scale).float()
        if dyn_mean_t.shape[0] != self.dynamic_dim:
            # Tolerant shape handling: pad/truncate to expected dynamic_dim.
            new_mean = torch.zeros(self.dynamic_dim)
            new_scale = torch.ones(self.dynamic_dim)
            min_dim = min(dyn_mean_t.shape[0], self.dynamic_dim)
            new_mean[:min_dim] = dyn_mean_t[:min_dim]
            new_scale[:min_dim] = dyn_scale_t[:min_dim]
            dyn_mean_t = new_mean
            dyn_scale_t = new_scale
        self.dyn_mean.copy_(dyn_mean_t)
        self.dyn_scale.copy_(dyn_scale_t)

    def _mask_inputs(self, x_dyn: torch.Tensor, mask_ratio: float) -> torch.Tensor:
        # Self-supervised masking to simulate missing drivers.
        if mask_ratio <= 0:
            return x_dyn
        mask = torch.rand_like(x_dyn[..., :1]) < mask_ratio
        x_dyn_masked = x_dyn.clone()
        x_dyn_masked[mask.expand_as(x_dyn_masked)] = 0.0
        return x_dyn_masked

    def _integrate_euler(
        self,
        p: torch.Tensor,
        pet: torch.Tensor,
        alpha: torch.Tensor,
        d_nn: torch.Tensor,
        k_sat: torch.Tensor,
        s_max: torch.Tensor,
        s0: torch.Tensor,
        c_exp: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Explicit Euler integration using JIT implementation."""
        k_sat_1d = k_sat.squeeze(-1)
        s_max_1d = s_max.squeeze(-1)
        c_exp_1d = c_exp.squeeze(-1)
        return euler_integrate_jit(p, pet, alpha, d_nn, k_sat_1d, s_max_1d, s0, c_exp_1d)

    def _build_backbone_input(self, x_dyn: torch.Tensor) -> torch.Tensor:
        """Split dynamic inputs into meteo + temporal and encode temporal via KAN."""
        x_meteo = x_dyn[..., : self.meteo_dim]  # (B, T, 6)
        x_temporal_raw = x_dyn[..., self.meteo_dim :]  # (B, T, 3)
        x_temporal_embed = self.temporal_encoder(x_temporal_raw)  # (B, T, 4)
        return torch.cat([x_meteo, x_temporal_embed], dim=-1)

    def forward(
        self,
        x_stat: torch.Tensor,
        x_dyn: torch.Tensor,
        mode: str = "finetune",
        adjoint: bool = False,
        y_initial: Optional[torch.Tensor] = None,
        return_flux: bool = True,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Forward pass in consistent mm / mm·day^-1 units.

        Unit conventions:
          p, pet            mm/day  (de-normalized Pre_lag1/PET_lag1)
          k_sat             mm/day
          s_max             mm
          c_exp             unitless
          s_seq / pred_phy  mm      ODE integration result
          pred_sm           mm      pred_phy + residual correction
          e_act, d_term     mm/day  (flux_terms)

        Args:
            return_flux: return flux_terms for physics losses and diagnostics.

        Returns:
            - pretrain: recon (B, T, meteo_dim)
            - finetune & return_flux=True: (pred_sm, pred_phy, theta_phy, flux_terms)
            - finetune & return_flux=False: (pred_sm, pred_phy, theta_phy)
        """
        # 1) Static hyper-network: physical params + FiLM params
        theta_phy, gamma, beta = self.hypernet(x_stat)
        k_sat = theta_phy[:, 0:1]
        s_max = theta_phy[:, 1:2]
        c_exp = theta_phy[:, 2:3]

        # 2) Pretraining: masked reconstruction of dynamic drivers
        if mode == "pretrain":
            x_meteo = x_dyn[..., : self.meteo_dim]
            x_meteo_masked = self._mask_inputs(x_meteo, mask_ratio=self.mask_ratio)
            # Temporal signals are not masked.
            x_temporal_raw = x_dyn[..., self.meteo_dim :]
            x_temporal_embed = self.temporal_encoder(x_temporal_raw)
            x_backbone_in = torch.cat([x_meteo_masked, x_temporal_embed], dim=-1)
            h = self.backbone(x_backbone_in, gamma, beta)
            recon = self.pretrain_head(h)
            return recon

        # 3) Finetune: build backbone input with temporal KAN encoder
        x_backbone_in = self._build_backbone_input(x_dyn)
        h = self.backbone(x_backbone_in, gamma, beta)
        alpha_et, d_nn = self.physics_head(h)

        # Use lagged precipitation/PET (t-1 affects SM at t)
        # Input order:
        # [Pre, PET, LST, LAI, Pre_lag1, PET_lag1, DOY_sin, DOY_cos, Year_norm]
        p_lag_norm = x_dyn[..., 4]
        pet_lag_norm = x_dyn[..., 5]

        # De-normalize to physical units (mm/day)
        p = p_lag_norm * self.dyn_scale[4] + self.dyn_mean[4]
        pet = pet_lag_norm * self.dyn_scale[5] + self.dyn_mean[5]

        # Hard physical non-negativity for precipitation and PET
        p = F.relu(p)
        pet = F.relu(pet)

        if y_initial is None:
            s0 = self.initial_storage_fraction * s_max.squeeze(-1)
        else:
            s0 = y_initial.reshape(-1)

        if adjoint:
            raise ValueError("Daily conservative integration uses direct autograd; set adjoint=False.")
        s_seq, flux_terms = self._integrate_euler(
            p.float(),
            pet.float(),
            alpha_et.squeeze(-1).float(),
            d_nn.squeeze(-1).float(),
            k_sat.float(),
            s_max.float(),
            s0.float(),
            c_exp.float(),
        )

        # 5) Residual compensation: physics baseline + data-driven correction
        pred_phy = s_seq.unsqueeze(-1)  # (B, T, 1), mm
        res_correction = self.residual_head(h)  # (B, T, 1), mm
        pred_sm = pred_phy + torch.sigmoid(self.res_weight) * res_correction

        # 6) Optional mechanism analysis outputs
        pred_sm = torch.minimum(pred_sm.clamp_min(0), s_max.unsqueeze(1))
        if return_flux:
            return pred_sm, pred_phy, theta_phy, flux_terms

        return pred_sm, pred_phy, theta_phy
