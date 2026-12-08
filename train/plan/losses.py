import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import OFFICIAL_DENOMS
from .physics import dewpoint_magnus_torch


class ThermoPhysicsLoss(nn.Module):
    """
    Skill-aligned loss for (RH, T) with optional Magnus-Tetens dew-point consistency
    and spatial thermal gradient matching.
    """

    def __init__(self, lambda_td: float = 0.03, lambda_grad_t: float = 0.04):
        super().__init__()
        self.lambda_td = float(lambda_td)
        self.lambda_grad_t = float(lambda_grad_t)
        self.denom_rh = OFFICIAL_DENOMS["RH"]
        self.denom_t = OFFICIAL_DENOMS["T"]

    def forward(
        self,
        pred_norm: torch.Tensor,
        td_aux_norm: torch.Tensor,
        base_phys: torch.Tensor,
        res_sd: torch.Tensor,
        true_phys: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> torch.Tensor:
        w = sample_weights / (sample_weights.mean() + 1e-8)

        pred_phys = base_phys + pred_norm * res_sd
        pred_rh = pred_phys[..., 0]
        pred_t = pred_phys[..., 1]
        true_rh = true_phys[..., 0]
        true_t = true_phys[..., 1]

        e_rh = (pred_rh - true_rh) / self.denom_rh
        e_t = (pred_t - true_t) / self.denom_t

        mse_rh = ((e_rh * e_rh).mean(dim=(1, 2)) * w).mean()
        mse_t = ((e_t * e_t).mean(dim=(1, 2)) * w).mean()
        rmse_rh = torch.sqrt(mse_rh + 1e-6)
        rmse_t = torch.sqrt(mse_t + 1e-6)

        loss = 0.75 * 0.5 * (rmse_rh + rmse_t) + 0.25 * 0.5 * (mse_rh + mse_t)

        if self.lambda_td > 0.0:
            td_true = dewpoint_magnus_torch(true_t, true_rh)
            td_implied = dewpoint_magnus_torch(pred_t, pred_rh)
            td_base = dewpoint_magnus_torch(base_phys[..., 1], base_phys[..., 0])
            td_aux = td_base + td_aux_norm * 2.0

            l_imp = F.smooth_l1_loss((td_implied - td_true) / 2.0, torch.zeros_like(td_true), beta=0.5)
            l_aux = F.smooth_l1_loss((td_aux - td_true) / 2.0, torch.zeros_like(td_true), beta=0.5)
            loss = loss + self.lambda_td * 0.5 * (l_imp + l_aux)

        if self.lambda_grad_t > 0.0:
            dr_pred = (pred_t[:, 1:, :] - pred_t[:, :-1, :]) / self.denom_t
            dr_true = (true_t[:, 1:, :] - true_t[:, :-1, :]) / self.denom_t
            dc_pred = (pred_t[:, :, 1:] - pred_t[:, :, :-1]) / self.denom_t
            dc_true = (true_t[:, :, 1:] - true_t[:, :, :-1]) / self.denom_t
            l_grad = 0.5 * (
                F.smooth_l1_loss(dr_pred, dr_true, beta=0.5)
                + F.smooth_l1_loss(dc_pred, dc_true, beta=0.5)
            )
            loss = loss + self.lambda_grad_t * l_grad

        return loss


class WindPhysicsLoss(nn.Module):
    """
    Skill-aligned loss for (U, V) with optional vector wind-speed magnitude
    and spatial divergence/vorticity matching.
    """

    def __init__(self, lambda_speed: float = 0.05, lambda_div_vort: float = 0.02):
        super().__init__()
        self.lambda_speed = float(lambda_speed)
        self.lambda_div_vort = float(lambda_div_vort)
        self.denom_u = OFFICIAL_DENOMS["U"]
        self.denom_v = OFFICIAL_DENOMS["V"]

    def forward(
        self,
        pred_norm: torch.Tensor,
        base_phys: torch.Tensor,
        res_sd: torch.Tensor,
        true_phys: torch.Tensor,
        sample_weights: torch.Tensor,
    ) -> torch.Tensor:
        w = sample_weights / (sample_weights.mean() + 1e-8)

        pred_phys = base_phys + pred_norm * res_sd
        pred_u = pred_phys[..., 0]
        pred_v = pred_phys[..., 1]
        true_u = true_phys[..., 0]
        true_v = true_phys[..., 1]

        e_u = (pred_u - true_u) / self.denom_u
        e_v = (pred_v - true_v) / self.denom_v

        mse_u = ((e_u * e_u).mean(dim=(1, 2)) * w).mean()
        mse_v = ((e_v * e_v).mean(dim=(1, 2)) * w).mean()
        rmse_u = torch.sqrt(mse_u + 1e-6)
        rmse_v = torch.sqrt(mse_v + 1e-6)

        loss = 0.75 * 0.5 * (rmse_u + rmse_v) + 0.25 * 0.5 * (mse_u + mse_v)

        if self.lambda_speed > 0.0:
            spd_pred = torch.sqrt(pred_u * pred_u + pred_v * pred_v + 1e-4)
            spd_true = torch.sqrt(true_u * true_u + true_v * true_v + 1e-4)
            e_spd = (spd_pred - spd_true) / 2.4
            mse_spd = ((e_spd * e_spd).mean(dim=(1, 2)) * w).mean()
            loss = loss + self.lambda_speed * torch.sqrt(mse_spd + 1e-6)

        if self.lambda_div_vort > 0.0:
            # WRF convention: +row = north (+y), +col = east (+x)
            du_dx_p = pred_u[:, :-1, 1:] - pred_u[:, :-1, :-1]
            dv_dy_p = pred_v[:, 1:, :-1] - pred_v[:, :-1, :-1]
            dv_dx_p = pred_v[:, :-1, 1:] - pred_v[:, :-1, :-1]
            du_dy_p = pred_u[:, 1:, :-1] - pred_u[:, :-1, :-1]

            du_dx_t = true_u[:, :-1, 1:] - true_u[:, :-1, :-1]
            dv_dy_t = true_v[:, 1:, :-1] - true_v[:, :-1, :-1]
            dv_dx_t = true_v[:, :-1, 1:] - true_v[:, :-1, :-1]
            du_dy_t = true_u[:, 1:, :-1] - true_u[:, :-1, :-1]

            div_p, div_t = (du_dx_p + dv_dy_p) / 2.4, (du_dx_t + dv_dy_t) / 2.4
            vort_p, vort_t = (dv_dx_p - du_dy_p) / 2.4, (dv_dx_t - du_dy_t) / 2.4
            l_dv = 0.5 * (
                F.smooth_l1_loss(div_p, div_t, beta=0.5)
                + F.smooth_l1_loss(vort_p, vort_t, beta=0.5)
            )
            loss = loss + self.lambda_div_vort * l_dv

        return loss
