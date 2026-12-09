"""Learned free-motion calibration: a GRU that identifies an arm's torque
errors from a few seconds of free motion, with no contact labels.

In free motion the true contact torque is zero, so whatever the rigid-body
estimate reads there IS the arm's model error (friction, torque-sensor gain
and offset, mass error). That gives labels for free. Per arm:

  context  the calibration motion (the GRU reads it)
  target   later free motion of the same arm (approach and settle above
           the socket), which the GRU never sees

The GRU outputs, per joint, the coefficients of the same error model the
least-squares calibration fits,
    error_j = c1 tau_motor + c2 + c3 qdot + c4 tanh(qdot / v0),
and is trained across many simulated arms so that those coefficients
predict the error on the target segment. So it is the least-squares
calibration with a prior learned across arms, and it extrapolates into
contact the same (linear) way.
"""
import numpy as np
import torch
from torch import nn

import config

N = config.N_ARM
P = config.INSERTION["policy"]
NF = 4  # error-model features per joint


def id_features(tau_m, qvel):
    """T x N x 4, the least-squares calibration's features."""
    return np.stack([tau_m, np.ones_like(tau_m), qvel, np.tanh(qvel / P["id_vel_scale"])], axis=-1)


def gru_inputs(tau_m, qvel, resid):
    """T x (N * 5): per joint the error-model features and the rigid-body residual."""
    return np.concatenate([id_features(tau_m, qvel).reshape(len(tau_m), -1), resid], axis=1)


class SeqCal(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.gru = nn.GRU(N * 5, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, N * NF))
        self.register_buffer("x_mu", torch.zeros(N * 5))
        self.register_buffer("x_sd", torch.ones(N * 5))
        self.register_buffer("c_sd", torch.ones(N * NF))

    def coefficients(self, x):
        """x: B x T x (N*5) raw inputs -> B x N x 4 coefficients."""
        h, _ = self.gru((x - self.x_mu) / self.x_sd)
        return (self.head(h[:, -1]) * self.c_sd).view(-1, N, NF)

    @staticmethod
    def apply(coef, feats):
        """coef B x N x 4, feats B x T x N x 4 -> predicted error B x T x N."""
        return torch.einsum("bnf,btnf->btn", coef, feats)


def fit_ls(feats, resid, lam):
    """Per-joint ridge least squares, as in Trial.calibrate: feats T x N x 4, resid T x N."""
    out = np.zeros((N, NF))
    for j in range(N):
        A = feats[:, j]
        out[j] = np.linalg.solve(A.T @ A + lam * np.eye(NF), A.T @ resid[:, j])
    return out


def train(context, target, epochs=300, seed=0, lr=2e-3, verbose=True):
    """context / target: lists of dicts with tau_m, qvel, resid (T x N) per arm.
    Returns a trained SeqCal."""
    torch.manual_seed(seed)
    Xc = torch.tensor(np.stack([gru_inputs(c["tau_m"], c["qvel"], c["resid"]) for c in context]), dtype=torch.float32)
    Fc = torch.tensor(np.stack([id_features(c["tau_m"], c["qvel"]) for c in context]), dtype=torch.float32)
    Rc = torch.tensor(np.stack([c["resid"] for c in context]), dtype=torch.float32)
    Ft = torch.tensor(np.stack([id_features(t["tau_m"], t["qvel"]) for t in target]), dtype=torch.float32)
    Rt = torch.tensor(np.stack([t["resid"] for t in target]), dtype=torch.float32)
    model = SeqCal()
    flat = Xc.reshape(-1, Xc.shape[-1])
    model.x_mu.copy_(flat.mean(0))
    model.x_sd.copy_(flat.std(0).clamp_min(1e-3))
    # scale the outputs like the least-squares coefficients across arms
    ls = np.stack([fit_ls(id_features(c["tau_m"], c["qvel"]), c["resid"], P["id_ridge"]) for c in context])
    model.c_sd.copy_(torch.tensor(ls.reshape(len(ls), -1).std(0).clip(1e-3), dtype=torch.float32))
    n = len(Xc)
    n_val = max(1, n // 10)
    perm = torch.randperm(n)
    tr_idx, va_idx = perm[n_val:], perm[:n_val]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state = np.inf, None

    def loss_fn(idx):
        coef = model.coefficients(Xc[idx])
        lt = ((SeqCal.apply(coef, Ft[idx]) - Rt[idx]) ** 2).mean()
        lc = ((SeqCal.apply(coef, Fc[idx]) - Rc[idx]) ** 2).mean()
        return lt + 0.5 * lc, lt

    for ep in range(epochs):
        model.train()
        for b in torch.split(tr_idx[torch.randperm(len(tr_idx))], 64):
            opt.zero_grad()
            loss, _ = loss_fn(b)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            _, vt = loss_fn(va_idx)
        if vt.item() < best:
            best, best_state = vt.item(), {k: v.clone() for k, v in model.state_dict().items()}
        if verbose and ep % 25 == 0:
            print(f"  epoch {ep:3d}: validation target RMSE {np.sqrt(vt.item()):.3f} N·m")
    model.load_state_dict(best_state)
    model.eval()
    return model


def predict_coefficients(model, tau_m, qvel, resid):
    with torch.no_grad():
        x = torch.tensor(gru_inputs(tau_m, qvel, resid)[None], dtype=torch.float32)
        return model.coefficients(x)[0].numpy().astype(np.float64)
