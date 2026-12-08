"""
neural_ode.py - Physics-Informed Neural ODE Reconstruction & Trajectory Model for 2D MRI.

Continuous-depth counterpart to BJORK's discrete unrolled MoDL:
Evolves the reconstructed complex image x(t) over t in [0, 1] via:
    dx/dt = -alpha * (A^H A x(t) - A^H y) + beta * R_theta(x(t), t)
where:
    - A^H A is the differentiable Toeplitz NUFFT Gram operator (NuSenseGram_om)
    - R_theta(x, t) is a time-conditioned 2D residual CNN denoiser vector field
    - alpha, beta > 0 are learnable physics-regularization balance weights
    - Integration is performed with fixed-step differentiable solvers (euler, midpoint, rk4)

Optionally supports both:
    - traj_mode='bspline' (default): shares SamplingLayerBspline2D with BJORK for controlled
      reconstruction architecture comparison under identical hardware constraints.
    - traj_mode='ode': parameterizes k-space sampling via an ODE dk/dt = gamma * G_phi(t).
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bspline import SamplingLayerBspline2D

try:
    from sys_op import NuSense_om, NuSenseGram_om, Gram_inv
    HAS_SYS_OP = True
except ImportError:
    NuSense_om = None
    NuSenseGram_om = None
    Gram_inv = None
    HAS_SYS_OP = False


def odeint_fixed(func, y0, t_span=(0.0, 1.0), num_steps=4, method="rk4"):
    """
    Fixed-step differentiable ODE integrator in pure PyTorch.

    Args:
        func: Callable f(t, y) returning dy/dt with the same shape and dtype as y.
        y0 (Tensor): Initial state at t_span[0].
        t_span (tuple): Integration interval (t0, t1).
        num_steps (int): Number of integration steps (>= 1).
        method (str): One of {'euler', 'midpoint', 'rk4'}.

    Returns:
        Tensor: State y(t1) at the end of integration.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")

    t0, t1 = float(t_span[0]), float(t_span[1])
    dt = (t1 - t0) / float(num_steps)
    y = y0
    method = method.lower()

    for step in range(num_steps):
        t = t0 + step * dt
        if method == "euler":
            y = y + dt * func(t, y)
        elif method == "midpoint":
            k1 = func(t, y)
            k2 = func(t + 0.5 * dt, y + 0.5 * dt * k1)
            y = y + dt * k2
        elif method == "rk4":
            k1 = func(t, y)
            k2 = func(t + 0.5 * dt, y + 0.5 * dt * k1)
            k3 = func(t + 0.5 * dt, y + 0.5 * dt * k2)
            k4 = func(t + dt, y + dt * k3)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        else:
            raise ValueError(f"Unsupported ODE solver '{method}'. Choose from euler, midpoint, rk4.")
    return y


class TimeConditionedDenoiser2D(nn.Module):
    """
    Time-conditioned 2D residual CNN vector field R_theta(x, t) for continuous-depth MRI ODEs.
    Operates on 2-channel (Real, Imag) tensors and conditions on scalar integration time t in [0, 1]
    via both an appended time channel and FiLM scale/shift modulation.
    """

    def __init__(self, in_channels=2, num_filters=64, num_layers=5):
        super(TimeConditionedDenoiser2D, self).__init__()
        if num_layers < 2:
            raise ValueError(f"num_layers must be >= 2, got {num_layers}")

        self.in_conv = nn.Conv2d(in_channels + 1, num_filters, kernel_size=3, padding=1, bias=True)
        self.act = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        self.time_mlp = nn.Sequential(
            nn.Linear(1, num_filters),
            nn.SiLU(),
            nn.Linear(num_filters, 2 * num_filters),
        )

        hidden_layers = []
        for _ in range(num_layers - 2):
            hidden_layers.append(nn.Conv2d(num_filters, num_filters, kernel_size=3, padding=1, bias=True))
            hidden_layers.append(nn.LeakyReLU(negative_slope=0.2, inplace=True))
        self.hidden = nn.Sequential(*hidden_layers)

        self.out_conv = nn.Conv2d(num_filters, in_channels, kernel_size=3, padding=1, bias=True)
        # Small final initialization keeps early-epoch ODE integration well-conditioned
        nn.init.normal_(self.out_conv.weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.out_conv.bias)

    def forward(self, x, t):
        b, _, h, w = x.shape
        t_val = torch.as_tensor(t, dtype=x.dtype, device=x.device).reshape(1, 1)
        t_map = t_val.view(1, 1, 1, 1).expand(b, 1, h, w)

        feat = self.act(self.in_conv(torch.cat([x, t_map], dim=1)))
        gamma, beta = self.time_mlp(t_val).chunk(2, dim=-1)
        feat = feat * (1.0 + gamma.view(1, -1, 1, 1)) + beta.view(1, -1, 1, 1)
        feat = self.hidden(feat)
        return self.out_conv(feat)


class ODESamplingLayer2D(nn.Module):
    """
    Continuous-time ODE trajectory parameterization:
        dk/dt = gamma * G_phi(t)
    Parameterizes gradient waveforms G_phi at smooth temporal knots (interpolated linearly)
    and integrates k-space positions over the readout interval.
    """

    def __init__(
        self,
        num_shots,
        nfe,
        decim=4,
        gamma=4.2576e+03,
        dt=4e-6,
        res=0.1,
        init_traj=None,
        ndims=2,
        device=None,
    ):
        super(ODESamplingLayer2D, self).__init__()
        self.nfe = nfe
        self.num_kernels = max(2, nfe // decim)
        self.ndims = ndims
        self.num_shots = num_shots
        self.kmax = 1.0 / res
        self.gamma = gamma
        self.dt = dt
        self.device = torch.device(device) if device is not None else (
            torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
        )

        # Resolve initial trajectory in [-pi, pi]
        if isinstance(init_traj, str):
            traj_ref = np.load(init_traj)
        elif isinstance(init_traj, np.ndarray):
            traj_ref = init_traj
        elif isinstance(init_traj, torch.Tensor):
            traj_ref = init_traj.detach().cpu().numpy()
        elif init_traj is None:
            angles = np.linspace(0, np.pi, self.num_shots, endpoint=False)
            radii = np.linspace(-np.pi, np.pi, self.nfe)
            traj_ref = np.zeros((self.ndims, self.num_shots, self.nfe))
            for s in range(self.num_shots):
                traj_ref[0, s, :] = radii * np.cos(angles[s])
                traj_ref[1, s, :] = radii * np.sin(angles[s])
        else:
            raise ValueError(f"Unsupported init_traj format: {type(init_traj)}")

        if len(traj_ref.shape) == 2:
            traj_ref = np.reshape(traj_ref, (self.ndims, self.num_shots, self.nfe))

        # Convert [-pi, pi] -> physical k-space [cycle/cm]
        traj_phys = traj_ref / np.pi * self.kmax / 2.0
        k0 = torch.tensor(traj_phys[:, :, 0:1], dtype=torch.float32, device=self.device)
        self.register_buffer("k0", k0)

        # Target physical gradient G = (1 / gamma) * dk/dt subsampled at control knots
        dk_dt = np.gradient(traj_phys, self.dt, axis=-1) / self.gamma
        knot_idx = np.linspace(0, self.nfe - 1, self.num_kernels).round().astype(int)
        grad_init = torch.tensor(dk_dt[:, :, knot_idx], dtype=torch.float32, device=self.device)
        self.grad_knots = nn.Parameter(grad_init)

    def forward(self, nbatch=1):
        # Interpolate gradient knots to full readout grid [ndims, num_shots, nfe]
        grad_full = F.interpolate(
            self.grad_knots,
            size=self.nfe,
            mode="linear",
            align_corners=True,
        )
        # Trapezoidal ODE integration: k(t_i) = k0 + gamma * integral G(t) dt
        avg_grad = 0.5 * (grad_full[:, :, :-1] + grad_full[:, :, 1:])
        increments = self.gamma * self.dt * avg_grad
        zeros = torch.zeros_like(self.k0)
        traj_phys = self.k0 + torch.cat([zeros, torch.cumsum(increments, dim=-1)], dim=-1)

        slew = (grad_full[:, :, :-1] - grad_full[:, :, 1:]) / self.dt
        traj_om = (traj_phys / self.kmax * 2.0 * np.pi).reshape(self.ndims, self.num_shots * self.nfe).unsqueeze(0)
        if isinstance(nbatch, int) and nbatch > 1:
            traj_om = traj_om.repeat(nbatch, 1, 1)

        return traj_om, grad_full, slew


class NeuralODEMRI(nn.Module):
    """
    Physics-Informed Neural ODE Joint Reconstruction & Trajectory Optimization Model.

    API-compatible with BjorkMoDL so both models share training, testing, and comparison pipelines.
    """

    def __init__(
        self,
        num_shots=16,
        nfe=512,
        decim=4,
        ode_steps=4,
        ode_method="rk4",
        MODLtol=1e-4,
        noise_level=0.0,
        grid_size=2.0,
        numpoints=6,
        g_max=4.0,
        s_max=15000.0,
        init_traj=None,
        device=None,
        denoiser_filters=64,
        denoiser_layers=5,
        traj_mode="bspline",
        freeze_traj=False,
    ):
        super(NeuralODEMRI, self).__init__()
        self.ode_steps = ode_steps
        self.ode_method = ode_method
        self.MODLtol = MODLtol
        self.noise_level = noise_level
        self.grid_size = grid_size
        self.numpoints = numpoints
        self.g_max = g_max
        self.s_max = s_max
        self.traj_mode = traj_mode
        self.freeze_traj = freeze_traj

        if traj_mode == "bspline":
            self.netSampling = SamplingLayerBspline2D(
                num_shots=num_shots,
                nfe=nfe,
                decim=decim,
                init_traj=init_traj,
                device=device,
            )
        elif traj_mode == "ode":
            self.netSampling = ODESamplingLayer2D(
                num_shots=num_shots,
                nfe=nfe,
                decim=decim,
                init_traj=init_traj,
                device=device,
            )
        else:
            raise ValueError(f"Unsupported traj_mode '{traj_mode}'. Choose 'bspline' or 'ode'.")

        if freeze_traj:
            for p in self.netSampling.parameters():
                p.requires_grad_(False)

        self.netG_I = TimeConditionedDenoiser2D(
            in_channels=2,
            num_filters=denoiser_filters,
            num_layers=denoiser_layers,
        )

        # Learnable positive balancing weights (via softplus)
        self.raw_alpha = nn.Parameter(torch.tensor(0.0))
        self.raw_beta = nn.Parameter(torch.tensor(0.0))

    def forward(self, Ireal, smap, is_train=True):
        """
        Forward pass solving the physics-informed reconstruction ODE from t=0 to t=1.
        """
        if not HAS_SYS_OP:
            raise ImportError(
                "NuSense_om, NuSenseGram_om, and Gram_inv require MIRTorch. "
                "Please run in an environment with MIRTorch installed (e.g. on PARAM Rudra)."
            )

        nbatch = Ireal.shape[0]
        ktraj, grad, slew = self.netSampling(nbatch)
        if self.freeze_traj:
            ktraj = ktraj.detach()

        # Forward NUFFT A and Toeplitz Gram operator A^H A
        A = NuSense_om(
            smap,
            ktraj,
            grid_size=self.grid_size,
            norm="ortho",
            numpoints=self.numpoints,
        )
        AHA = NuSenseGram_om(
            smap,
            ktraj,
            grid_size=self.grid_size,
            norm="ortho",
            numpoints=self.numpoints,
        )

        # Synthesize undersampled k-space measurements
        kunder = A * Ireal
        if is_train and self.noise_level > 0.0:
            noise = torch.randn_like(kunder) * torch.max(torch.abs(kunder)) * self.noise_level
            kunder = kunder + noise

        # Adjoint image A^H y
        Iunder = A.H * kunder

        # Initial QWLS estimate x(0) = (A^H A + 0.001 I)^(-1) A^H y
        P0 = Gram_inv(
            smap,
            ktraj,
            lambd=0.001,
            tol=self.MODLtol,
            max_iter=12,
            norm="ortho",
            numpoints=self.numpoints,
            grid_size=self.grid_size,
            alert=False,
        )
        x0 = P0 * Iunder

        alpha = F.softplus(self.raw_alpha)
        beta = F.softplus(self.raw_beta)

        def ode_rhs(t, x_complex):
            dc_grad = AHA * x_complex - Iunder
            real_in = torch.view_as_real(x_complex.squeeze(1)).permute(0, 3, 1, 2).contiguous()
            reg_real = self.netG_I(real_in, t)
            reg_complex = torch.view_as_complex(
                reg_real.permute(0, 2, 3, 1).contiguous()
            ).unsqueeze(1)
            return -alpha * dc_grad + beta * reg_complex

        x_final = odeint_fixed(
            ode_rhs,
            x0,
            t_span=(0.0, 1.0),
            num_steps=self.ode_steps,
            method=self.ode_method,
        )

        return {
            "recon": x_final,
            "Iunder": Iunder,
            "ktraj": ktraj,
            "grad": grad,
            "slew": slew,
        }

    def compute_hardware_loss(self, grad, slew):
        """
        Compute gradient and slew rate constraint violations as penalty losses.
        """
        loss_grad = torch.mean(torch.relu(torch.abs(grad) - self.g_max) ** 2)
        loss_slew = torch.mean(torch.relu(torch.abs(slew) - self.s_max) ** 2)
        return loss_grad, loss_slew

    def compute_loss(self, output, Ireal, lambda_grad=1e-3, lambda_slew=1e-4):
        """
        Compute total loss combining reconstruction loss (L1 + 0.1*L2) and hardware penalties.
        """
        recon = output["recon"]
        grad = output["grad"]
        slew = output["slew"]

        diff = recon - Ireal
        l1_loss = torch.mean(torch.abs(diff))
        l2_loss = torch.mean(torch.abs(diff) ** 2)
        recon_loss = l1_loss + 0.1 * l2_loss

        loss_grad, loss_slew = self.compute_hardware_loss(grad, slew)
        total_loss = recon_loss + lambda_grad * loss_grad + lambda_slew * loss_slew

        return {
            "total_loss": total_loss,
            "recon_loss": recon_loss,
            "l1_loss": l1_loss,
            "l2_loss": l2_loss,
            "grad_loss": loss_grad,
            "slew_loss": loss_slew,
        }
