"""The paper's single recurrent FNO, with checkpoint-compatible parameter names."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .anderson import anderson


class SpectralConv2d(nn.Module):
    def __init__(self, width=32, modes=32):
        super().__init__()
        self.width, self.modes = width, modes
        shape = (width, width, modes, modes)
        self.weights1 = nn.Parameter(torch.empty(shape, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(torch.empty(shape, dtype=torch.cfloat))
        with torch.no_grad():
            self.weights1.copy_((0.5 / width**2) * torch.rand_like(self.weights1))
            self.weights2.copy_((0.5 / width**2) * torch.rand_like(self.weights2))

    def forward(self, x):
        ft = torch.fft.rfft2(x)
        out = torch.zeros(
            x.shape[0],
            self.width,
            x.shape[-2],
            x.shape[-1] // 2 + 1,
            dtype=torch.cfloat,
            device=x.device,
        )
        m = self.modes
        out[:, :, :m, :m] = torch.einsum("bixy,ioxy->boxy", ft[:, :, :m, :m], self.weights1)
        out[:, :, -m:, :m] = torch.einsum("bixy,ioxy->boxy", ft[:, :, -m:, :m], self.weights2)
        return torch.fft.irfft2(out, s=x.shape[-2:])


class BasicBlock(nn.Module):
    def __init__(self, width=32, modes=32):
        super().__init__()
        self.convs = nn.ModuleList([SpectralConv2d(width, modes)])
        self.ws = nn.ModuleList([nn.Conv2d(width, width, 1)])
        # The original implementation resets this convolution a second time.
        with torch.no_grad():
            self.ws[0].reset_parameters()
            self.ws[0].bias.zero_()

    def forward(self, x, conditioning):
        return F.gelu(self.convs[0](x) + self.ws[0](x) + conditioning)


class StackedBasicBlock(nn.Module):
    def __init__(self, width=32, modes=32):
        super().__init__()
        self.deq_block = nn.ModuleList([BasicBlock(width, modes)])

    def forward(self, x, conditioning):
        return self.deq_block[0](x, conditioning)


class MLP2d(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp1 = nn.Conv2d(width, width * 4, 1)
        self.mlp2 = nn.Conv2d(width * 4, 1, 1)

    def forward(self, x):
        return self.mlp2(F.gelu(self.mlp1(x)))


class RecurrentFNO(nn.Module):
    def __init__(self, width=32, modes=32, solver_steps=20):
        super().__init__()
        self.cond_fc = nn.Linear(1, width)
        self.state_fc = nn.Conv2d(1, width, 1)
        self.deq_block = StackedBasicBlock(width, modes)
        self.state_head = MLP2d(width)
        for module in self.modules():
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.state_head.mlp1.weight, std=0.015)
        nn.init.normal_(self.state_head.mlp2.weight, std=0.015)
        self.solver_steps = solver_steps
        self.hook = None
        self._deq_debug_stats = {}

    def reset_deq_debug_stats(self):
        self._deq_debug_stats = {}

    def consume_deq_debug_stats(self):
        result = dict(self._deq_debug_stats)
        self.reset_deq_debug_stats()
        return result

    def sample_state(self, ref, scale=0.5, alpha=3.0, ell=8.0, domain_length=2 * math.pi):
        b, n, m = ref.shape
        kx = 2 * math.pi * torch.fft.fftfreq(n, d=domain_length / (n - 1), device=ref.device)
        ky = 2 * math.pi * torch.fft.fftfreq(m, d=domain_length / (m - 1), device=ref.device)
        kx, ky = torch.meshgrid(kx, ky, indexing="ij")
        k2 = kx * kx + ky * ky
        filt = (torch.exp(-k2 / (2 * ell * ell)) / (1 + k2).pow(alpha / 2)).to(ref.dtype)
        real = torch.randn(b, n, m, device=ref.device, dtype=ref.dtype)
        imag = torch.randn(b, n, m, device=ref.device, dtype=ref.dtype)
        coeff = torch.complex(real, imag)
        coeff[:, 0, 0] = 0
        field = torch.fft.ifft2(coeff * filt.unsqueeze(0)).real
        field = field - field.mean((-2, -1), keepdim=True)
        return scale * (field / (field.std((-2, -1), keepdim=True) + 1e-6))

    def conditioning(self, x):
        return F.pad(self.cond_fc(x).permute(0, 3, 1, 2), [0, 9, 0, 9])

    def step(self, y, cond):
        hidden = self.state_fc(F.pad(y.unsqueeze(1), [0, 9, 0, 9])) + cond
        hidden = self.deq_block(hidden, cond)
        delta = self.state_head(hidden).squeeze(1)[..., :-9, :-9]
        return y + 0.2 * delta

    def _solver_stats(self, result, direction):
        # Historical nstep is the BEST iterate index, not the iteration count.
        self._deq_debug_stats.update(
            {
                f"{direction}_nstep": int(result["nstep"]),
                f"{direction}_threshold": self.solver_steps,
                f"{direction}_hit_max_iter": int(result["nstep"] >= self.solver_steps),
                f"{direction}_prot_break": int(result["prot_break"]),
                f"{direction}_lowest": float(result["lowest"]),
            }
        )

    def forward(
        self,
        x,
        iters=-1,
        latent_init=None,
        latent_init_scale=0.5,
        latent_init_alpha=3.0,
        latent_init_ell=8.0,
        domain_length=2 * math.pi,
        eps=1e-4,
        **unused_legacy_keywords,
    ):
        cond = self.conditioning(x)
        y = (
            latent_init
            if latent_init is not None
            else self.sample_state(
                x[..., 0], latent_init_scale, latent_init_alpha, latent_init_ell, domain_length
            )
        )
        func = lambda state: self.step(state, cond)
        if iters > 0:
            for _ in range(iters):
                y = func(y)
            return y.unsqueeze(-1)
        with torch.no_grad():
            result = anderson(func, y, threshold=self.solver_steps, stop_mode="abs", eps=eps)
            y = result["result"]
            self._solver_stats(result, "forward")
        if not self.training:
            return y.unsqueeze(-1)
        next_y = func(y.requires_grad_())

        def backward_hook(grad):
            if self.hook is not None:
                self.hook.remove()
                if grad.is_cuda:
                    torch.cuda.synchronize(grad.device)
            result = anderson(
                lambda v: torch.autograd.grad(next_y, y, v, retain_graph=True)[0] + grad,
                torch.zeros_like(grad),
                threshold=self.solver_steps,
                stop_mode="abs",
                eps=eps,
            )
            self._solver_stats(result, "backward")
            return result["result"]

        self.hook = next_y.register_hook(backward_hook)
        return next_y.unsqueeze(-1)


def load_model(checkpoint, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = RecurrentFNO().to(device)
    weights = {
        key.replace(".conv0.", ".convs.0.").replace(".w0.", ".ws.0."): value
        for key, value in saved["model"].items()
    }
    model.load_state_dict(weights, strict=True)
    return model.eval(), saved.get("args", {})
