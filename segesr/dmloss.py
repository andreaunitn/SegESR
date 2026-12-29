"""
Distribution matching for the low-bit training (train.py --lambda_dm, roadmap: binary-dmloss; idea of DMQuant, the
variational score distillation of OSEDiff and DMD).

Two score models judge the output latents x0 of the student (the result of the one step, before the VAE decoder):
the real score, Stable Diffusion 2.1 frozen (what natural images look like), and the fake score, the same UNet with a
small LoRA on the attention projections, trained alongside on the outputs of the student (what the student produces).
Both see the empty prompt of inference. For a random timestep t in [t_min, t_max] the output is noised,
x_t = sqrt(a_t) x0 + sqrt(1 - a_t) eps, and each score predicts x0 back; the gradient on x0 is

    g = (x0_fake - x0_real) / mean|x0 - x0_real|     (per image, the normalization of DMD)

applied through the loss 0.5 * mean((x0 - sg[x0 - g])^2), whose gradient is g / N: descending it moves the outputs
towards what the real score expects and away from what the fake score has learned of the student. After each
student step the fake LoRA takes one denoising step (MSE on the noise, timestep in [0, 1000)) on the same outputs.

Both scores share one UNet in fp16 (the LoRA switched on or off), on their own GPU when there is a second one
(train.py: the last visible GPU), so that the student keeps its memory. Tensors move between the two GPUs through the CPU (to_device): on the cluster nodes the direct GPU-to-GPU copies
(P2P) arrive corrupted although CUDA reports peer access (99 of 100 copies on node124, 29 Dec), which gave NaN.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

LORA_TARGETS = ("to_q", "to_k", "to_v", "to_out.0")


def to_device(t, device):
    """t on device; between two GPUs through the CPU (see the docstring: the direct copies are not reliable here)."""

    device = torch.device(device)
    if t.device == device:
        return t
    if t.device.type == "cuda" and device.type == "cuda":
        t = t.cpu()
    return t.to(device)


class Flag:
    on = False


class LoRALinear(nn.Module):
    """A frozen Linear plus up(down(x)), added only while flag.on; up starts at zero (no change at the start), down
    as an nn.Linear (uniform, about 1 / sqrt(in) in scale: larger values overflow fp16 once up has moved)."""

    def __init__(self, base, rank, flag):
        super().__init__()
        self.base, self.flag = base, flag
        dev = base.weight.device
        self.down = nn.Linear(base.in_features, rank, bias=False, device=dev)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=dev)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x, *args, **kwargs):   # diffusers may pass a LoRA scale: not ours
        y = self.base(x)
        if self.flag.on:
            y = y + self.up(self.down(x.to(self.down.weight.dtype))).to(y.dtype)
        return y


def add_lora(unet, rank, flag):
    """LoRALinear on every attention projection of the UNet; returns the LoRA parameters (fp32)."""

    targets = [n for n, m in unet.named_modules() if isinstance(m, nn.Linear) and n.endswith(LORA_TARGETS)]
    params = []
    for name in targets:
        parent, _, child = name.rpartition(".")
        owner = unet.get_submodule(parent)
        lora = LoRALinear(getattr(owner, child), rank, flag)
        setattr(owner, child, lora)
        params += [lora.down.weight, lora.up.weight]
    if not params:
        raise ValueError("no attention projections found for the LoRA of the fake score")
    return params


class DistributionMatching:
    def __init__(self, unet, alphas_cumprod, device, rank=4, lr=1e-4, t_min=20, t_max=980):
        self.device, self.t_min, self.t_max = torch.device(device), t_min, t_max
        self.unet = unet.to(self.device).requires_grad_(False)
        self.flag = Flag()
        self.params = add_lora(self.unet, rank, self.flag)
        for p in self.params:
            p.requires_grad_(True)
        self.ac = alphas_cumprod.to(self.device, torch.float32)
        self.optimizer = torch.optim.Adam(self.params, lr=lr, betas=(0.9, 0.999))
        self.scaler = torch.amp.GradScaler(self.device.type, enabled=self.device.type == "cuda")
        self.last, self.skipped = None, 0

    @classmethod
    def from_pretrained(cls, sd_path, device, **kw):
        from diffusers import DDPMScheduler, UNet2DConditionModel
        unet = UNet2DConditionModel.from_pretrained(sd_path, subfolder="unet", torch_dtype=torch.float16)
        sched = DDPMScheduler.from_pretrained(sd_path, subfolder="scheduler")
        if sched.config.prediction_type != "epsilon":
            raise SystemExit(f"{sd_path}: the scores are read as noise predictions, not {sched.config.prediction_type}")
        return cls(unet, sched.alphas_cumprod, device, **kw)

    def eps(self, x_t, t, prompt, fake):
        self.flag.on = fake
        try:
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
                return self.unet(x_t, t, encoder_hidden_states=prompt.expand(len(x_t), -1, -1)).sample.float()
        finally:
            self.flag.on = False

    def noised(self, x, t):
        a = self.ac[t].view(-1, 1, 1, 1)
        noise = torch.randn_like(x)
        return a.sqrt() * x + (1 - a).sqrt() * noise, noise, a

    def gradient(self, x, prompt):
        """g of the docstring for the output latents x (no gradient), on the device of the scores."""

        t = torch.randint(self.t_min, self.t_max, (len(x),), device=self.device)
        x_t, _, a = self.noised(x, t)
        with torch.no_grad():
            x0_real = (x_t - (1 - a).sqrt() * self.eps(x_t, t, prompt, False)) / a.sqrt()
            x0_fake = (x_t - (1 - a).sqrt() * self.eps(x_t, t, prompt, True)) / a.sqrt()
        w = 1.0 / (x - x0_real).abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
        g = (x0_fake - x0_real) * w
        finite = torch.isfinite(g).flatten(1).all(1).view(-1, 1, 1, 1)   # an overflowing image gets no gradient
        return torch.where(finite, g, torch.zeros_like(g))

    def loss(self, x0, prompt):
        """Distribution-matching loss of the student outputs x0 (with gradients, on the student device)."""

        x = to_device(x0.detach().float(), self.device)
        self.last = x
        g = self.gradient(x, to_device(prompt, self.device))
        target = to_device(x - g, x0.device)
        return 0.5 * F.mse_loss(x0.float(), target)

    def update_fake(self, prompt):
        """One denoising step of the fake LoRA on the last outputs given to loss(); returns its loss."""

        x = self.last
        t = torch.randint(0, len(self.ac), (len(x),), device=self.device)
        x_t, noise, _ = self.noised(x, t)
        loss = F.mse_loss(self.eps(x_t, t, to_device(prompt, self.device), True), noise)
        if not torch.isfinite(loss):   # skipped; the GradScaler would skip it too, but not its forward pass
            self.skipped += 1
            return float("nan")
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return loss.item()

    def state_dict(self):
        return {"lora": [p.detach().cpu() for p in self.params], "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict()}

    def load_state_dict(self, state):
        with torch.no_grad():
            for p, v in zip(self.params, state["lora"], strict=True):
                p.copy_(v)
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
