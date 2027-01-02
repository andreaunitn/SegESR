"""
Adversarial loss for the low-bit training (train.py --lambda_gan, roadmap: binary-gan; the discriminator of ADD and of
the one-step SR methods that train with a GAN).

The distillation losses (MSE, LPIPS, features against the full-precision model) pull the student towards the average
of what the teacher would produce and smooth the fine texture: the FID of the 1-bit models is 7-14 points worse than
that of their full-precision base. The adversarial loss compares the outputs with real high-resolution images instead:
a discriminator tells the decoded crops of the student (the same crops the LPIPS sees) from the crops of the ground
truth at the same place, and the student is trained to fool it.

Real crops (train.py --gan_real): gt, the ground truth at the same place (first test, binary-gan: failed, the
discriminator also learns what tells any SR output from a photo, against the distillation towards the teacher, and the
edges of a latent crop decoded alone); teacher, the output of the full-precision model on the same crop decoded the same
way (second test): the discriminator sees only what the low-bit student lost against its teacher, the gap the FID
measures, and the crop edges cancel.

Discriminator: DINOv2 ViT-S/14 frozen (facebook/dinov2-small, preset/models/dinov2-small), the crops resized to
size x size (--gan_size: 224 in the first test, 448 in the second, so that a patch covers about 8 pixels of a 256 crop
instead of 16: the lost texture is fine) and normalized as ImageNet; on the patch tokens of the layers HEAD_LAYERS a
small trainable head
each (spectral-normalized convolutions) gives one logit per patch. Hinge losses: the discriminator minimizes
mean(relu(1 - D(real))) + mean(relu(1 + D(fake))), the student minimizes -mean(D(fake)), averaged over the heads.
After each student step (train.py) the heads take one step on the last fake and real crops given to loss().
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

HEAD_LAYERS = (3, 6, 9, 12)   # hidden states of the 12 blocks of ViT-S
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Head(nn.Module):
    def __init__(self, channels, width=128):
        super().__init__()
        self.net = nn.Sequential(spectral_norm(nn.Conv2d(channels, width, 3, padding=1)), nn.LeakyReLU(0.2),
                                 spectral_norm(nn.Conv2d(width, width, 3, padding=1)), nn.LeakyReLU(0.2),
                                 spectral_norm(nn.Conv2d(width, 1, 1)))

    def forward(self, x):
        return self.net(x)


class Adversarial:
    def __init__(self, path, device="cuda", lr=1e-4, size=224):
        from transformers import Dinov2Model
        self.device, self.size = torch.device(device), size
        self.backbone = Dinov2Model.from_pretrained(path).to(self.device).eval().requires_grad_(False)
        dim = self.backbone.config.hidden_size
        self.heads = nn.ModuleList([Head(dim) for _ in HEAD_LAYERS]).to(self.device)
        self.params = list(self.heads.parameters())
        self.optimizer = torch.optim.Adam(self.params, lr=lr, betas=(0.0, 0.99))
        self.scaler = torch.amp.GradScaler("cuda")
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)
        self.last = None

    def logits(self, x, through_backbone=True):
        """One logit map per head, for images in [-1, 1]; through_backbone: gradients reach x (the student step)."""
        x = F.interpolate((x.float() + 1) / 2, size=(self.size, self.size), mode="bilinear", align_corners=False,
                          antialias=True)
        with torch.autocast("cuda", dtype=torch.float16):
            with torch.set_grad_enabled(through_backbone and torch.is_grad_enabled()):
                hidden = self.backbone(pixel_values=(x - self.mean) / self.std, output_hidden_states=True).hidden_states
            n = self.size // self.backbone.config.patch_size
            out = []
            for layer, head in zip(HEAD_LAYERS, self.heads):
                tokens = hidden[layer][:, 1:]   # patch tokens, without the class token
                out.append(head(tokens.transpose(1, 2).reshape(len(x), -1, n, n)).float())
        return out

    def loss(self, fake, real):
        """Loss of the student for its decoded crops fake (with gradients); keeps fake and real for update()."""
        self.last = (fake.detach(), real.detach())
        return -torch.stack([d.mean() for d in self.logits(fake)]).mean()

    def update(self):
        """One step of the heads on the last crops; returns the discriminator loss."""
        fake, real = self.last
        self.last = None
        loss = torch.stack([F.relu(1 - r).mean() + F.relu(1 + f).mean()
                            for r, f in zip(self.logits(real, False), self.logits(fake, False))]).mean()
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return loss.item()

    def state_dict(self):
        return {"heads": self.heads.state_dict(), "optimizer": self.optimizer.state_dict(),
                "scaler": self.scaler.state_dict()}

    def load_state_dict(self, state):
        self.heads.load_state_dict(state["heads"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scaler.load_state_dict(state["scaler"])
