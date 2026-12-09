import torch
from torch.nn import functional as F

EPS = 1e-12


class FusionMixin:
    def fuse(self, c_list, z_list):
        c_stack = torch.stack(c_list, dim=0)
        c_bar = c_stack.mean(dim=0)

        scores = []
        for i in range(self.view_num):
            scores.append(self.quality_mlp(z_list[i]))
        scores = torch.cat(scores, dim=-1)
        weights = F.softmax(scores, dim=-1)

        z_bar = torch.zeros_like(z_list[0])
        for i in range(self.view_num):
            z_bar += weights[:, i:i + 1] * z_list[i]

        c_bar_safe = torch.clamp(c_bar, min=EPS)
        entropy = -torch.sum(c_bar_safe * torch.log(c_bar_safe), dim=-1, keepdim=True)
        gamma = torch.sigmoid(self.lambda_gate * (entropy - self.tau_gate))

        z_norm = F.layer_norm(z_bar, z_bar.shape[-1:])
        f = torch.cat([c_bar, z_norm], dim=-1)

        return f, c_bar, z_bar, gamma, weights
