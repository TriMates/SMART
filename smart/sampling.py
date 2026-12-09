import torch
from torch.nn import functional as F

EPS = 1e-12


class SamplingMixin:
    def sample_normal(self, mean, logvar):
        if self.training:
            std = torch.exp(0.5 * logvar)
            return mean + torch.randn_like(std) * std
        return mean

    def sample_gumbel_softmax(self, alpha):
        if self.training:
            gumbel = -torch.log(-torch.log(torch.rand_like(alpha) + EPS) + EPS)
            logit = (torch.log(alpha + EPS) + gumbel) / self.temperature
            return F.softmax(logit, dim=1)

        one_hot = torch.zeros_like(alpha)
        one_hot.scatter_(1, alpha.argmax(dim=1, keepdim=True), 1)
        return one_hot
