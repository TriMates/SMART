import torch

EPS = 1e-12


class ClusteringMixin:
    def clustering(self, f):
        dist = torch.sum(
            (f.unsqueeze(1) - self.cluster_prototypes.unsqueeze(0)) ** 2,
            dim=-1,
        )
        q = 1.0 / (1.0 + dist)
        q = q / q.sum(dim=-1, keepdim=True)
        return q

    def target_distribution(self, q):
        f_j = q.sum(dim=0, keepdim=True)
        p = (q ** 2) / (f_j + EPS)
        p = p / p.sum(dim=-1, keepdim=True)
        return p
