from torch import nn


def build_differential_heads(view_num, hidden_dim):
    return nn.ModuleList([
        nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim * 3),
        )
        for _ in range(view_num)
    ])


def build_common_heads(view_num, hidden_dim, latent_disc_dim):
    return nn.ModuleList([
        nn.Sequential(
            nn.Linear(hidden_dim, latent_disc_dim),
            nn.BatchNorm1d(latent_disc_dim),
        )
        for _ in range(view_num)
    ])


def build_peculiar_heads(view_num, hidden_dim, latent_cont_dim):
    mu_heads = nn.ModuleList([
        nn.Linear(hidden_dim, latent_cont_dim)
        for _ in range(view_num)
    ])
    logvar_heads = nn.ModuleList([
        nn.Linear(hidden_dim, latent_cont_dim)
        for _ in range(view_num)
    ])
    return mu_heads, logvar_heads
