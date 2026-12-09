import torch
from torch import nn
from torch.nn import functional as F

from .backbones import (
    build_conv_decoder,
    build_conv_encoder,
    build_fc_decoder,
    build_fc_encoder,
)
from .clustering import ClusteringMixin
from .fusion import FusionMixin
from .heads import (
    build_common_heads,
    build_differential_heads,
    build_peculiar_heads,
)
from .sampling import SamplingMixin


class SMART(SamplingMixin, FusionMixin, ClusteringMixin, nn.Module):
    """SMART: a multi-view variational model with differential disentanglement."""

    def __init__(self,
                 img_size,
                 latent_spec,
                 temperature=0.67,
                 use_cuda=False,
                 view_num=2,
                 noise_ratio=0.1,
                 filters=None,
                 fc_hidden_dims=None,
                 view_dims=None,
                 lambda_gate=10.0,
                 tau_gate=0.7):
        super().__init__()

        if len(img_size) == 1:
            net_type = 'F'
        elif len(img_size) == 3:
            net_type = 'C'
        else:
            raise ValueError("img_size should be (D,) or (C, H, W), got {}".format(img_size))

        self.use_cuda = use_cuda
        self.img_size = img_size
        self.view_num = view_num
        self.Net = net_type
        self.latent_spec = latent_spec
        self.temperature = temperature
        self.noise_ratio = noise_ratio

        self.is_continuous = 'cont' in latent_spec
        self.is_discrete = 'disc' in latent_spec
        self.latent_cont_dim = latent_spec['cont'] if self.is_continuous else 0
        self.latent_disc_dim = latent_spec['disc'][0] if self.is_discrete else 0
        self.num_disc_latents = len(latent_spec['disc']) if self.is_discrete else 0
        self.latent_dim = self.latent_cont_dim + self.latent_disc_dim

        self.SMARTLatent_spec = {}
        for i in range(self.view_num):
            self.SMARTLatent_spec['cont' + str(i + 1)] = latent_spec['cont']
            self.SMARTLatent_spec['disc' + str(i + 1)] = latent_spec['disc'][0]

        if filters is None:
            filters = [32, 64, 128, 256]
        if fc_hidden_dims is None:
            fc_hidden_dims = [500, 500, 2000, 256]

        hidden_dim = filters[3] if net_type == 'C' else fc_hidden_dims[-1]
        self._hidden_dim = hidden_dim

        if net_type == 'C':
            self.num_pixels = [img_size[0] * img_size[1] * img_size[2]] * view_num
        else:
            if view_dims is None:
                view_dims = [img_size[0]] * view_num
            self._view_dims = view_dims
            self.num_pixels = list(view_dims)

        self.encoders, self.decoders = self._build_view_backbones(
            img_size, filters, fc_hidden_dims, view_dims, hidden_dim
        )

        self.diff_attention = build_differential_heads(view_num, hidden_dim)
        self.common_heads = build_common_heads(view_num, hidden_dim, self.latent_disc_dim)
        self.peculiar_mu_heads, self.peculiar_logvar_heads = build_peculiar_heads(
            view_num, hidden_dim, self.latent_cont_dim
        )

        self.quality_mlp = nn.Sequential(
            nn.Linear(self.latent_cont_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

        self.z_to_c = nn.Sequential(
            nn.Linear(self.latent_cont_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.latent_disc_dim),
        )
        self.z_fuse_logit_scale = nn.Parameter(torch.tensor(-3.0))
        self.lambda_gate = nn.Parameter(torch.tensor(float(lambda_gate)))
        self.tau_gate = nn.Parameter(torch.tensor(float(tau_gate)))
        self.z_residual = nn.Sequential(
            nn.Linear(self.latent_cont_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.latent_cont_dim),
            nn.Tanh(),
        )
        self.res_alpha = nn.Parameter(torch.tensor(0.1))

        self.cluster_prototypes = nn.Parameter(
            torch.randn(self.latent_disc_dim, self.latent_disc_dim + self.latent_cont_dim)
        )

    def _build_view_backbones(self, img_size, filters, fc_hidden_dims, view_dims, hidden_dim):
        encoders = []
        decoders = []

        if self.Net == 'C':
            in_ch, img_h, img_w = img_size
            for _ in range(self.view_num):
                enc, flat_dim, feat_h, feat_w = build_conv_encoder(
                    in_ch, img_h, img_w, filters[:3], hidden_dim
                )
                dec = build_conv_decoder(
                    in_ch, img_h, img_w, filters[:3],
                    self.latent_dim, flat_dim, feat_h, feat_w
                )
                encoders.append(enc)
                decoders.append(dec)

            self._flat_dim = flat_dim
            self._feat_h = feat_h
            self._feat_w = feat_w
        else:
            for i in range(self.view_num):
                input_dim = view_dims[i]
                encoders.append(build_fc_encoder(input_dim, fc_hidden_dims[:-1], hidden_dim))
                decoders.append(build_fc_decoder(input_dim, fc_hidden_dims[:-1], self.latent_dim))

        return nn.ModuleList(encoders), nn.ModuleList(decoders)

    def add_noise(self, x):
        if self.training:
            return x + torch.randn_like(x) * self.noise_ratio
        return x

    def encode(self, X):
        latent_dist = {}

        for i in range(self.view_num):
            x_noisy = self.add_noise(X[i])
            if self.Net == 'F':
                x_noisy = x_noisy.view(x_noisy.size(0), -1)
            h = self.encoders[i](x_noisy)

            diff_out = self.diff_attention[i](h)
            h_r, h_c, h_p = torch.chunk(diff_out, 3, dim=-1)
            h_c = torch.tanh(h_c - h_r)
            h_p = torch.tanh(h_p - h_r)

            logits = self.common_heads[i](h_c)
            alpha = F.softmax(logits / self.temperature, dim=1)
            latent_dist['logits' + str(i + 1)] = logits
            latent_dist['disc' + str(i + 1)] = alpha
            latent_dist['cont' + str(i + 1)] = [
                self.peculiar_mu_heads[i](h_p),
                self.peculiar_logvar_heads[i](h_p),
            ]

        return latent_dist

    def reparameterize(self, latent_dist):
        samples = []
        for i in range(self.view_num):
            alpha = latent_dist['disc' + str(i + 1)]
            mean, logvar = latent_dist['cont' + str(i + 1)]
            disc_sample = self.sample_gumbel_softmax(alpha)
            cont_sample = self.sample_normal(mean, logvar)
            samples.append(torch.cat([disc_sample, cont_sample], dim=1))
        return samples

    def encode_and_sample(self, X):
        latent_dist = self.encode(X)
        c_list = []
        z_list = []
        for i in range(self.view_num):
            alpha = latent_dist['disc' + str(i + 1)]
            mean, logvar = latent_dist['cont' + str(i + 1)]
            c_list.append(self.sample_gumbel_softmax(alpha))
            z_list.append(self.sample_normal(mean, logvar))
        return c_list, z_list, latent_dist

    def decode(self, latent_samples):
        outputs = []
        for i in range(self.view_num):
            outputs.append(self.decoders[i](latent_samples[i]))
        return outputs

    def forward(self, X, mode='pretrain'):
        latent_dist = self.encode(X)
        latent_samples = self.reparameterize(latent_dist)
        recons = self.decode(latent_samples)

        c_logits = []
        z_mu = []
        z_logvar = []
        for i in range(self.view_num):
            c_logits.append(latent_dist['logits' + str(i + 1)])
            mean, logvar = latent_dist['cont' + str(i + 1)]
            z_mu.append(mean)
            z_logvar.append(logvar)

        q = None
        f = None
        if mode == 'end2end':
            c_list = [
                latent_samples[i][:, :self.latent_disc_dim]
                for i in range(self.view_num)
            ]
            z_list = [
                latent_samples[i][:, self.latent_disc_dim:]
                for i in range(self.view_num)
            ]
            f, _, _, _, _ = self.fuse(c_list, z_list)
            q = self.clustering(f)

        return {
            'recons': recons,
            'c_logits': c_logits,
            'z_mu': z_mu,
            'z_logvar': z_logvar,
            'q': q,
            'f': f,
            'f_global': f,
            'disc_samples': [
                latent_samples[i][:, :self.latent_disc_dim]
                for i in range(self.view_num)
            ],
        }
