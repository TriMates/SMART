import torch
from torch import nn


def conv_out(size, kernel, stride, padding):
    return (size - kernel + 2 * padding) // stride + 1


def build_conv_encoder(in_channels, img_h, img_w, filters, embedding_dim):
    pad3 = 1 if img_h % 8 == 0 else 0
    h1 = conv_out(img_h, 5, 2, 2)
    w1 = conv_out(img_w, 5, 2, 2)
    h2 = conv_out(h1, 5, 2, 2)
    w2 = conv_out(w1, 5, 2, 2)
    h3 = conv_out(h2, 3, 2, pad3)
    w3 = conv_out(w2, 3, 2, pad3)
    flat_dim = filters[2] * h3 * w3

    encoder = nn.Sequential(
        nn.Conv2d(in_channels, filters[0], kernel_size=5, stride=2, padding=2),
        nn.ReLU(),
        nn.Conv2d(filters[0], filters[1], kernel_size=5, stride=2, padding=2),
        nn.ReLU(),
        nn.Conv2d(filters[1], filters[2], kernel_size=3, stride=2, padding=pad3),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(flat_dim, embedding_dim),
    )
    return encoder, flat_dim, h3, w3


def build_conv_decoder(out_channels, img_h, img_w, filters, latent_dim, flat_dim, feat_h, feat_w):
    pad3 = 1 if img_h % 8 == 0 else 0
    op3 = 1 if img_h % 8 == 0 else 0

    class ConvDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(latent_dim, flat_dim)
            self.relu_fc = nn.ReLU()
            self.reshape = (filters[2], feat_h, feat_w)
            self.deconvs = nn.Sequential(
                nn.ConvTranspose2d(
                    filters[2], filters[1],
                    kernel_size=3, stride=2, padding=pad3, output_padding=op3
                ),
                nn.ReLU(),
                nn.ConvTranspose2d(
                    filters[1], filters[0],
                    kernel_size=5, stride=2, padding=2, output_padding=1
                ),
                nn.ReLU(),
                nn.ConvTranspose2d(
                    filters[0], out_channels,
                    kernel_size=5, stride=2, padding=2, output_padding=1
                ),
                nn.Sigmoid(),
            )

        def forward(self, z):
            x = self.relu_fc(self.fc(z))
            return self.deconvs(x.view(-1, *self.reshape))

    return ConvDecoder()


def build_fc_encoder(input_dim, hidden_dims, embedding_dim):
    layers = []
    prev = input_dim
    for h in hidden_dims:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers.append(nn.Linear(prev, embedding_dim))
    return nn.Sequential(*layers)


def build_fc_decoder(input_dim, hidden_dims, latent_dim):
    layers = []
    prev = latent_dim
    for h in reversed(hidden_dims):
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers.append(nn.Linear(prev, input_dim))
    return nn.Sequential(*layers)
