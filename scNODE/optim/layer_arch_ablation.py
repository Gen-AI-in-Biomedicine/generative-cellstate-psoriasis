"""
Encoder/decoder variants for the scNODE architecture ablations.

Every variant keeps the same inputs and outputs as the original networks in
model/layer.py: the encoder still returns (mu, std) and the decoder still
outputs one value per gene. Only the hidden layers change, so nothing in
dynamic_model.py or the loss functions needs to be touched.

Variants
  layernorm      Linear -> LayerNorm -> activation, in each hidden layer
  dropout        Linear -> activation -> Dropout, in each hidden layer
  gelu           GELU instead of the original activation in each hidden layer
  residual       skip connections between hidden layers of the same width
  deterministic  encoder only: std is a small constant instead of learned,
                 which turns the VAE into a plain autoencoder

Note: scNODE's configs use latent_enc_act="none", so the original encoder's
hidden layers are linear. With that setting, "gelu" adds a nonlinearity to the
encoder rather than swapping one, and "residual" doesn't change what the
encoder can represent.
"""

import torch
import torch.nn as nn

from model.layer import LinearNet, LinearVAENet, ACT_FUNC_MAP

HIDDEN_LAYER_VARIANTS = ("layernorm", "dropout", "gelu")


def build_mlp(input_dim, hidden_sizes, output_dim, act_name, variant=None, dropout_p=0.1):
    """Build the same network as model/layer.py, optionally changing the hidden layers.

    With variant=None this matches the original exactly:
        [Linear -> act] for each hidden layer, then Linear -> act for the output.
    The output layer is never changed by a variant.
    """
    if not hidden_sizes:
        raise ValueError("Hidden-layer variants need at least one hidden layer")
    if variant not in (None,) + HIDDEN_LAYER_VARIANTS:
        raise ValueError("variant must be one of {}".format(HIDDEN_LAYER_VARIANTS))
    if not 0 <= dropout_p < 1:
        raise ValueError("dropout_p must be in [0, 1)")

    act = ACT_FUNC_MAP[act_name]
    layers = []
    sizes = [input_dim] + list(hidden_sizes)

    for in_size, out_size in zip(sizes[:-1], sizes[1:]):
        layers.append(nn.Linear(in_size, out_size))
        if variant == "layernorm":
            layers.append(nn.LayerNorm(out_size))
        layers.append(nn.GELU() if variant == "gelu" else act)
        if variant == "dropout":
            layers.append(nn.Dropout(p=dropout_p))

    # Output layer, same as the original
    layers.append(nn.Linear(sizes[-1], output_dim))
    layers.append(act)
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# LayerNorm / dropout / GELU
# ---------------------------------------------------------------------------

class AblationVAENet(LinearVAENet):
    """Original VAE encoder with one hidden-layer variant. mu/std heads unchanged."""

    def __init__(self, input_dim, latent_size_list, output_dim, act_name,
                 variant="layernorm", dropout_p=0.1):
        super().__init__(input_dim, latent_size_list, output_dim, act_name)
        self.net = build_mlp(input_dim, latent_size_list, output_dim, act_name, variant, dropout_p)


class AblationDecoder(LinearNet):
    """Original decoder with one hidden-layer variant."""

    def __init__(self, input_dim, latent_size_list, output_dim, act_name,
                 variant="layernorm", dropout_p=0.1):
        super().__init__(input_dim, latent_size_list, output_dim, act_name)
        self.net = build_mlp(input_dim, latent_size_list, output_dim, act_name, variant, dropout_p)


# ---------------------------------------------------------------------------
# Residual connections
# ---------------------------------------------------------------------------

class ResidualMLP(nn.Module):
    """The original MLP with skip connections between equal-width hidden layers.

        h = act(W_in x)
        h = h + act(W_i h)    for each further hidden layer
        out = act(W_out h)

    Adds no parameters, so it has exactly as many as the original. Needs at
    least two hidden layers of the same width, e.g. [50, 50].
    """

    def __init__(self, input_dim, hidden_sizes, output_dim, act_name):
        super().__init__()
        if not hidden_sizes or len(hidden_sizes) < 2:
            raise ValueError("Residual variant needs >= 2 hidden layers, e.g. [50, 50]")
        if len(set(hidden_sizes)) != 1:
            raise ValueError("Residual variant needs equal hidden widths, got {}".format(hidden_sizes))

        width = hidden_sizes[0]
        self.act = ACT_FUNC_MAP[act_name]
        self.input_layer = nn.Linear(input_dim, width)
        self.hidden_layers = nn.ModuleList([nn.Linear(width, width) for _ in hidden_sizes[1:]])
        self.output_layer = nn.Linear(width, output_dim)

    def forward(self, x):
        h = self.act(self.input_layer(x))
        for layer in self.hidden_layers:
            h = h + self.act(layer(h))
        return self.act(self.output_layer(h))


class ResidualVAENet(LinearVAENet):
    """VAE encoder with residual hidden layers. mu/std heads unchanged."""

    def __init__(self, input_dim, latent_size_list, output_dim, act_name):
        super().__init__(input_dim, latent_size_list, output_dim, act_name)
        self.net = ResidualMLP(input_dim, latent_size_list, output_dim, act_name)


class ResidualLinearNet(LinearNet):
    """Decoder with residual hidden layers."""

    def __init__(self, input_dim, latent_size_list, output_dim, act_name):
        super().__init__(input_dim, latent_size_list, output_dim, act_name)
        self.net = ResidualMLP(input_dim, latent_size_list, output_dim, act_name)


# ---------------------------------------------------------------------------
# Deterministic encoder
# ---------------------------------------------------------------------------

class DeterministicVAENet(LinearVAENet):
    """Original encoder, but std is fixed to a small constant instead of learned.

    This makes the VAE a plain autoencoder, which tests whether the random
    sampling in the latent space actually helps the ODE. std has to stay above
    zero because dynamic_model.py builds a Normal distribution from it.
    """

    def __init__(self, input_dim, latent_size_list, output_dim, act_name, fixed_std=1e-3):
        super().__init__(input_dim, latent_size_list, output_dim, act_name)
        if fixed_std <= 0:
            raise ValueError("fixed_std must be > 0")
        del self.var_layer  # not used, so remove it from the parameter count
        self.fixed_std = fixed_std

    def forward(self, data):
        mu = self.mu_layer(self.net(data))
        std = torch.full_like(mu, self.fixed_std)
        return mu, std
