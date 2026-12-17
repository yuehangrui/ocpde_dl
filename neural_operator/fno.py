"""FNO (Fourier Neural Operator) for optimal control.

Maps (f, yd) → (y, u, p) on a regular 2D grid using spectral convolution
in Fourier space.
"""

from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn


class SpectralConv2d(nn.Module):
    """2D spectral convolution: FFT → linear transform on low modes → IFFT."""

    def __init__(self, in_ch, out_ch, modes1, modes2):
        super().__init__()
        self.modes1 = modes1
        self.modes2 = modes2
        self.scale = 1.0 / (in_ch * out_ch)
        self.w1 = nn.Parameter(
            self.scale * torch.randn(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat))
        self.w2 = nn.Parameter(
            self.scale * torch.randn(in_ch, out_ch, modes1, modes2, dtype=torch.cfloat))

    def forward(self, x):
        B, C, H, W = x.shape
        x_ft = torch.fft.rfft2(x)

        n_positive = min(self.modes1, (H + 1) // 2)
        n_negative = min(self.modes1, H // 2)
        m2 = min(self.modes2, W // 2 + 1)
        out_ch = self.w1.shape[1]
        dev = x.device

        # Compute spectral components (functional, vmap-compatible)
        top_left = torch.einsum(
            'bcxy,coxy->boxy', x_ft[:, :, :n_positive, :m2],
            self.w1[:, :, :n_positive, :m2].to(x_ft.dtype))
        if n_negative:
            bottom_left = torch.einsum(
                'bcxy,coxy->boxy', x_ft[:, :, -n_negative:, :m2],
                self.w2[:, :, :n_negative, :m2].to(x_ft.dtype))
        else:
            bottom_left = x_ft.new_zeros(B, out_ch, 0, m2)

        # Build output without inplace slice assignment (needed for torch.func.vmap)
        # Concatenate along frequency dim: [top_left, zeros, bottom_left]
        mid_h = H - n_positive - n_negative
        mid_zeros = x_ft.new_zeros(B, out_ch, mid_h, m2)
        freq_col = torch.cat([top_left, mid_zeros, bottom_left], dim=2)

        # Pad remaining W frequencies with zeros
        pad_w = W // 2 + 1 - m2
        if pad_w > 0:
            right_zeros = x_ft.new_zeros(B, out_ch, H, pad_w)
            out_ft = torch.cat([freq_col, right_zeros], dim=3)
        else:
            out_ft = freq_col

        return torch.fft.irfft2(out_ft, s=(H, W))


class FNO2d(nn.Module):
    """2D Fourier Neural Operator.

    Maps an input of shape (B, in_channels, H, W) to (B, out_channels, H, W).

    Parameters
    ----------
    modes : int
        Number of Fourier modes to retain.
    width : int
        Hidden channel width.
    n_layers : int
        Number of Fourier layers.
    in_channels : int
        Input channels (default 2: f + yd).
    out_channels : int
        Output channels (default 3: y, u, p).
    include_coordinates : bool
        Append the (x, y) = (column, row) coordinate channels to the input.
    activation : {"gelu", "relu"}
    activate_last : bool
        Apply the activation after the last Fourier layer.
    padding : int
        Zero padding added to the bottom/right before the Fourier layers.
    batch_normalization : bool
        BatchNorm2d after each Fourier layer (before the activation).
    """

    def __init__(self, modes=12, width=32, n_layers=4,
                 in_channels=2, out_channels=3, include_coordinates=False,
                 activation="gelu", activate_last=True, padding=0,
                 batch_normalization=False):
        super().__init__()
        if activation not in ("gelu", "relu") or padding < 0:
            raise ValueError("activation must be gelu or relu, padding nonnegative")
        self.include_coordinates = include_coordinates
        self.activation = activation
        self.activate_last = activate_last
        self.padding = padding
        self.batch_normalization = batch_normalization
        self.fc0 = nn.Linear(in_channels + 2 * include_coordinates, width)

        self.convs = nn.ModuleList()
        self.ws = nn.ModuleList()
        self.normalizations = nn.ModuleList()
        for _ in range(n_layers):
            self.convs.append(SpectralConv2d(width, width, modes, modes))
            self.ws.append(nn.Conv2d(width, width, 1))
            self.normalizations.append(nn.BatchNorm2d(width) if batch_normalization else nn.Identity())

        self.fc1 = nn.Linear(width, 128)
        self.fc2 = nn.Linear(128, out_channels)

    def forward(self, x):
        """Forward pass.

        Parameters
        ----------
        x : (B, in_channels, H, W)

        Returns
        -------
        out : (B, out_channels, H, W)
        """
        B, _, H, W = x.shape
        original_height, original_width = H, W
        if self.include_coordinates:
            row, col = torch.meshgrid(
                torch.linspace(0, 1, H, device=x.device, dtype=x.dtype),
                torch.linspace(0, 1, W, device=x.device, dtype=x.dtype),
                indexing="ij")
            coordinates = torch.stack([col, row]).unsqueeze(0).expand(B, -1, -1, -1)
            x = torch.cat([x, coordinates], dim=1)
        # Lift to channel width
        x = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
        x = self.fc0(x).reshape(B, H, W, -1).permute(0, 3, 1, 2)
        if self.padding:
            x = nn.functional.pad(x, (0, self.padding, 0, self.padding))
            H, W = x.shape[-2:]
        activate = nn.functional.gelu if self.activation == "gelu" else nn.functional.relu

        # Fourier layers with skip connections
        for layer_index, (conv, w) in enumerate(zip(self.convs, self.ws)):
            x1 = conv(x)
            x2 = w(x)
            x = x1 + x2
            x = self.normalizations[layer_index](x)
            if self.activate_last or layer_index < len(self.convs) - 1:
                x = activate(x)
        if self.padding:
            x = x[..., :original_height, :original_width]
            H, W = original_height, original_width

        # Project back to output channels
        x = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1])
        x = activate(self.fc1(x))
        x = self.fc2(x).reshape(B, H, W, -1).permute(0, 3, 1, 2)

        # Hard Dirichlet BC for y (channel 0); out-of-place for torch.func.vmap
        row = torch.linspace(0, 1, H, device=x.device, dtype=x.dtype)
        col = torch.linspace(0, 1, W, device=x.device, dtype=x.dtype)
        xc, yc2 = torch.meshgrid(row, col, indexing='ij')
        bc = (xc * (1 - xc) * yc2 * (1 - yc2)) * 16  # (H, W)
        bc_expanded = bc.unsqueeze(0).unsqueeze(0)     # (1, 1, H, W)
        x_ch0 = x[:, 0:1] * bc_expanded                # (B, 1, H, W)
        if x.shape[1] > 1:
            x = torch.cat([x_ch0, x[:, 1:]], dim=1)
        else:
            x = x_ch0

        return x


def grid_to_fem(x_grid, interior_only=True):
    """Convert grid-shaped output back to FEM free-DOF vector.

    Parameters
    ----------
    x_grid : (B, C, H, W)
        Grid with Dirichlet BC (zero on boundary).
    interior_only : bool
        If True, extract only interior points (H-2 × W-2).

    Returns
    -------
    x_fem : (B, C, (H-2)*(W-2)) if interior_only else (B, C, H*W)
    """
    if interior_only:
        return x_grid[:, :, 1:-1, 1:-1].reshape(x_grid.shape[0], x_grid.shape[1], -1)
    return x_grid.reshape(x_grid.shape[0], x_grid.shape[1], -1)
