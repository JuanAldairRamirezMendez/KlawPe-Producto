"""Célula y pila ConvLSTM genéricas para grillas espaciales 2D arbitrarias."""
from __future__ import annotations

import torch
from torch import nn


class ConvLSTMCell(nn.Module):
    """Célula ConvLSTM 2D parametrizable sin suponer tamaño espacial fijo."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if in_channels <= 0 or hidden_channels <= 0:
            raise ValueError("in_channels y hidden_channels deben ser positivos")
        if isinstance(kernel_size, int):
            kh = kw = kernel_size
        else:
            kh, kw = kernel_size
        if kh <= 0 or kw <= 0 or kh % 2 == 0 or kw % 2 == 0:
            raise ValueError("kernel_size debe ser entero impar positivo")

        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = (kh, kw)
        self.conv = nn.Conv2d(
            in_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=(kh, kw),
            padding=(kh // 2, kw // 2),
            bias=bias,
        )

    def init_state(
        self,
        batch_size: int,
        spatial_shape: tuple[int, int],
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Inicializa estados (h, c) en cero para el tamaño espacial dado."""
        h_dim, w_dim = spatial_shape
        shape = (batch_size, self.hidden_channels, h_dim, w_dim)
        return (
            torch.zeros(shape, device=device, dtype=dtype),
            torch.zeros(shape, device=device, dtype=dtype),
        )

    def forward(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Ejecuta un paso temporal sobre x (B, C_in, H, W)."""
        if x.ndim != 4:
            raise ValueError(f"Se esperaba tensor 4D (B, C, H, W), recibido {tuple(x.shape)}")
        gates = self.conv(torch.cat([x, h], dim=1))
        i_gate, f_gate, o_gate, g_gate = gates.chunk(4, dim=1)
        c_next = torch.sigmoid(f_gate) * c + torch.sigmoid(i_gate) * torch.tanh(g_gate)
        h_next = torch.sigmoid(o_gate) * torch.tanh(c_next)
        return h_next, c_next


class ConvLSTMStack(nn.Module):
    """Pila multicapa de ConvLSTMCell sobre secuencias (B, T, C, H, W)."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int | tuple[int, ...] | list[int],
        kernel_size: int | tuple[int, int] = 3,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(hidden_channels, int):
            channels = [hidden_channels]
        else:
            channels = list(hidden_channels)
        if not channels:
            raise ValueError("hidden_channels debe contener al menos una capa")

        layers = []
        curr_in = in_channels
        for h_ch in channels:
            layers.append(ConvLSTMCell(curr_in, h_ch, kernel_size=kernel_size, bias=bias))
            curr_in = h_ch
        self.layers = nn.ModuleList(layers)
        self.out_channels = channels[-1]

    def forward(
        self,
        x_seq: torch.Tensor,
        return_sequences: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Procesa una secuencia de longitud arbitraria T (B, T, C, H, W)."""
        if x_seq.ndim != 5:
            raise ValueError(f"Se esperaba secuencia 5D (B, T, C, H, W), recibido {tuple(x_seq.shape)}")
        batch_size, seq_len, _, height, width = x_seq.shape
        if seq_len < 1:
            raise ValueError("La secuencia temporal debe tener al menos T >= 1")

        states = [
            cell.init_state(
                batch_size,
                (height, width),
                device=x_seq.device,
                dtype=x_seq.dtype,
            )
            for cell in self.layers
        ]

        outputs = []
        for t_idx in range(seq_len):
            layer_in = x_seq[:, t_idx]
            for layer_idx, cell in enumerate(self.layers):
                h_prev, c_prev = states[layer_idx]
                h_next, c_next = cell(layer_in, h_prev, c_prev)
                states[layer_idx] = (h_next, c_next)
                layer_in = h_next
            outputs.append(layer_in)

        if return_sequences:
            return torch.stack(outputs, dim=1), states
        return outputs[-1], states
