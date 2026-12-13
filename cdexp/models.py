"""Forecasters equivalent to Qlib's benchmark LSTM / GRU / Transformer on Alpha360.

Input: (B, 60, 6). Each model exposes `encode(x) -> (B, hidden)` (used by MetaDA as the
sample-level encoder f_e) and `forward(x) -> (B,)`.
"""
import math

import torch
import torch.nn as nn


class RNNModel(nn.Module):
    """qlib.contrib.model.pytorch_lstm.LSTMModel / pytorch_gru.GRUModel."""

    def __init__(self, cell="lstm", d_feat=6, hidden_size=64, num_layers=2, dropout=0.0):
        super().__init__()
        rnn = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn(input_size=d_feat, hidden_size=hidden_size, num_layers=num_layers,
                       batch_first=True, dropout=dropout)
        self.fc_out = nn.Linear(hidden_size, 1)
        self.hidden_dim = hidden_size

    def encode(self, x):
        out, _ = self.rnn(x)
        return out[:, -1, :]

    def head(self, h):
        return self.fc_out(h).squeeze(-1)

    def forward(self, x):
        return self.head(self.encode(x))


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d)

    def forward(self, x):  # x: (B, T, d)
        return x + self.pe[:, : x.size(1), :]


class TransformerModel(nn.Module):
    """qlib.contrib.model.pytorch_transformer.Transformer (batch-first but numerically identical).
    Qlib leaves nn.TransformerEncoderLayer at its default dim_feedforward=2048."""

    def __init__(self, d_feat=6, d_model=64, nhead=2, num_layers=2, dropout=0.0, dim_feedforward=2048):
        super().__init__()
        self.feature_layer = nn.Linear(d_feat, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                                           dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.decoder_layer = nn.Linear(d_model, 1)
        self.hidden_dim = d_model

    def encode(self, x):
        h = self.pos_encoder(self.feature_layer(x))
        return self.transformer_encoder(h)[:, -1, :]

    def head(self, h):
        return self.decoder_layer(h).squeeze(-1)

    def forward(self, x):
        return self.head(self.encode(x))


def build_model(name: str, cfg: dict) -> nn.Module:
    kw = dict(cfg["models"][name])
    if name in ("lstm", "gru"):
        return RNNModel(cell=name, **kw)
    if name == "transformer":
        return TransformerModel(**kw)
    raise ValueError(name)
