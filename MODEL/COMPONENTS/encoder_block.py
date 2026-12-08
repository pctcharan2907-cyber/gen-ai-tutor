"""Transformer encoder layer: self-attention, residual norms, and FFN."""

import torch.nn as nn

from MODEL.COMPONENTS.add_norm import AddNorm
from MODEL.COMPONENTS.feed_forward import PositionWiseFeedForward
from MODEL.COMPONENTS.multi_head_attention1 import MultiHeadSelfAttention


class TransformerEncoderBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout_rate: float = 0.1,
    ):
        super().__init__()
        self.self_attention = MultiHeadSelfAttention(d_model, num_heads)
        self.attention_dropout = nn.Dropout(dropout_rate)
        self.attention_add_norm = AddNorm(d_model)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff, dropout_rate)
        self.output_dropout = nn.Dropout(dropout_rate)
        self.output_add_norm = AddNorm(d_model)

    def forward(self, hidden_states, padding_mask=None):
        attention_output, attention_weights = self.self_attention(
            hidden_states, padding_mask
        )
        hidden_states = self.attention_add_norm(
            hidden_states, self.attention_dropout(attention_output)
        )
        feed_forward_output = self.feed_forward(hidden_states)
        hidden_states = self.output_add_norm(
            hidden_states, self.output_dropout(feed_forward_output)
        )
        return hidden_states, attention_weights
