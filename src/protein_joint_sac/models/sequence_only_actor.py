from torch import nn

from .dense_geometry_attention import ModelConfig, PrefixEncoder


class SequenceOnlyActor(nn.Module):
    def __init__(self, c=None):
        if c is None:
            c = ModelConfig()
        super().__init__()
        self.encoder = PrefixEncoder(c, sequence_only=True)
        self.head = nn.Linear(c.width, 20)

    def forward(self, state):
        return self.head(self.encoder(state))

    def encode(self, state):
        return self.encoder(state)

    @property
    def aa_head(self):
        # Preserve historical state-dict keys under head.*.
        return self.head

    def logits(self, state):
        return self.forward(state)
