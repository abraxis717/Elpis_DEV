"""Independent token embeddings; byte contract is enforced by the architecture."""
from torch import nn

class TokenEmbedding(nn.Embedding):
    """Standard learned table, with no inherited model or checkpoint."""
