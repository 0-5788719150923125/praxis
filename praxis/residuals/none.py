from torch import Tensor

from praxis.residuals.base import ResidualConnection


class NoResidual(ResidualConnection):
    """No skip path: each sublayer's output replaces its input.

    A block becomes the plain composition ``ffn(attention(x))``, so a token's
    own state survives a sublayer only if the sublayer carries it. Deep stacks
    of this lose rank quickly (Dong et al., arXiv:2103.03404). A loop that
    re-reads its input at every step (``kl_log_reinject``, ``equilibrium``)
    still has a direct path from the input at every loop.
    """

    def connect_depth(
        self, mix_h: Tensor, h_o: Tensor, beta: Tensor, current_depth: int = 0
    ) -> Tensor:
        return h_o
