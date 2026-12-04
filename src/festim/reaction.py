"""Deprecated: the reactions moved to :mod:`festim.reactions`.

Kept so that ``from festim.reaction import ...`` keeps working for at least one
release. Import from ``festim`` (e.g. ``festim.ArrheniusReaction``) or from
:mod:`festim.reactions` instead.
"""

import warnings

from festim.reactions.reaction import (
    ArrheniusReaction,
    DecayReaction,
    GenericReaction,
    Reaction,
    ReactionBase,
)

__all__ = [
    "ArrheniusReaction",
    "DecayReaction",
    "GenericReaction",
    "Reaction",
    "ReactionBase",
]

warnings.warn(
    "festim.reaction is deprecated, use festim.reactions (or import the classes "
    "from festim directly) instead",
    DeprecationWarning,
    stacklevel=2,
)
