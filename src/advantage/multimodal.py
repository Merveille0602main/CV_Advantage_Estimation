"""Causal observation adapters for frozen multimodal features and value learning."""
from dataclasses import replace

import numpy as np

from .schema import Episode


def with_context(episode: Episode, context, *, name: str, final_context=None) -> Episode:
    """Append features computed at each observation, before the logged action.

    The caller supplies one vector per transition and must reset its encoder at
    each episode boundary. A truncated trajectory also needs the encoder output
    at its final next observation. True terminals never bootstrap.
    """
    features = np.asarray(context)
    if (features.ndim != 2 or features.shape[0] != len(episode)
            or features.shape[1] == 0 or features.dtype.kind not in "fiu"
            or not np.isfinite(features).all()):
        raise ValueError("expected a finite context matrix aligned with the episode")
    if final_context is None:
        if not episode.terminated[-1]:
            raise ValueError("truncation requires the true final context for bootstrapping")
        last = np.zeros(features.shape[1], dtype=features.dtype)
    else:
        last = np.asarray(final_context)
        if (last.shape != (features.shape[1],) or last.dtype.kind not in "fiu"
                or not np.isfinite(last).all()):
            raise ValueError("invalid final context vector")
    blocks = [*episode.metadata.get("context_blocks", []),
              {"name": name, "dim": features.shape[1],
               "terminal_padding": final_context is None}]
    return replace(
        episode,
        obs=np.column_stack((episode.obs, features)),
        next_obs=np.column_stack((episode.next_obs, np.vstack((features[1:], last)))),
        metadata={**episode.metadata, "context_blocks": blocks},
    )


def with_previous_observation(episode: Episode) -> Episode:
    """Match the encoder's two-frame history, duplicating the first frame."""
    previous = np.vstack((episode.obs[:1], episode.obs[:-1]))
    return with_context(episode, previous, name="previous_obs", final_context=episode.obs[-1])
