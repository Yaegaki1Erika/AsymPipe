"""Algorithmic core of AsymPipe.

This package groups together the model-agnostic algorithmic building blocks:

  * :mod:`vra_detect`     -- velocity-based detection of edit vs. non-edit
                             tokens.
  * :mod:`two_zone_attn`  -- block-level + KV-level cross-step reuse with
                             different refresh policies for edit and
                             non-edit zones.
  * :mod:`spa_attn`       -- source-partitioned attention combined with an
                             online-softmax merge for numerically equivalent
                             acceleration.
  * :mod:`cache_utils`    -- container utilities used by the cross-step
                             caches.
"""

from . import vra_detect
from . import two_zone_attn
from . import spa_attn
from . import cache_utils
