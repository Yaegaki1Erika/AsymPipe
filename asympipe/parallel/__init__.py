"""AsymPipe parallel-runtime layer.

The actual pipeline / async-comm logic currently lives inside
``scripts/run_asympipe_hunyuan.py`` and ``scripts/run_asympipe_qwen.py``.
This sub-package is reserved for future extraction of:

  * row-reorder utilities (edit-aware token reordering across patches),
  * displaced-patch async send/recv with per-source compaction,
  * refresh-step scheduling.

Until the refactor lands, importing this package is a no-op.
"""
