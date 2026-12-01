"""``audit-engine``: checks a local engine for behavior it does not report.

Each probe states a claim the engine makes or implies, sends prompts that
would show the claim failing, and records one of four outcomes:
``observed``, ``not_observed``, ``inconclusive`` or ``unsupported``. See
``docs/engine-audit.md``.
"""
