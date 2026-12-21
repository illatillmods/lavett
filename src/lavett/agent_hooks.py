"""0.1 compatibility: ``python -m lavett.agent_hooks --client <host> [old flags]``.

Installed 0.1 hook commands keep working after an in-place upgrade; ``lavett
update`` rewrites them to ``python -m lavett hook --host <host>``. The old capture
opt-out and profile limits remain effective. Other old opt-in flags
(``--session-brief``, ``--answer-audit``, ``--pre-answer`` ...) are accepted.
"""

from lavett import hook


def main(argv=None):
    return hook.main(argv, legacy=True)

if __name__ == "__main__":
    raise SystemExit(main())
