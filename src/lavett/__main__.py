"""``python -m lavett``: hot paths (hook, worker, mcp) dispatch before the CLI is imported."""

import sys


def _main() -> int:
    argv = sys.argv[1:]
    if argv[:1] == ["hook"]:
        from lavett.hook import main

        return main(argv[1:])
    if argv[:1] == ["worker"]:
        from lavett.worker import main

        return main(argv[1:])
    if argv[:1] == ["mcp"]:
        from lavett.mcp import main

        return main(argv[1:])
    from lavett.cli import main

    return main(argv)


raise SystemExit(_main())
