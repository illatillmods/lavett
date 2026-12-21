"""0.1 compatibility: ``python -m lavett.agent_server [--profile memory]`` runs the MCP server."""

from lavett.mcp import main

if __name__ == "__main__":
    raise SystemExit(main())
