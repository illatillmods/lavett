# Lavett

Lavett gives coding assistants a local memory for each project. Save a decision in one client, find it in another, and open the exact text that supports it. Each Git worktree has a separate SQLite store.

## Install from source

Use Python 3.11.4 or newer with SQLite FTS5. The base install uses the Python standard library. Run these commands from the source directory in a virtual environment.

```sh
python -m pip install .
lavett --version
lavett trial
```

On Linux and macOS, `sh install.sh --lexical --no-setup` installs the command with word-based search and leaves client settings alone. The installer uses uv, pipx or pip, in that order. Running the installer without flags also requests semantic search and client setup.

The trial uses a temporary project and synthetic data. It reopens a source, checks which results survive a file change, then removes the project. It needs no model. If the trial reports a changed capture policy or a dependency validation error on a machine with older hooks, run it with clean client profiles. Different hook versions can give the trial different capture settings.

## Connect a client

Preview the changes first. Select only clients you use.

```sh
lavett setup --preview --hosts claude-code,codex
lavett setup --hosts claude-code,codex --lexical --capture prompts
lavett doctor
```

Restart each client and review any hook approval requests. Claude Code and Codex support hooks and MCP. In clients connected only through MCP, the assistant must call a tool to retrieve evidence. Run `lavett hosts` to see the available integrations.

| Capture profile | What can be stored |
| --- | --- |
| `prompts` | Prompts and submitted replies, including the question and options when the client supplies them |
| `dialog` | Prompts, replies and assistant answers |
| `full` | Dialogue, available file reads and edits, command results, compaction summaries and usage data |

Client settings can apply across projects. Check `lavett status --json` in the project you intend to use. Optional semantic search downloads model files and needs the CPU runtime. Use `lavett models` to check availability. The `pdf` extra adds PDF text extraction.

## Find the source of a decision

Run these commands in a project directory.

```sh
lavett add "Use Postgres for production."
lavett add "Use SQLite for the demo only."
lavett current --scope production
lavett context --budget 400 "Which database should production use?"
lavett search "Postgres"
```

Replace `HANDLE` with an `lv:` identifier from the results.

```sh
lavett source HANDLE
lavett verify-quote HANDLE "Use Postgres for production."
lavett receipt HANDLE > receipt.json
lavett receipt --verify receipt.json
```

A matching quote identifies a source. It can still omit a qualification or a later correction. Check the surrounding text before acting. For decisions with explicit scopes or dates, see `lavett record --help` and `lavett applicable --help`.

## Control your data

The default data directory is `~/.local/state/lavett` on Linux. Set `LAVETT_HOME` to choose another location. Local stores are unencrypted. Capture redacts some credentials and can miss others. Recalled material can reach your AI provider through the connected client.

| Action | Command |
| --- | --- |
| Pause capture and keep recall available | `lavett pause` |
| Resume capture | `lavett resume` |
| Disable automatic capture and recall for the project | `lavett off` |
| Re-enable them | `lavett on` |
| Export or restore local evidence | `lavett export memory.tar.gz` or `lavett import memory.tar.gz` |
| Withdraw a source from recall | `lavett retract HANDLE` |
| Preview permanent erasure | `lavett purge HANDLE` |
| Disconnect clients and keep the data | `lavett uninstall` |

Keep exports, receipts, backups and client transcripts private. Exports can contain withdrawn sources. Permanent erasure may be refused if it would make a superseded decision current again.

## Upgrade from 0.1

Keep the previous installer, settings and a private export until you verify the upgrade. Record any sessions with memory disabled. Their switches need separate attention because 0.2 scopes them to a workspace.

1. With the new package installed, run `lavett migrate --dry-run --all` and check which workspaces are available.
2. Run `lavett migrate --all`. Each import reads `memory.sqlite` and writes a separate `lavett.db`. Missing workspace directories are skipped.
3. Review the capture profile and the affected clients before running `lavett update`. Restart clients and check hook approvals. Reapply session opt-outs before resuming those conversations.
4. Verify `lavett doctor` and reopen a known source. If earlier erasures cannot be verified, the affected store withholds Current and automatic capture. Exact reads remain available.

For rollback, disconnect 0.2, reinstall the previous package and restore its integration settings. Keep the 0.2 database. The old version cannot read new 0.2 events.

## Other commands

- `lavett inspect` opens a local view of the project memory.
- `lavett task --help` describes how to track checks against declared inputs. A check executes a shell command. Review it before running it.
- `lavett appeals --help` covers evidence review on synthetic cases. The results are for adviser review and provide no legal advice or prediction of an outcome.
- `lavett bench run --families heldout --arms full,bm25,lavett --out results` runs a generated offline comparison. The full benchmark and Appeals scorecard require separate development fixtures.

## Licensing

The code is licensed under [Apache 2.0](LICENSE). See [NOTICE](NOTICE) for the licenses and attribution of bundled data.
