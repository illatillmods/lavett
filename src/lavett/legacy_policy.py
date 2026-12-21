"""Read the reducing 0.1 privacy choices before creating any workspace data.

These controls remain owned by the user. Upgrade does not translate absence
into consent or remove an exclusion merely because the implementation changed.
"""
from __future__ import annotations

import fnmatch
import json
import os
from pathlib import Path
import re
import time
import tomllib

from lavett.util import file_lock, write_json


def _normal(path) -> str:
    return os.path.normcase(os.path.normpath(os.path.expanduser(str(path))))


def _active(entry) -> bool:
    return isinstance(entry, dict) and (entry.get('until') is None or
        isinstance(entry.get('until'), (int, float)) and entry['until'] > time.time())


def resume(ws, *, everywhere: bool = False) -> None:
    """Remove the old pause in the scope the person explicitly resumed.

    Exclusions, environment controls and capture profiles are separate choices.
    An unreadable policy is never overwritten by a guessed replacement.
    """
    path = ws.home / 'capture-policy.json'
    if path.exists():
        with file_lock(ws.home / 'capture-policy.lock'):
            policy = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(policy, dict) or policy.get('version') != 1:
                raise ValueError('legacy capture policy is invalid; repair it before resuming')
            pause = policy.get('pause', {})
            if not isinstance(pause, dict):
                raise ValueError('legacy capture pause is invalid; repair it before resuming')
            if everywhere:
                pause['all'], pause['workspaces'] = None, {}
            elif isinstance(pause.get('workspaces'), dict):
                pause['workspaces'].pop(os.path.normcase(str(ws.root)), None)
            policy['pause'] = pause
            write_json(path, policy)
    folders = (ws.home / 'workspaces').glob('*') if everywhere else [ws.dir]
    for folder in folders:
        marker = folder / 'capture.paused'
        if marker.is_file() and not marker.is_symlink():
            marker.unlink()


def decision(ws, text: str | None = None) -> tuple[bool, bool, str]:
    """(capture, recall, reason); an empty reason imposes no legacy restriction."""
    if os.environ.get('LAVETT_DISABLED') == '1':
        return False, False, 'LAVETT_DISABLED=1'
    marker = re.match(r'^\s*\[no-memory(?::(all))?\]', text or '', re.I)
    if marker and marker[1]:
        return False, False, 'no-memory:all'
    document = ws.home / 'capture-policy.json'
    try:
        policy = json.loads(document.read_text(encoding='utf-8'))
        if not isinstance(policy, dict) or policy.get('version') != 1:
            raise ValueError('invalid legacy policy')
    except FileNotFoundError:
        policy = {}
    except (OSError, ValueError):
        return False, True, 'legacy capture policy unreadable'
    for pattern in policy.get('exclusions', []) if isinstance(policy.get('exclusions', []), list) else []:
        if not isinstance(pattern, str):
            continue
        for start in (ws.root, ws.cwd or ws.root):
            if any(fnmatch.fnmatchcase(_normal(p), _normal(pattern))
                   for p in (start, *start.parents)):
                return False, False, 'legacy project exclusion'
    cwd = ws.cwd or ws.root
    try:
        parts = cwd.resolve().relative_to(ws.root.resolve()).parts
    except (ValueError, OSError):
        parts = ()
    for n in range(len(parts) + 1):
        folder = ws.root.joinpath(*parts[:n])
        ignore = folder / '.lavett-ignore'
        try:
            body = ignore.read_text(encoding='utf-8')
        except FileNotFoundError:
            continue
        except (OSError, UnicodeError):
            return False, False, 'legacy ignore file unreadable'
        patterns, recall = [], True
        for line in body.splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if re.fullmatch(r'retrieval\s*:\s*off', line, re.I):
                recall = False
            else:
                patterns.append(line.strip('/') or '*')
        below = parts[n:]
        prefixes = ['/'.join(below[:i + 1]) for i in range(len(below))]
        if not patterns or any(p == '*' or any(fnmatch.fnmatchcase(v, p) for v in prefixes) for p in patterns):
            return False, recall, 'legacy .lavett-ignore'
    pause = policy.get('pause', {})
    if isinstance(pause, dict):
        entries = pause.get('workspaces', {})
        entry = entries.get(os.path.normcase(str(ws.root))) if isinstance(entries, dict) else None
        if _active(pause.get('all')) or _active(entry) or (ws.dir / 'capture.paused').exists():
            return False, True, 'legacy capture pause'
    if (ws.dir / 'capture.paused').exists():
        return False, True, 'legacy capture pause'
    for config in (ws.home / 'config.toml', ws.root / '.lavett' / 'config.toml'):
        try:
            value = tomllib.loads(config.read_text(encoding='utf-8'))
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            return False, True, 'legacy configuration unreadable'
        if isinstance(value.get('capture'), dict) and value['capture'].get('enabled') is False:
            return False, True, 'legacy capture.enabled=false'
    if os.environ.get('LAVETT_CAPTURE', '1').strip() == '0':
        return False, True, 'LAVETT_CAPTURE=0'
    if marker:
        return False, True, 'no-memory marker'
    return True, True, ''
