"""Immutable 0.1 owner actions, bound to exact retained source spans.

Meaning-event rows are used only as old ID locators. Their classifications,
lifecycle states and generated summaries are never imported as evidence. The
binding is verified again against the source bytes whenever state is rebuilt.
"""
from __future__ import annotations

import json
import sqlite3

from lavett import state
from lavett.util import sha256_hex

VERBS = frozenset({'confirm', 'pin', 'unpin', 'supersede'})


def parse(text: str) -> dict | None:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines or not lines[0].startswith('Lavett user action: '):
        return None
    verb = lines[0].removeprefix('Lavett user action: ')
    fields = {}
    for line in lines[1:]:
        key, sep, value = line.partition(':')
        if not sep or key.strip().lower() in fields:
            return None
        fields[key.strip().lower()] = value.strip()
    if verb not in VERBS or not fields.get('target'):
        return None
    return {'verb': verb, 'target': fields['target'], 'replacement': fields.get('replacement', '')}


def bind(conn, tables: set[str], row, locations: dict) -> dict:
    from lavett.migrate_v1 import _line_offsets

    action = parse(row['content'])
    result = {'legacy_action_order': row['id'], 'legacy_action_bindings': {}}
    if action is None or 'meaning_events' not in tables:
        return result
    for field in ('target', 'replacement'):
        old_id = action[field]
        if not old_id:
            continue
        try:
            target = conn.execute('SELECT source_file,source_text,source_line_start,source_line_end '
                                  'FROM meaning_events WHERE id=?', (old_id,)).fetchone()
        except sqlite3.Error:
            continue
        if target is None or target['source_file'] not in locations or not target['source_text']:
            continue
        event, offset, raw = locations[target['source_file']]
        if event.kind == 'legacy_action' or target['source_file'].startswith('lavett_user_actions/'):
            continue
        start, end = _line_offsets(raw, int(target['source_line_start']), int(target['source_line_end']))
        quote = target['source_text']
        if raw[start:end].count(quote) != 1:
            continue
        start += raw[start:end].index(quote)
        result['legacy_action_bindings'][field] = {'legacy_id': old_id, 'key': event.key,
            'start': offset + start, 'end': offset + start + len(quote), 'sha256': sha256_hex(quote)}
    return result


def present(store) -> bool:
    return store.conn.execute("SELECT 1 FROM events WHERE kind='legacy_action' LIMIT 1").fetchone() is not None


def _target(store, binding, old_id):
    """(event, start, end), None for retired evidence; ValueError for a lost binding."""
    if not isinstance(binding, dict) or binding.get('legacy_id') != old_id:
        raise ValueError('unresolved legacy action target')
    key, a, b = binding.get('key'), binding.get('start'), binding.get('end')
    if not isinstance(key, str) or not isinstance(a, int) or not isinstance(b, int) or not 0 <= a < b:
        raise ValueError('invalid legacy action binding')
    target = store.conn.execute('SELECT * FROM events WHERE key=?', (key,)).fetchone()
    if target is None:
        if store.is_tombstoned(key=key):
            return None
        raise ValueError('legacy action source is missing')
    if target['state'] == 'purged':
        return None
    text = store.event_text(target) or ''
    if b > len(text) or sha256_hex(text[a:b]) != binding.get('sha256'):
        raise ValueError('legacy action span does not match its source')
    if target['state'] != 'live' or store.conn.execute(
            'SELECT 1 FROM retracted_spans WHERE event=? AND start < ? AND end > ?', (target['id'], b, a)).fetchone():
        return None
    return target, a, b


def apply(store) -> None:
    """Apply the latest retained action per old ID after the natural source replay.

    Stores containing these exceptional legacy controls use full state replay
    when changed. This preserves pin/unpin semantics without adding a second
    mutable authority store or changing the ordinary incremental capture path.
    """
    conn = store.conn
    latest, gaps = {}, []
    controls = conn.execute("SELECT * FROM events WHERE kind='legacy_action' AND state='live' ORDER BY id").fetchall()
    for row in sorted(controls, key=lambda r: (json.loads(r['meta']).get('legacy_action_order', r['id']), r['key'])):
        if conn.execute('SELECT 1 FROM retracted_spans WHERE event=?', (row['id'],)).fetchone():
            continue
        text = store.event_text(row) or ''
        action = parse(text)
        if action is None:
            gaps.append(row['key'])
            continue
        binding = json.loads(row['meta']).get('legacy_action_bindings', {}).get('target', {})
        latest[binding.get('key'), action['target']] = row, text, action
    for row, text, action in sorted(latest.values(), key=lambda item: json.loads(item[0]['meta']).get('legacy_action_order', item[0]['id'])):
        bindings = json.loads(row['meta']).get('legacy_action_bindings', {})
        try:
            target = _target(store, bindings.get('target'), action['target'])
            if action['replacement']:
                _target(store, bindings.get('replacement'), action['replacement'])
        except (ValueError, TypeError):
            gaps.append(row['key'])
            continue
        # Even unpin remains an exact source, but changes no naturally derived standing.
        if target is None or action['verb'] == 'unpin':
            continue
        event, a, b = target
        items = conn.execute('SELECT * FROM items WHERE event=? AND start < ? AND end > ?', (event['id'], b, a)).fetchall()
        if any(i['start'] < a or i['end'] > b for i in items):
            gaps.append(row['key'])
            continue
        if not items and action['verb'] != 'supersede':
            quote = (store.event_text(event) or '')[a:b]
            state.apply(conn, event['id'], event['ts'], [state.Item(kind='decision', authority='user-reply',
                text=quote, start=a, end=b, line=(store.event_text(event) or '').count('\n', 0, a) + 1)])
            items = conn.execute('SELECT * FROM items WHERE event=? AND start>=? AND end<=?', (event['id'], a, b)).fetchall()
        # A typed control is never classified from its free-text reason as domain prose.
        end = text.find('\n') if '\n' in text else len(text)
        by = state.apply(conn, row['id'], row['ts'], [state.Item(kind='user_action', authority='host',
            text=text[:end], start=0, end=end, line=1, status='record')])[0]
        for item in items:
            if action['verb'] == 'supersede':
                state._set(conn, item['id'], 'superseded', by, 'legacy user supersede')
                continue
            # A confirmation older than its automatic correction does not defeat that newer source.
            later = conn.execute('SELECT i.ts,e.meta FROM items i JOIN events e ON e.id=i.event WHERE i.id=?',
                                 (item['superseded_by'],)).fetchone()
            if action['verb'] == 'confirm' and later is not None:
                old, new = json.loads(row['meta']), json.loads(later['meta'])
                newer = (new['legacy_source_id'] > old['legacy_action_order']
                         if old.get('legacy_workspace') == new.get('legacy_workspace') and 'legacy_source_id' in new
                         else later['ts'] > row['ts'])
                if newer:
                    continue
            status = 'open' if item['kind'] in ('goal', 'todo', 'question', 'issue') else 'current'
            state._set(conn, item['id'], status, by, 'legacy user ' + action['verb'])
            if item['authority'] not in state.USER_AUTHORITY:
                conn.execute("UPDATE items SET authority='user-reply',kind='decision' WHERE id=?", (item['id'],))
                if item['authority'] not in state.LINKING:
                    state._link(conn, item['id'], item['terms'].split(), 'decision')
                else:
                    conn.execute('DELETE FROM open_terms WHERE item=?', (item['id'],))
    if gaps and store.withheld() is None:
        store.set_meta('current_withheld', json.dumps({'reason': 'legacy-user-action', 'unresolved': len(gaps),
            'message': 'A retained 0.1 owner action cannot be bound to an exact retained target span. '
                       'Current and automatic capture are withheld for this store; exact sources remain readable.'}))
