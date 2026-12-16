"""Bounded, consistent owner exports of project records (snapshot metadata only)."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from kohaku.projects.models import utc_now
from kohaku.projects.store import RecordNotFoundError, WorkStore, WorkStoreError

MAX_EXPORT_BYTES = 32 * 1024 * 1024


class ProjectExportTooLargeError(WorkStoreError):
    """The serialized export exceeds the in-memory response limit."""


# Presentation rows bind projects through items_json, not a project_id column.
# Resolve older items that omitted project_id through their durable record ids.
PROJECT_PRESENTATION_ITEM_SQL = """
json_extract(item.value, '$.project_id') = :project
       OR (json_extract(item.value, '$.item_type') = 'project'
           AND json_extract(item.value, '$.item_id') = :project)
       OR (json_extract(item.value, '$.item_type') = 'outcome'
           AND json_extract(item.value, '$.item_id') IN
               (SELECT id FROM outcomes WHERE project_id = :project))
       OR (json_extract(item.value, '$.item_type') = 'assignment'
           AND json_extract(item.value, '$.item_id') IN
               (SELECT id FROM assignments WHERE project_id = :project))
       OR (json_extract(item.value, '$.item_type') IN ('question','decision','proposal')
           AND json_extract(item.value, '$.item_id') IN
               (SELECT id FROM work_entries WHERE project_id = :project))
"""
PROJECT_PRESENTATIONS_SQL = f"""
    SELECT DISTINCT p.* FROM delivered_presentations p, json_each(p.items_json) item
    WHERE {PROJECT_PRESENTATION_ITEM_SQL}
"""


def _decoded_row(row: sqlite3.Row) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in row.keys():
        value: Any = row[key]
        if key.endswith('_json') or key == 'preview':
            result[key.removesuffix('_json')] = json.loads(value) if value is not None else None
        else:
            result[key] = value
    return result


async def export_project(store: WorkStore, project_id: str) -> bytes:
    """Export every project-scoped table in one read transaction, bounded as encoded.

    Schema identifiers come only from SQLite metadata and are quoted. Keeping table
    discovery here ensures a new project-scoped table cannot silently be omitted.
    No blob filesystem is read. WorkStore has no token/credential columns; this is
    an owner archive of user content, which can itself contain sensitive text.
    """
    def read(conn: sqlite3.Connection) -> bytes:
        if conn.execute('SELECT 1 FROM projects WHERE id=?', (project_id,)).fetchone() is None:
            raise RecordNotFoundError(f'Project {project_id!r} not found')
        output = bytearray()
        encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(',', ':'))

        def append(value: object) -> None:
            for chunk in encoder.iterencode(value):
                encoded = chunk.encode('utf-8')
                if len(output) + len(encoded) > MAX_EXPORT_BYTES:
                    raise ProjectExportTooLargeError('Project export exceeds the 32 MiB limit.')
                output.extend(encoded)

        append({'format': 'kohaku.project-export', 'version': 1,
                'exported_at': utc_now().isoformat()})
        output[-1:] = b',"tables":{'
        tables = [str(row[0]) for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name",
        )]
        first = True
        for table in tables:
            quoted = '"' + table.replace('"', '""') + '"'
            columns = {str(row[1]) for row in conn.execute(f'PRAGMA table_info({quoted})')}
            if table == 'projects':
                rows = conn.execute('SELECT * FROM projects WHERE id=?', (project_id,))
            elif table == 'delivered_presentations':
                rows = conn.execute(PROJECT_PRESENTATIONS_SQL, {'project': project_id})
            elif 'project_id' in columns:
                rows = conn.execute(f'SELECT * FROM {quoted} WHERE project_id=?', (project_id,))
            else:
                continue
            if not first:
                output.extend(b',')
            first = False
            append(table)
            output.extend(b':[')
            first_row = True
            for row in rows:
                if not first_row:
                    output.extend(b',')
                first_row = False
                decoded = _decoded_row(row)
                if table == 'delivered_presentations':
                    # Mixed cards must not export another project's labels/items.
                    decoded['items'] = [json.loads(str(item[0])) for item in conn.execute(
                        f"SELECT item.value FROM json_each(:items) item WHERE {PROJECT_PRESENTATION_ITEM_SQL}",
                        {'items': row['items_json'], 'project': project_id},
                    )]
                append(decoded)
            output.extend(b']')
        output.extend(b'}}')
        if len(output) > MAX_EXPORT_BYTES:
            raise ProjectExportTooLargeError('Project export exceeds the 32 MiB limit.')
        return bytes(output)

    return await store.run_read(read)
