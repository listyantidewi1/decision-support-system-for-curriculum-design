"""Which sentences the annotation page sends to the collector on a save (`save-sync-v1`).

The page keeps, for one visit, a copy of each sentence's record as the collector holds it,
and sends a sentence only when its record differs from that copy. Until 2026-12-30 the copy
started EMPTY in every new visit, so the first save of a visit sent every sentence the
annotator had already done, one request each. The interim look at the pilot (EXP-091) found
it in the collector's event trail as bursts of 7 up to 100 saves; the last took 28 seconds.
Three consequences: the wait grows with every sentence done (minutes in the main set); the
collector's "last saved" time of every sentence became the time of the visit; and a second
tab left open with an older copy would have written that copy over newer answers on its
first save.

Now the copy starts as what the collector returned when the visit began (`snapshot`), so a
save sends the sentences this visit changed and no others (`changed`). A sentence whose
request fails is not marked as sent and goes again with the next save, as before.

Nothing here reads or changes an answer: the two functions compare and copy records. Local
mode (no collector) writes the whole file as it always did and does not use this module.
"""
from __future__ import annotations

import json

VERSION = "save-sync-v1"
META_KEY = "_meta"


def _is_record(sid, rec) -> bool:
    return sid != META_KEY and isinstance(rec, dict)


def copy_of(rec: dict) -> dict:
    """An independent copy of one record, as the collector would give it back (JSON)."""
    return json.loads(json.dumps(rec))


def snapshot(ann: dict | None) -> dict:
    """The records of `ann` as the collector holds them now: the starting point of a visit."""
    return {sid: copy_of(rec) for sid, rec in (ann or {}).items() if _is_record(sid, rec)}


def changed(ann: dict | None, synced: dict | None) -> list[str]:
    """The sentence ids whose record differs from the collector's copy, in `ann`'s order."""
    synced = synced or {}
    return [sid for sid, rec in (ann or {}).items()
            if _is_record(sid, rec) and synced.get(sid) != rec]
