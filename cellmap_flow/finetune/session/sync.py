"""Bringing painted chunks from MinIO back to the volumes on disk.

The browser paints into MinIO; the trainer reads the volume on disk. A sync
lists a volume's chunks in the bucket with their ETags, copies the ones that
changed since the last sync into the volume's own zarr, and records what it
saw in the volume's registry record (``chunk_sync_state``). Local disk is the
source of truth: nothing on disk is ever deleted because MinIO lacks it.

``state`` is the dashboard's ``minio_state`` and ``volumes`` its volume
registry, passed to every call; only the lock and the failure counter of
the periodic sync are kept here.

MinIO is read with s3fs (and zarr-python over it, for the metadata), which
take the session's own credentials; tensorstore, under worldarray, takes S3
credentials only from the environment.
"""

import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional

import s3fs
import worldarray as wa
import zarr

from cellmap_flow.finetune.json_files import replace
from cellmap_flow.finetune.session import minio
from cellmap_flow.finetune.session.volume import NotAnAnnotationVolume, read_volume

logger = logging.getLogger(__name__)

# One sync at a time. The periodic thread, the Save button, submit and
# restart all call these, and two of them diffing the same chunk state and
# downloading the same chunks at once would race each other over both.
# Reentrant, since a full sync syncs each volume.
_sync_lock = threading.RLock()

SYNC_PERIOD_SECONDS = 30
# How often a periodic sync that keeps failing says so, in seconds.
SYNC_FAILURE_WARNING_INTERVAL = 300
_sync_failures = {"count": 0, "last_warned": None}


def chunk_version(entry) -> str:
    """What identifies one version of a remote chunk: its ETag, from a listing.

    The ETag changes with the content. LastModified has one-second
    resolution: two brush strokes to the same chunk within a second, with a
    sync between them, would leave the second stroke unsynced for good.
    LastModified and size are only the fallback for a store that lists no
    ETag.
    """
    if not isinstance(entry, dict):
        return ""
    etag = entry.get("ETag") or entry.get("etag")
    if etag:
        return str(etag).strip('"')
    return f"{entry.get('LastModified')}:{entry.get('size')}"


def copy_chunks_parallel(s3, copy_pairs) -> set:
    """Copy ``(src, dst)`` chunk files from MinIO in parallel.

    Each chunk is downloaded to a temporary file beside its destination and
    moved into place with os.replace, so a reader -- the trainer on its LSF
    node reads this same volume -- sees the old chunk or the new one, never
    a half-written file (which blosc rejects).

    As many at once as the job has threads (worldarray's thread_budget).
    Returns the source paths that could not be copied. Their chunks keep
    what was on disk, and the caller must not record them as synced.
    """
    if not copy_pairs:
        return set()

    def copy_one(src, dst):
        dst = Path(dst)
        # Dot-prefixed, so nothing that lists chunk keys (z.y.x) sees it.
        tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.part")
        try:
            s3.get(src, str(tmp))
            replace(tmp, dst)
        finally:
            if tmp.exists():
                tmp.unlink()

    failed = set()
    with ThreadPoolExecutor(max_workers=max(1, min(len(copy_pairs), wa.thread_budget()))) as executor:
        futures = {executor.submit(copy_one, src, dst): src for src, dst in copy_pairs}
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as e:
                failed.add(futures[fut])
                logger.warning(f"Could not sync chunk {futures[fut]}: {e}; will retry next sync.")
    return failed


def sync_zarr_group_metadata(s3, src_path, dst_path) -> set:
    """Sync a zarr group's structure and metadata from MinIO to local disk.

    Creates the arrays of ``src_path`` that ``dst_path`` does not have yet,
    and copies the attrs. An array that exists locally with a different
    shape, chunking or dtype is left alone and reported: re-creating it
    would delete every local chunk of that array, which the "never delete
    on-disk chunks" rule of diff_and_sync_chunks exists to prevent.

    Returns the keys of the arrays whose local layout does not match
    MinIO's. The caller must not copy chunks into those, since they would
    not fit.
    """
    src_group = zarr.open_group(store=s3fs.S3Map(root=src_path, s3=s3), mode="r")
    dst_group = zarr.open_group(store=zarr.DirectoryStore(str(dst_path)), mode="a")

    mismatched = set()
    for key in src_group.array_keys():
        src_array = src_group[key]
        if key in dst_group:
            dst_array = dst_group[key]
            if (
                tuple(dst_array.shape) != tuple(src_array.shape)
                or tuple(dst_array.chunks) != tuple(src_array.chunks)
                or dst_array.dtype != src_array.dtype
            ):
                logger.error(
                    f"Local array {dst_path}/{key} ({dst_array.shape}, chunks "
                    f"{dst_array.chunks}, {dst_array.dtype}) does not match MinIO's "
                    f"({src_array.shape}, chunks {src_array.chunks}, {src_array.dtype}); "
                    "leaving the local array and its chunks as they are, and not syncing it."
                )
                mismatched.add(key)
                continue
        else:
            dst_group.create_dataset(
                key,
                shape=src_array.shape,
                chunks=src_array.chunks,
                dtype=src_array.dtype,
                fill_value=0,
            )
        dst_group[key].attrs.update(src_array.attrs)

    dst_group.attrs.update(src_group.attrs)
    return mismatched


def diff_and_sync_chunks(s3, s0_path, dst_s0_path, known_state, force=False) -> tuple:
    """Copy the chunks of MinIO's ``s0_path`` that changed since ``known_state`` to disk.

    Local disk is the source of truth: YAML imports are written locally
    first and only later mirrored to MinIO, and painted scribbles flow
    MinIO -> local through this function. Nothing on disk is ever deleted
    because MinIO lacks it: a chunk absent from a listing is almost always a
    transient (a truncated page, an ``mc mirror`` in flight, a server
    restart, a network blip), not a real erase, since painting background
    over a chunk in neuroglancer rewrites the chunk file rather than
    removing it. Trusting one bad listing once wiped 3456 chunks of a
    session from disk.

    Returns ``(changed_keys, remote_state)``: the chunks copied, and the
    state to record as synced. A chunk that failed to copy is left out of
    ``changed_keys`` and keeps its previous state (or none) in
    ``remote_state``, so the next sync tries it again.
    """
    try:
        # One listing, with each object's ETag: no per-chunk HEAD request.
        entries = s3.ls(s0_path, detail=True)
    except FileNotFoundError:
        # The bucket has no annotation/s0 yet (nothing painted): keep what
        # is on disk, and look again next cycle.
        return [], dict(known_state)
    except Exception as e:
        logger.warning(f"diff_and_sync_chunks: s3.ls({s0_path}) failed: {e}; "
                       "treating as transient, skipping sync this cycle.")
        return [], dict(known_state)

    remote_state = {}
    for entry in entries:
        name = (entry.get("name") or entry.get("Key") or "") if isinstance(entry, dict) else str(entry)
        key = Path(name).name
        # A chunk of the three-dimensional labels: z.y.x, whole numbers.
        if wa.parse_chunk_key(key, "zarr2", separator=".", ndim=3) is not None:
            remote_state[key] = chunk_version(entry)

    changed = [k for k, v in remote_state.items() if force or known_state.get(k) != v]
    if not changed:
        return [], remote_state

    # Copy, never delete: the recorded state loses a key MinIO stops
    # listing, but the chunk file on disk stays.
    dst_s0_path = Path(dst_s0_path)
    dst_s0_path.mkdir(parents=True, exist_ok=True)
    failed = {
        Path(src).name
        for src in copy_chunks_parallel(
            s3, [(f"{s0_path}/{k}", str(dst_s0_path / k)) for k in changed]
        )
    }
    for key in failed:
        if key in known_state:
            remote_state[key] = known_state[key]
        else:
            remote_state.pop(key, None)
    return [k for k in changed if k not in failed], remote_state


def volume_record(volume_id, zarr_path=None, *, volumes):
    """The registry record of ``volume_id``, rebuilt from ``zarr_path`` if need be.

    When the registry has none yet (after a dashboard restart, say), the
    record is rebuilt from ``zarr_path``'s attrs and registered. None if
    neither gives one.
    """
    if volume_id in volumes:
        return volumes[volume_id]
    if zarr_path is None:
        return None
    try:
        # Syncing needs no geometry; a volume without it syncs, and the
        # manifest refuses it (build_manifest).
        record = read_volume(zarr_path, require_geometry=False)
    except NotAnAnnotationVolume:
        return None
    except Exception as e:
        logger.error(f"Error reconstructing volume metadata for {volume_id}: {e}")
        return None
    volumes[volume_id] = record
    return record


def sync_volume(volume_id, force=False, zarr_path=None, *, state, volumes) -> bool:
    """Pull an annotation volume's changed chunks from MinIO to local disk.

    Syncs the annotation group's metadata, then diffs MinIO's chunk listing
    against what was last synced and copies the chunks that changed. The
    trainer reads the volume itself, through the session's manifest.
    Returns True if any chunk was pulled.

    The chunks go to the volume's own zarr: ``zarr_path`` (a resumed copy),
    else the registered one, else -- only for a volume this dashboard has no
    record of -- ``<output_base>/<volume_id>.zarr``. output_base is fixed by
    the first ensure_serving of the dashboard's life, so a volume created
    under another output path would have its strokes land in the first
    session's directory, where its trainer never looks.
    """
    with _sync_lock:
        if not state["ip"] or not state["port"]:
            logger.warning("MinIO not initialized, skipping volume sync")
            return False
        try:
            zarr_name = f"{volume_id}.zarr"
            local_zarr_path = zarr_path or (volumes.get(volume_id) or {}).get("zarr_path")
            if not local_zarr_path:
                if not state.get("output_base"):
                    logger.warning(f"No local path for volume {volume_id}, skipping")
                    return False
                local_zarr_path = os.path.join(state["output_base"], zarr_name)
            record = volume_record(volume_id, local_zarr_path, volumes=volumes)
            if record is None:
                logger.warning(f"No metadata for volume {volume_id}, skipping")
                return False

            s3 = minio.make_s3_filesystem(state)
            src_annotation = f"{state['bucket']}/{zarr_name}/annotation"
            if not s3.exists(src_annotation):
                return False
            dst_annotation = Path(local_zarr_path) / "annotation"
            dst_annotation.mkdir(parents=True, exist_ok=True)
            # A local s0 laid out unlike MinIO's is left alone: its chunks
            # would not fit.
            if "s0" in sync_zarr_group_metadata(s3, src_annotation, dst_annotation):
                return False

            changed, remote_state = diff_and_sync_chunks(
                s3,
                f"{src_annotation}/s0",
                dst_annotation / "s0",
                record.get("chunk_sync_state", {}),
                force=force,
            )
            if not changed:
                return False
            logger.info(f"Synced {len(changed)} changed chunks for volume {volume_id}")
            record["chunk_sync_state"] = remote_state
            return True
        except Exception:
            logger.exception(f"Error syncing annotation volume {volume_id}")
            return False


def sync_all(force: bool = True, *, state, volumes) -> int:
    """Sync every registered annotation volume from MinIO to local disk.

    The registry's volumes, not the bucket's. The bucket keeps every volume
    MinIO ever served from its data directory: one retired by Use this model
    (store.SessionStore.retire_volume), and every volume of a resumed
    session's source whose ``.minio`` came along. Synced from the bucket's
    listing, each of those would be registered as it went (volume_record),
    back into the session it had left.

    Returns the number of volumes that had changed chunks, or -1 if MinIO
    is not initialized.
    """
    with _sync_lock:
        if not state.get("ip") or not state.get("port"):
            logger.info("MinIO not initialized, skipping annotation sync")
            return -1

        # DEBUG: the periodic sync runs this every 30 s.
        logger.debug(f"Syncing all annotations from MinIO (force={force})...")
        volume_ids = list(volumes)
        synced = sum(1 for volume_id in volume_ids if sync_volume(volume_id, force=force, state=state, volumes=volumes))

        # Say whether nothing changed or something is broken. A count of the
        # volumes that changed alone prints the same line for the healthy
        # idle case and a broken sync, which made a real sync failure take a
        # day to spot; sync_volume logs each failure itself.
        if synced:
            summary = f"{synced} updated, {len(volume_ids) - synced} unchanged"
        else:
            summary = f"no changes ({len(volume_ids)} checked)"
        logger.info(f"Annotation sync: {summary}")
        return synced


def retire_volume(volume_id, store, *, state) -> Optional[str]:
    """Pull a volume's last strokes from MinIO, then take it out of the
    session, kept on disk (``store``'s SessionStore.retire_volume); returns
    where it went, as that does.

    Both under the sync's lock: a periodic sync between the two, or during
    the move, would write chunks into the zarr as it moved and make its old
    path again. What MinIO holds of it stays there, unsynced from then on.
    """
    with _sync_lock:
        sync_volume(volume_id, state=state, volumes=store.volumes())
        return store.retire_volume(volume_id)


def periodic_sync_once(*, state, volumes) -> None:
    """One round of the periodic sync; failures are warned about, not hidden."""
    try:
        if not state["output_base"] or not state["ip"] or not state["port"]:
            return
        # Pull annotations to disk, and stop there. This thread must never
        # write to the viewer: python owns the whole state document, so any
        # write makes the browser run `trackable.reset(); restoreState(...)`
        # and rebuild every layer -- taking the draw tool out of the user's
        # hand and dropping whatever strokes were still buffered behind the
        # brush's commit debounce. The annotated-regions boxes are refreshed
        # on demand instead, from the "Redraw Annotated Regions" button.
        sync_all(force=False, state=state, volumes=volumes)
        if _sync_failures["count"]:
            logger.info(f"Periodic annotation sync recovered after {_sync_failures['count']} failure(s)")
        _sync_failures.update(count=0, last_warned=None)
    except Exception as e:
        # A warning, once per interval rather than every 30 s: at DEBUG, a
        # sync outage went unnoticed until training ran on stale
        # annotations.
        _sync_failures["count"] += 1
        now = time.monotonic()
        last = _sync_failures["last_warned"]
        if last is None or now - last >= SYNC_FAILURE_WARNING_INTERVAL:
            _sync_failures["last_warned"] = now
            logger.warning(
                f"Periodic annotation sync failed ({_sync_failures['count']} time(s) in a row): {e}. "
                "Painted annotations are not reaching disk until it recovers."
            )


def periodic_sync(*, state, volumes) -> None:
    """The periodic sync thread's loop: a round every SYNC_PERIOD_SECONDS, forever."""
    while True:
        time.sleep(SYNC_PERIOD_SECONDS)
        periodic_sync_once(state=state, volumes=volumes)


def start_periodic_sync(state, volumes) -> None:
    """Start the periodic annotation sync thread if not already running."""
    if state["sync_thread"] is None or not state["sync_thread"].is_alive():
        thread = threading.Thread(
            target=periodic_sync, kwargs={"state": state, "volumes": volumes}, daemon=True
        )
        thread.start()
        state["sync_thread"] = thread
        logger.info("Started periodic annotation sync thread")
