"""Where the files of a run leave the node: ``s3://bucket/prefix`` (boto3, the node's role) or a directory.

    python -m mrgym_verl.store put LOCAL URI          one file
    python -m mrgym_verl.store get URI LOCAL          one file; exit 1 when it does not exist
    python -m mrgym_verl.store exists URI
    python -m mrgym_verl.store ls URI
    python -m mrgym_verl.store down URI DIR           every object under URI that DIR does not have yet
    python -m mrgym_verl.store up DIR URI             every file of DIR (new or changed since the last pass)
    python -m mrgym_verl.store loop DIR URI [SECONDS] ``up`` every SECONDS (45) until killed

The directory form is what the local simulation uses in place of a bucket: the same code path, another scheme.
Nothing is ever deleted at the destination (the job role cannot delete; a failed run needs a new run id).
Files ending in ``.tmp`` (and ``.tmp<pid>``) are never uploaded: writers here write a temporary file and rename it.

Checkpoints: ``publish_checkpoint`` copies a finished ``global_step_N`` folder, then writes its ``MANIFEST.json`` (every
file with its size) and only then ``LATEST``. ``up`` keeps that order when it mirrors a folder: the files first, the
manifests after them, ``LATEST`` last, as it read them when the pass began, and not at all in a pass in which an upload
failed. So a ``LATEST`` at the destination names a checkpoint whose files arrived before it. ``restore_checkpoint`` does
not rely on that: it checks the folder against its manifest and, when files are missing or short (an upload that was
interrupted, a destination written by an earlier version in the old order), falls back to the newest checkpoint that
is complete. The earlier track lost hours to a checkpoint that existed only on a preempted node.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time

_TMP = re.compile(r"\.tmp\d*$")
MANIFEST, LATEST = "MANIFEST.json", "LATEST"
MANIFEST_SCHEMA = "mrgym-verl-checkpoint/1"
_STEP = re.compile(r"^global_step_(\d+)$")


class Store:
    def __init__(self, uri: str):
        self.uri = uri.rstrip("/")
        self.s3 = self.uri.startswith("s3://")
        if self.s3:
            import boto3
            self.bucket, _, self.prefix = self.uri[5:].partition("/")
            self.client = boto3.client("s3")
        else:
            self.root = os.path.abspath(self.uri)

    def _key(self, rel: str) -> str:
        rel = rel.strip("/")
        if self.s3:
            return "/".join(x for x in (self.prefix, rel) if x)
        return os.path.join(self.root, rel) if rel else self.root

    def put(self, local: str, rel: str) -> None:
        if self.s3:
            self.client.upload_file(local, self.bucket, self._key(rel))
        else:
            dst = self._key(rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(local, dst + ".part")
            os.replace(dst + ".part", dst)

    def get(self, rel: str, local: str) -> bool:
        os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
        if self.s3:
            try:
                self.client.download_file(self.bucket, self._key(rel), local)
                return True
            except Exception as e:  # noqa: BLE001  botocore.exceptions.ClientError 404
                if "404" in str(e) or "Not Found" in str(e) or "NoSuchKey" in str(e):
                    return False
                raise
        src = self._key(rel)
        if not os.path.isfile(src):
            return False
        shutil.copyfile(src, local)
        return True

    def exists(self, rel: str) -> bool:
        if self.s3:
            r = self.client.list_objects_v2(Bucket=self.bucket, Prefix=self._key(rel), MaxKeys=1)
            return any(o["Key"] == self._key(rel) for o in r.get("Contents", []))
        return os.path.isfile(self._key(rel))

    def ls(self, rel: str = "") -> list[str]:
        """Relative keys of every object under ``rel``."""
        if self.s3:
            base, out, token = self._key(rel), [], None
            base = base + "/" if base and not base.endswith("/") else base
            while True:
                kw = dict(Bucket=self.bucket, Prefix=base)
                if token:
                    kw["ContinuationToken"] = token
                r = self.client.list_objects_v2(**kw)
                out += [o["Key"][len(base):] for o in r.get("Contents", []) if not o["Key"].endswith("/")]
                token = r.get("NextContinuationToken")
                if not token:
                    return sorted(out)
        base, out = self._key(rel), []
        for root, _, files in os.walk(base):
            out += [os.path.relpath(os.path.join(root, f), base) for f in files if not f.endswith(".part")]
        return sorted(out)

    def sizes(self, rel: str = "") -> dict[str, int]:
        """``{relative key: bytes}`` of every object under ``rel``."""
        if self.s3:
            base, out, token = self._key(rel), {}, None
            base = base + "/" if base and not base.endswith("/") else base
            while True:
                kw = dict(Bucket=self.bucket, Prefix=base)
                if token:
                    kw["ContinuationToken"] = token
                r = self.client.list_objects_v2(**kw)
                out.update({o["Key"][len(base):]: int(o["Size"]) for o in r.get("Contents", []) if not o["Key"].endswith("/")})
                token = r.get("NextContinuationToken")
                if not token:
                    return out
        base, out = self._key(rel), {}
        for root, _, files in os.walk(base):
            for f in files:
                if not f.endswith(".part"):
                    path = os.path.join(root, f)
                    out[os.path.relpath(path, base).replace(os.sep, "/")] = os.path.getsize(path)
        return out

    def put_text(self, rel: str, text: str) -> None:
        if self.s3:
            self.client.put_object(Bucket=self.bucket, Key=self._key(rel), Body=text.encode())
        else:
            dst = self._key(rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst + ".part", "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(dst + ".part", dst)

    def get_text(self, rel: str) -> str | None:
        if self.s3:
            try:
                return self.client.get_object(Bucket=self.bucket, Key=self._key(rel))["Body"].read().decode()
            except Exception as e:  # noqa: BLE001
                if "NoSuchKey" in str(e) or "404" in str(e):
                    return None
                raise
        try:
            with open(self._key(rel), encoding="utf-8") as f:
                return f.read()
        except OSError:
            return None


def down(store: Store, local_dir: str, rel: str = "") -> int:
    n = 0
    for key in store.ls(rel):
        dst = os.path.join(local_dir, key)
        if not os.path.exists(dst):
            store.get("/".join(x for x in (rel.strip("/"), key) if x), dst)
            n += 1
    return n


def up(store: Store, local_dir: str, rel: str = "", seen: dict | None = None) -> int:
    """Upload every new or changed file of ``local_dir``. Markers go last: the manifests after every other file, ``LATEST``
    after the manifests, each with the content it had when the pass began (a checkpoint that is published while the pass
    runs gets its marker in the next pass, after its files). In a pass in which an upload failed no marker is uploaded."""
    seen, n, failed = {} if seen is None else seen, 0, 0
    key = lambda path: "/".join(x for x in (rel.strip("/"), os.path.relpath(path, local_dir).replace(os.sep, "/")) if x)   # noqa: E731
    files, markers = [], []
    for root, _, names in os.walk(local_dir):
        for f in names:
            path = os.path.join(root, f)
            if _TMP.search(f):
                continue
            try:
                st = os.stat(path)
                sig = (st.st_mtime_ns, st.st_size)
                if seen.get(path) == sig:
                    continue
                if f in (MANIFEST, LATEST):
                    with open(path, encoding="utf-8") as fh:
                        markers.append((f == LATEST, path, sig, fh.read()))
                else:
                    files.append((path, sig))
            except OSError:
                continue
    for path, sig in files:
        try:
            store.put(path, key(path))
            seen[path] = sig
            n += 1
        except Exception as e:  # noqa: BLE001  the next pass tries again
            failed += 1
            print("upload failed", path, e, flush=True)
    if failed:
        print(f"{failed} upload(s) failed: the markers ({', '.join(sorted({os.path.basename(m[1]) for m in markers})) or 'none new'}) wait for the next pass", flush=True)
        return n
    for _, path, sig, text in sorted(markers, key=lambda m: m[0]):
        try:
            store.put_text(key(path), text)
            seen[path] = sig
            n += 1
        except Exception as e:  # noqa: BLE001
            print("upload failed", path, e, flush=True)
            break                                                        # no LATEST after a manifest that did not arrive
    return n


# ------------------------------------------------------------------ checkpoints
def _local_sizes(folder: str) -> dict[str, int]:
    out = {}
    for root, _, names in os.walk(folder):
        for f in names:
            if f != MANIFEST and not _TMP.search(f) and not f.endswith(".part"):
                path = os.path.join(root, f)
                out[os.path.relpath(path, folder).replace(os.sep, "/")] = os.path.getsize(path)
    return out


def publish_checkpoint(checkpoint_dir: str, dest_uri: str, global_step: int, extra: dict | None = None) -> dict:
    """Copy ``checkpoint_dir`` (``global_step_N``) to the destination: its files, then its manifest, then ``LATEST``.
    Returns what ``LATEST`` holds, with ``published``: False when a file did not arrive. Then neither the manifest nor
    ``LATEST`` is written, the last complete checkpoint stays the newest, and training goes on (the next save tries again)."""
    name = os.path.basename(os.path.normpath(checkpoint_dir))              # global_step_N
    store = Store(dest_uri)
    files = _local_sizes(checkpoint_dir)
    n = up(store, checkpoint_dir, name)
    at_dest = store.sizes(name)
    short = sorted(k for k, size in files.items() if at_dest.get(k) != size)
    latest = dict(global_step=int(global_step), folder=name, files=n, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **(extra or {}))
    if short or not files:
        print(f"[mrgym] {name}: {len(short)} of {len(files)} file(s) did not reach {dest_uri} (first: {short[0] if short else '-'}); LATEST was not moved", flush=True)
        return dict(latest, published=False)
    store.put_text(f"{name}/{MANIFEST}", json.dumps(dict(schema=MANIFEST_SCHEMA, global_step=int(global_step), folder=name, files=files), indent=1))
    store.put_text(LATEST, json.dumps(latest))
    return dict(latest, published=True)


def latest_checkpoint(dest_uri: str) -> dict | None:
    text = Store(dest_uri).get_text(LATEST)
    return json.loads(text) if text else None


def incomplete(store: Store, folder: str, files_at_least: int | None = None) -> str | None:
    """Why the checkpoint folder at the destination cannot be restored, or None when it is complete: every file of its
    manifest is there with the size the manifest states. A folder without a manifest (written by an earlier version) is
    accepted only on the file count that its ``LATEST`` states (``files_at_least``)."""
    have = store.sizes(folder)
    text = store.get_text(f"{folder}/{MANIFEST}") if MANIFEST in have else None
    have.pop(MANIFEST, None)
    if not text:
        if files_at_least is None:
            return "it has no manifest"
        return None if len(have) >= files_at_least > 0 else f"it has no manifest and holds {len(have)} file(s) where LATEST counted {files_at_least}"
    try:
        want = json.loads(text)["files"]
    except (ValueError, KeyError, TypeError):
        return "its manifest cannot be read"
    bad = sorted(k for k, size in want.items() if have.get(k) != size)
    if bad or not want:
        return f"{len(bad)} of {len(want)} file(s) of its manifest are missing or short (first: {bad[0] if bad else '-'})"
    return None


def restore_checkpoint(dest_uri: str, ckpt_dir: str) -> int | None:
    """Pull the newest complete published checkpoint into ``ckpt_dir`` and write verl's tracker file. Returns its step, or
    None when the destination holds no complete checkpoint (the run then starts from the base model)."""
    latest = latest_checkpoint(dest_uri)
    if not latest:
        return None
    store = Store(dest_uri)
    steps = sorted({int(m.group(1)) for m in (_STEP.match(k.split("/")[0]) for k in store.sizes()) if m}, reverse=True)
    named = int(latest["global_step"])
    for step in [named] + [s for s in steps if s < named]:
        folder = latest["folder"] if step == named else f"global_step_{step}"
        why = incomplete(store, folder, int(latest.get("files") or 0) if step == named else None)
        if why:
            print(f"[mrgym] {'LATEST names ' if step == named else ''}{folder} at {dest_uri}: not restored, {why}", flush=True)
            continue
        local = os.path.join(ckpt_dir, folder)
        got = down(store, local, folder)
        want = store.sizes(folder)
        want.pop(MANIFEST, None)
        for k, size in want.items():                                     # a file left short by an earlier, interrupted download
            if os.path.getsize(os.path.join(local, k)) != size:
                store.get(f"{folder}/{k}", os.path.join(local, k))
                got += 1
        with open(os.path.join(ckpt_dir, "latest_checkpointed_iteration.txt"), "w", encoding="utf-8") as f:
            f.write(str(step))
        print(f"[mrgym] restored {folder} from {dest_uri} ({got} file(s) pulled)" + ("" if step == named else f"; LATEST named global_step_{named}"), flush=True)
        return step
    print(f"[mrgym] {dest_uri} holds no complete checkpoint: nothing restored", flush=True)
    return None


def _split_file(uri: str) -> tuple[Store, str]:
    head, _, name = uri.rstrip("/").rpartition("/")
    return Store(head), name


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd, rest = argv[0], argv[1:]
    if cmd == "put":
        s, name = _split_file(rest[1])
        s.put(rest[0], name)
    elif cmd == "get":
        s, name = _split_file(rest[0])
        return 0 if s.get(name, rest[1]) else 1
    elif cmd == "exists":
        s, name = _split_file(rest[0])
        return 0 if s.exists(name) else 1
    elif cmd == "ls":
        print("\n".join(Store(rest[0]).ls()))
    elif cmd == "down":
        print("downloaded", down(Store(rest[0]), rest[1]), flush=True)
    elif cmd == "up":
        print("uploaded", up(Store(rest[1]), rest[0]), flush=True)
    elif cmd == "loop":
        store, seen, every = Store(rest[1]), {}, float(rest[2]) if len(rest) > 2 else 45.0
        while True:
            up(store, rest[0], "", seen)
            time.sleep(every)
    elif cmd == "restore":
        step = restore_checkpoint(rest[0], rest[1])
        print("" if step is None else step)
    else:
        raise SystemExit(f"unknown command {cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
