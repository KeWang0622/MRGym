"""A trained LoRA adapter as the folder a model server loads: ``adapter_config.json`` + ``adapter_model.safetensors``
(the PEFT layout; vLLM takes it as ``--lora-modules NAME=FOLDER``).

    python -m mrgym_verl.lora fetch    --uri URI --out DIR            what the adapter needs of URI, into DIR/src
    python -m mrgym_verl.lora convert  --dir DIR [--base MODEL]       a trainer checkpoint -> DIR/peft (needs torch, safetensors)
    python -m mrgym_verl.lora identity --dir DIR --name NAME          DIR/identity.json: what is served, and its hash
    python -m mrgym_verl.lora fits     --dir DIR --model-dir WEIGHTS  the adapter's layers against the base weights
    python -m mrgym_verl.lora setting  --records CAL [--identity DIR/identity.json | --name NAME] [--write]
    python -m mrgym_verl.lora fake     --out FOLDER                   a tiny adapter for the simulation (no model)

``node/calibrate.sh`` runs them in this order when ``CAL_ADAPTER_URI`` is set. ``URI`` is ``s3://bucket/path/...`` or a
directory, and holds one of

  * a PEFT adapter (the two files above; also ``actor/lora_adapter/`` inside a checkpoint): it is used as it is;
  * a ``global_step_N`` folder of the trainer, saved with ``checkpoint.save_lora_only`` and FSDP2 (``overrides.sh``):
    ``actor/model_world_size_W_rank_R.pt`` for R = 0 .. W-1 and ``actor/lora_train_meta.json`` (r, lora_alpha). Only
    these files and ``MANIFEST.json`` are downloaded; the optimizer state is not needed.

The conversion. File R is the state dict of rank R: the adapter's tensors under the names of the PEFT model
(``base_model.model.<layer>.lora_A.default.weight``), each cut along its first axis into W pieces (``torch.chunk``), piece
R in file R (an empty one where a tensor has fewer rows than there are ranks), with the shape of the whole. The adapter
file holds every tensor whole, the pieces joined in rank order,
under the name PEFT saves (``base_model.model.<layer>.lora_A.weight``); the config gets r and lora_alpha from
``lora_train_meta.json`` and, as ``target_modules``, the layers that have tensors. Refused: a layer without both
factors, factors that are not (r, in) and (out, r) with the r the run states, any other kind of LoRA tensor. ``fits``
compares in and out of every layer with the base weight of the same name, read from the headers of the weight files;
a layer whose name the files do not hold is counted and not judged.

A checkpoint is unpickled (``torch.load(weights_only=False)``: the pieces are ``DTensor`` objects): convert only
checkpoints of your own runs.

The hash (``sha256`` of the identity) is over what a server computes with: r, lora_alpha, the scaling switches of the
config, and name, type, shape and bytes of every tensor in name order. It does not depend on how the file is laid
out, so a checkpoint converted twice, or the same adapter saved by PEFT, has one hash.

One records folder, one model. ``setting`` compares the adapter of a job with ``run_config.json`` of a records folder
(``adapter``: name, URI, step, hash, the base model it is served on; absent for the base model) and refuses the base
model on an adapter's records, an adapter on the base model's, another adapter, and the same adapter on another base
model. ``--write`` puts the block there before the first episode.

What the tests cover, without torch: which tensors are taken and how they are named, joining the pieces, the config,
the file format, the hash, the comparison with base weights, the records rule, and the steps of ``convert`` with a
stand-in for torch (arrays of numpy). Reading a real checkpoint with torch (``_load_shards``: unpickling the pieces of
the ranks) and writing with ``safetensors.torch`` are covered by no test here.

Standard library only at import; ``store.py`` for URIs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import struct
import sys
import time

SCHEMA = "mrgym-verl-adapter/1"
RUN_SCHEMA = "mrgym-run/1"                       # of run_config.json (mrgym.agents.runner.RUN_SCHEMA; a test compares them)
CONFIG, WEIGHTS = "adapter_config.json", "adapter_model.safetensors"
PREFIX = "base_model.model."
SHARD = re.compile(r"^model_world_size_(\d+)_rank_(\d+)\.pt$")
STEP = re.compile(r"(?:^|/)global_step_(\d+)/?$")
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
TENSOR = re.compile(r"^(?:base_model\.model\.)?(.+)\.(lora_[AB])\.weight$")
ITEM = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}   # bytes per element
MAX_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)   # what a server takes as --max-lora-rank


class AdapterError(ValueError):
    pass


def _store():
    try:
        from . import store
    except ImportError:                          # run as a file, as the node scripts do with the image's interpreter
        import store
    return store


def _prod(shape) -> int:
    n = 1
    for x in shape:
        n *= int(x)
    return n


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _write_json(path: str, obj) -> None:
    tmp = f"{path}.{os.getpid()}.{os.urandom(4).hex()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.write("\n")
    os.replace(tmp, path)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ------------------------------------------------------------------ names: the trainer's state dict -> the adapter file
def peft_key(key: str) -> str | None:
    """The name of a tensor of the trainer's state dict in ``adapter_model.safetensors``: without the adapter's name
    (``...lora_A.default.weight`` -> ``...lora_A.weight``) and without what FSDP adds. None for a tensor that is not the
    adapter's (a base weight). Raises for a LoRA tensor of another kind (embeddings, DoRA magnitudes)."""
    parts = key.replace("_fsdp_wrapped_module.", "").split(".")
    at = [i for i, p in enumerate(parts) if p in ("lora_A", "lora_B")]
    if not at:
        if "lora_" in key:
            raise AdapterError(f"{key}: a LoRA tensor of a kind that is not converted (only lora_A and lora_B weights of linear layers are)")
        return None
    i, tail = at[-1], parts[at[-1] + 1:]
    if i == 0 or not (tail == ["weight"] or (len(tail) == 2 and tail[1] == "weight")):
        raise AdapterError(f"{key}: not <layer>.lora_A.<adapter>.weight or <layer>.lora_B.<adapter>.weight")
    name = ".".join(parts[:i + 1] + ["weight"])
    return name if name.startswith(PREFIX) else PREFIX + name


def layer_of(name: str) -> str:
    """``base_model.model.<layer>.lora_A.weight`` -> ``<layer>`` (the layer's name inside the base model)."""
    m = TENSOR.match(name)
    if not m:
        raise AdapterError(f"{name}: not a lora_A / lora_B weight")
    return m.group(1)


def _held(parts: list) -> list:
    """The pieces that hold something. A rank may hold nothing of a tensor with fewer rows than there are ranks: an
    empty piece, whatever its shape."""
    return [p for p in parts if _prod(p.shape)]


def _join(key: str, parts: list, whole, cat):
    """The whole tensor from what the ranks hold, and how it was made: ``"pieces"`` (joined in rank order) or ``"whole"``
    (every rank holds all of it; also a checkpoint of one rank)."""
    whole = tuple(int(x) for x in whole)
    held = _held(parts)
    dims = [tuple(int(x) for x in p.shape) for p in held]
    if held and all(d == whole for d in dims):
        return held[0], "whole" if len(held) == len(parts) else "pieces"
    if held and len({d[1:] for d in dims}) == 1 and (sum(d[0] for d in dims),) + dims[0][1:] == whole:
        return cat(held), "pieces"
    raise AdapterError(f"{key}: the pieces of the ranks {[tuple(int(x) for x in p.shape) for p in parts]} do not make the shape {whole}")


def assemble(shards: list, shapes: dict | None = None, r: int | None = None, cat=None) -> tuple[dict, dict]:
    """The adapter's tensors, whole and under their PEFT names, from the state dicts of the ranks.

    ``shards``  one dict per rank, in rank order: {name in the trainer's state dict: array}. An array is anything with
                ``.shape``: the rows of the tensor that rank holds, or the whole tensor.
    ``shapes``  {name: shape of the whole tensor} where the checkpoint states it (a tensor sharded by FSDP2 does).
                Without it the shape follows from the rank: lora_B is (out, r) in every piece, so lora_A is (r, in).
    ``r``       the rank the training run states; every layer is checked against it.
    ``cat``     joins a list of arrays along their first axis (default ``numpy.concatenate``; ``torch.cat`` in ``convert``).

    Returns ``({PEFT name: array}, facts)`` with the names sorted. Raises ``AdapterError`` for a checkpoint whose
    tensors are not the two factors of linear layers, complete and of one rank per layer."""
    if not shards:
        raise AdapterError("no file of the checkpoint was read")
    if cat is None:
        import numpy
        cat = lambda xs: numpy.concatenate(list(xs), 0)   # noqa: E731
    shapes, names = shapes or {}, {}
    for key in shards[0]:
        name = peft_key(key)
        if name is None:
            continue
        if name in names:
            raise AdapterError(f"{names[name]} and {key} are one tensor of the adapter ({name}): a checkpoint that holds one adapter is converted")
        names[name] = key
    if not names:
        raise AdapterError(f"no LoRA tensor among the {len(shards[0])} entries of the checkpoint (first: {next(iter(shards[0]), '-')})")
    for k, shard in enumerate(shards[1:], 1):
        other = {key for key in shard if peft_key(key) is not None}
        if other != set(names.values()):
            odd = sorted(other ^ set(names.values()))
            raise AdapterError(f"rank {k} holds other LoRA tensors than rank 0 ({len(odd)} differ; first: {odd[0]})")
    out, how, ranks = {}, set(), set()
    for layer in sorted({layer_of(n) for n in names}):
        a, b = f"{PREFIX}{layer}.lora_A.weight", f"{PREFIX}{layer}.lora_B.weight"
        if a not in names or b not in names:
            raise AdapterError(f"{layer}: lora_{'B' if a in names else 'A'} is missing; both factors of a layer are needed")
        pa, pb = [s[names[a]] for s in shards], [s[names[b]] for s in shards]
        ha, hb = _held(pa), _held(pb)
        for name, held in ((a, ha), (b, hb)):
            if not held:
                raise AdapterError(f"{names[name]}: no rank holds anything of it")
            odd = next((p for p in held if len(p.shape) != 2), None)
            if odd is not None:
                raise AdapterError(f"{names[name]}: {len(odd.shape)} axes; only the two-axis factors of linear layers are converted")
        rank = {int(p.shape[1]) for p in hb}
        if len(rank) != 1:
            raise AdapterError(f"{names[b]}: the ranks hold second axes {sorted(rank)}; one rank per layer")
        rank = rank.pop()
        whole_a = shapes.get(names[a]) or (rank, int(ha[0].shape[1]))
        ta, mode = _join(names[a], pa, whole_a, cat)
        # without a stated shape: lora_B is whole in every rank exactly where lora_A is, else its pieces are joined
        whole_b = shapes.get(names[b]) or ((int(hb[0].shape[0]) if mode == "whole" else sum(int(p.shape[0]) for p in hb)), rank)
        tb, mode_b = _join(names[b], pb, whole_b, cat)
        if int(ta.shape[0]) != rank or int(tb.shape[1]) != rank:
            raise AdapterError(f"{layer}: lora_A {tuple(ta.shape)} and lora_B {tuple(tb.shape)} are not (r, in) and (out, r)")
        if r is not None and rank != int(r):
            raise AdapterError(f"{layer}: rank {rank}, but the training run states r = {r}")
        out[a], out[b] = ta, tb
        how.update((mode, mode_b))
        ranks.add(rank)
    return dict(sorted(out.items())), dict(files=len(shards), joined=sorted(how), layers=len(out) // 2, tensors=len(out), ranks=sorted(ranks))


def adapter_config(r: int, lora_alpha, layers, base: str | None = None, task_type: str = "CAUSAL_LM") -> dict:
    """``adapter_config.json`` of a converted checkpoint: the fields PEFT and a server read. ``target_modules`` are the
    full names of the layers that have tensors, so that nothing else of the base model is touched."""
    alpha = float(lora_alpha)
    return dict(peft_type="LORA", task_type=str(task_type).rsplit(".", 1)[-1], base_model_name_or_path=base, inference_mode=True, r=int(r),
                lora_alpha=int(alpha) if alpha == int(alpha) else alpha, lora_dropout=0.0, target_modules=sorted(layers), bias="none",
                fan_in_fan_out=False, modules_to_save=None, use_rslora=False, use_dora=False)


def max_lora_rank(rank: int) -> int:
    """The smallest value a server takes as ``--max-lora-rank`` that holds an adapter of ``rank``."""
    return next((m for m in MAX_RANKS if m >= rank), int(rank))


# ------------------------------------------------------------------ the file format (safetensors), without a library
def write_safetensors(path: str, tensors: dict, metadata: dict | None = None) -> None:
    """``tensors``: {name: (type code as in ``ITEM``, shape, little-endian bytes)}, written in name order."""
    header, blobs, offset = {}, [], 0
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    for name in sorted(tensors):
        dtype, shape, data = tensors[name]
        n = ITEM[dtype] * _prod(shape)
        if len(data) != n:
            raise AdapterError(f"{name}: {len(data)} bytes for {dtype} {list(shape)} ({n} expected)")
        header[name] = {"dtype": dtype, "shape": [int(x) for x in shape], "data_offsets": [offset, offset + n]}
        blobs.append(data)
        offset += n
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(text)))
        f.write(text)
        for data in blobs:
            f.write(data)
    os.replace(tmp, path)


def read_table(path: str) -> list[dict]:
    """The tensors of a safetensors file from its header, in name order: ``[{name, dtype, shape, begin, end}]`` with the
    byte range of each in the file. Raises ``AdapterError`` for a file whose header and length disagree."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(8)
            n = struct.unpack("<Q", head)[0] if len(head) == 8 else 0
            if not 2 <= n <= min(size - 8, 100 << 20):
                raise ValueError("no header")
            header = json.loads(f.read(n))
        rows = []
        for name, t in header.items():
            if name == "__metadata__":
                continue
            begin, end = t["data_offsets"]
            if t["dtype"] not in ITEM or end - begin != ITEM[t["dtype"]] * _prod(t["shape"]) or 8 + n + end > size:
                raise ValueError(f"tensor {name} does not fit the file")
            rows.append(dict(name=name, dtype=t["dtype"], shape=[int(x) for x in t["shape"]], begin=8 + n + begin, end=8 + n + end))
    except OSError as e:
        raise AdapterError(f"{path}: {e.strerror or e}") from None
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        raise AdapterError(f"{path}: not a safetensors file ({e})") from None
    return sorted(rows, key=lambda t: t["name"])


def tensors_sha256(path: str, table: list | None = None) -> str:
    """sha256 over name, type, shape and bytes of every tensor in name order: the content, whatever the file's layout."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for t in table or read_table(path):
            h.update(json.dumps([t["name"], t["dtype"], t["shape"]]).encode())
            f.seek(t["begin"])
            left = t["end"] - t["begin"]
            while left:
                chunk = f.read(min(left, 1 << 23))
                if not chunk:
                    raise AdapterError(f"{path}: shorter than its header says")
                h.update(chunk)
                left -= len(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ an adapter folder
def describe(folder: str) -> dict:
    """What an adapter folder holds and whether a server can load it: r, lora_alpha, layers with the shapes of their two
    factors, counts, the content hash and the identity hash. Raises ``AdapterError`` for a folder that is not one."""
    cfg = _read_json(os.path.join(folder, CONFIG))
    if not isinstance(cfg, dict):
        raise AdapterError(f"{folder}: no readable {CONFIG}")
    missing = [k for k in ("r", "lora_alpha", "target_modules") if cfg.get(k) is None]
    if missing:
        raise AdapterError(f"{folder}/{CONFIG}: no {', '.join(missing)}")
    if cfg.get("peft_type", "LORA") != "LORA" or cfg.get("use_dora") or cfg.get("modules_to_save"):
        raise AdapterError(f"{folder}/{CONFIG}: only a plain LoRA adapter is served (peft_type LORA, no DoRA, no modules_to_save)")
    path = os.path.join(folder, WEIGHTS)
    table = read_table(path)
    layers = {}
    for t in table:
        m = TENSOR.match(t["name"])
        if not m or len(t["shape"]) != 2:
            raise AdapterError(f"{path}: tensor {t['name']} {t['shape']}: only the lora_A / lora_B weights of linear layers are served")
        layers.setdefault(m.group(1), {})[m.group(2)] = t["shape"]
    if not layers:
        raise AdapterError(f"{path}: no tensor")
    ranks = set()
    for layer, ab in layers.items():
        if set(ab) != {"lora_A", "lora_B"} or ab["lora_A"][0] != ab["lora_B"][1]:
            raise AdapterError(f"{path}: {layer}: lora_A {ab.get('lora_A')} and lora_B {ab.get('lora_B')} are not the two factors of one layer")
        ranks.add(ab["lora_A"][0])
    if ranks != {int(cfg["r"])} and not cfg.get("rank_pattern"):
        raise AdapterError(f"{folder}: {CONFIG} says r = {cfg['r']}, the tensors have rank {sorted(ranks)}")
    content = tensors_sha256(path, table)
    scaling = {k: cfg[k] for k in ("use_rslora", "rank_pattern", "alpha_pattern") if cfg.get(k)}
    scaling.update(r=int(cfg["r"]), lora_alpha=float(cfg["lora_alpha"]))        # 64 and 64.0 are one adapter
    return dict(r=int(cfg["r"]), lora_alpha=cfg["lora_alpha"], ranks=sorted(ranks), layers=layers, modules=len(layers), tensors=len(table),
                parameters=sum(_prod(t["shape"]) for t in table), dtypes=sorted({t["dtype"] for t in table}), bytes=os.path.getsize(path),
                tensors_sha256=content, sha256=hashlib.sha256(json.dumps(dict(scaling, tensors=content), sort_keys=True).encode()).hexdigest(),
                base_model=cfg.get("base_model_name_or_path"))


def fits(layers: dict, base: dict) -> dict:
    """The layers of an adapter against the weights of the base model. ``layers``: {layer: {lora_A: (r, in), lora_B:
    (out, r)}} (``describe``); ``base``: {tensor name: shape} of the base weights. A layer is compared with the tensor
    ``<layer>.weight`` of that exact name; a layer without one is ``unmatched`` and not judged (files that name their
    tensors otherwise than the model object does). Returns ``dict(compared, unmatched, problems)``; a problem is a
    layer whose (out, in) is not the shape of the base weight."""
    compared, unmatched, problems = 0, [], []
    for layer, ab in sorted(layers.items()):
        want = base.get(layer + ".weight")
        if want is None or len(want) != 2:
            unmatched.append(layer)
            continue
        compared += 1
        want, have = tuple(int(x) for x in want), (int(ab["lora_B"][0]), int(ab["lora_A"][1]))
        if have != want:
            problems.append(f"{layer}: the adapter is for a layer of (out, in) = {have}, the base weight is {want}")
    return dict(compared=compared, unmatched=unmatched, problems=problems)


def base_shapes(model_dir: str) -> dict:
    """{tensor name: shape} of every ``*.safetensors`` file of a model folder (headers only)."""
    out = {}
    for f in sorted(os.listdir(model_dir)):
        if f.endswith(".safetensors"):
            out.update({t["name"]: t["shape"] for t in read_table(os.path.join(model_dir, f))})
    return out


def fake(folder: str, r: int = 4, width: int = 8, seed: int = 0, base: str | None = None) -> dict:
    """A tiny adapter folder for the simulation and the tests: two layers of a model that does not exist."""
    rng = random.Random(seed)
    layers = ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.v_proj"]
    floats = lambda n: struct.pack(f"<{n}f", *[rng.uniform(-1.0, 1.0) for _ in range(n)])   # noqa: E731
    tensors = {}
    for layer in layers:
        tensors[f"{PREFIX}{layer}.lora_A.weight"] = ("F32", (r, width), floats(r * width))
        tensors[f"{PREFIX}{layer}.lora_B.weight"] = ("F32", (width, r), floats(width * r))
    os.makedirs(folder, exist_ok=True)
    write_safetensors(os.path.join(folder, WEIGHTS), tensors, {"format": "pt"})
    _write_json(os.path.join(folder, CONFIG), adapter_config(r, 2 * r, layers, base))
    return describe(folder)


# ------------------------------------------------------------------ from a URI to the work disk
def plan_fetch(sizes: dict) -> dict:
    """What a listing ``{relative key: bytes}`` is, and which of its files the adapter needs:
    ``dict(kind="peft" | "checkpoint", prefix, files, world_size)``. A PEFT folder wins over the shards beside it."""
    for prefix in ("", "lora_adapter/", "actor/lora_adapter/"):
        if prefix + CONFIG in sizes and prefix + WEIGHTS in sizes:
            return dict(kind="peft", prefix=prefix, files=[prefix + CONFIG, prefix + WEIGHTS], world_size=None)
    for prefix in ("actor/", ""):
        shards = {}
        for key in sizes:
            m = SHARD.match(key[len(prefix):]) if key.startswith(prefix) else None
            if m:
                shards.setdefault(int(m.group(1)), {})[int(m.group(2))] = key
        if not shards:
            continue
        if len(shards) != 1:
            raise AdapterError(f"model files of {len(shards)} world sizes ({sorted(shards)}): one checkpoint is converted")
        world, by_rank = next(iter(shards.items()))
        gone = [k for k in range(world) if k not in by_rank]
        if gone or len(by_rank) != world:
            raise AdapterError(f"the checkpoint is not complete: of {world} model files, rank(s) {gone or sorted(set(by_rank) - set(range(world)))} are missing or unexpected")
        more = [k for k in (prefix + "lora_train_meta.json", prefix + "fsdp_config.json") + (("MANIFEST.json",) if prefix else ()) if k in sizes]
        return dict(kind="checkpoint", prefix=prefix, files=[by_rank[k] for k in range(world)] + more, world_size=world)
    steps = sorted({k.split("/")[0] for k in sizes if STEP.search(k.split("/")[0])})
    hint = f"; name one of its folders ({', '.join(steps[:4])})" if steps else ""
    old = "; adapter_model.bin (a pickle) is not taken" if any(k.endswith("adapter_model.bin") for k in sizes) else ""
    raise AdapterError(f"neither a PEFT adapter ({CONFIG} + {WEIGHTS}) nor a trainer checkpoint (actor/model_world_size_W_rank_R.pt) "
                       f"among {len(sizes)} file(s){hint}{old}")


def fetch(uri: str, out: str) -> dict:
    """Download what the adapter needs of ``uri`` into ``<out>/src`` and write ``<out>/source.json``. Files a former
    start of the same job fetched from the same URI are kept when they have the listed size."""
    s = _store().Store(uri)
    sizes = s.sizes()
    if not sizes:
        raise AdapterError(f"{uri}: nothing there (or no access)")
    plan = plan_fetch(sizes)
    manifest = s.get_text("MANIFEST.json") if "MANIFEST.json" in plan["files"] else None
    step = STEP.search(uri.rstrip("/"))
    step = int(step.group(1)) if step else None
    if manifest:
        try:
            m = json.loads(manifest)
            want, step = dict(m["files"]), m.get("global_step", step)
            step = None if step is None else int(step)
        except (ValueError, KeyError, TypeError):
            raise AdapterError(f"{uri}/MANIFEST.json cannot be read") from None
        short = sorted(k for k in plan["files"] if k != "MANIFEST.json" and want.get(k) != sizes[k])
        if short:
            raise AdapterError(f"{uri}: {len(short)} file(s) are not as the manifest states them (first: {short[0]}): the checkpoint did not arrive in full")
    src = os.path.join(out, "src")
    before = _read_json(os.path.join(out, "source.json")) or {}
    keep = before.get("uri") == uri.rstrip("/")
    pulled = 0
    for key in plan["files"]:
        local = os.path.join(src, key)
        if keep and os.path.isfile(local) and os.path.getsize(local) == sizes[key]:
            continue
        if not s.get(key, local) or os.path.getsize(local) != sizes[key]:
            raise AdapterError(f"{uri}/{key}: the download is not complete")
        pulled += 1
    source = dict(uri=uri.rstrip("/"), kind=plan["kind"], prefix=plan["prefix"], world_size=plan["world_size"], step=step,
                  files={k: sizes[k] for k in plan["files"]}, manifest_sha256=hashlib.sha256(manifest.encode()).hexdigest() if manifest else None,
                  pulled=pulled, utc=now_utc())
    _write_json(os.path.join(out, "source.json"), source)
    return source


def _source(d: str) -> dict:
    source = _read_json(os.path.join(d, "source.json"))
    if not source:
        raise AdapterError(f"{d}: no source.json (run fetch first)")
    return source


def adapter_folder(d: str, source: dict | None = None) -> str:
    source = source or _source(d)
    return os.path.join(d, "peft") if source["kind"] == "checkpoint" else os.path.join(d, "src", source["prefix"]).rstrip("/")


# ------------------------------------------------------------------ a trainer checkpoint -> an adapter folder (torch)
def _load_shards(paths: list) -> tuple[list, dict, dict]:
    """The LoRA entries of the model files of the ranks, in rank order: ``([{name: local tensor}], {name: shape of the
    whole}, facts)``. A value sharded by FSDP2 is a ``DTensor``: its ``_local_tensor`` is what this rank holds and its
    own shape the shape of the whole."""
    import torch
    try:
        import torch.distributed.tensor  # noqa: F401  the class of a sharded value, needed to unpickle one
    except ImportError:
        pass
    shards, shapes, kinds = [], {}, set()
    for path in paths:
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as e:  # noqa: BLE001  whatever the unpickling of another torch's objects raises
            raise AdapterError(f"{path}: torch {torch.__version__} cannot read it ({type(e).__name__}: {str(e)[:200]}). Convert the checkpoint with the "
                               "torch that wrote it (fetch, then convert, in the trainer's environment) and give the adapter folder it writes") from None
        if not isinstance(state, dict):
            raise AdapterError(f"{path}: a {type(state).__name__}, not a state dict")
        local = {}
        for key, value in state.items():
            if "lora_" not in key:
                continue
            piece = getattr(value, "_local_tensor", None)
            if piece is not None:
                shapes[key] = tuple(int(x) for x in value.shape)
            elif isinstance(value, torch.Tensor):
                piece = value
            else:
                raise AdapterError(f"{path}: {key} is a {type(value).__name__}; a tensor or a tensor sharded by FSDP2 is read")
            kinds.add(type(value).__name__)
            local[key] = piece.detach()
        shards.append(local)
        del state
    return shards, shapes, dict(torch=torch.__version__, value_types=sorted(kinds), entries=[len(s) for s in shards])


def convert(d: str, base: str | None = None, lora_alpha=None) -> dict:
    """``<d>/src`` (a fetched trainer checkpoint) -> ``<d>/peft``. Needs torch and safetensors."""
    source = _source(d)
    if source["kind"] != "checkpoint":
        raise AdapterError(f"{source['uri']} is a PEFT adapter already: nothing to convert")
    try:
        import torch
        from safetensors.torch import save_file
    except ImportError as e:
        raise AdapterError(f"a trainer checkpoint is converted with torch and safetensors ({e}); here give a PEFT adapter folder") from None
    src, prefix = os.path.join(d, "src"), source["prefix"]
    paths = [os.path.join(src, k) for k in source["files"] if SHARD.match(os.path.basename(k))]
    meta = _read_json(os.path.join(src, prefix + "lora_train_meta.json")) or {}
    alpha = meta.get("lora_alpha", lora_alpha)
    if alpha is None:
        raise AdapterError(f"{source['uri']} states no lora_alpha ({prefix}lora_train_meta.json): give --alpha, the LORA_ALPHA of the training run")
    shards, shapes, facts = _load_shards(paths)
    tensors, joined = assemble(shards, shapes, meta.get("r"), cat=lambda xs: torch.cat(list(xs), 0))
    out = os.path.join(d, "peft")
    os.makedirs(out, exist_ok=True)
    tmp = os.path.join(out, f"{WEIGHTS}.{os.getpid()}.tmp")
    save_file({k: v.contiguous() for k, v in tensors.items()}, tmp, metadata={"format": "pt"})
    os.replace(tmp, os.path.join(out, WEIGHTS))
    layers = sorted({layer_of(k) for k in tensors})
    _write_json(os.path.join(out, CONFIG), adapter_config(joined["ranks"][0], alpha, layers, base, meta.get("task_type") or "CAUSAL_LM"))
    seen = describe(out)                                                 # the file as a server will read it
    if seen["tensors"] != len(tensors) or seen["ranks"] != joined["ranks"]:
        raise AdapterError(f"{out}: the written file holds {seen['tensors']} tensor(s) of rank {seen['ranks']}, {len(tensors)} of rank {joined['ranks']} were converted")
    report = dict(source=source["uri"], step=source["step"], **facts, **joined, lora_alpha=alpha, first_name_before=next(iter(shards[0])),
                  first_name_after=next(iter(tensors)), parameters=seen["parameters"], dtypes=seen["dtypes"], bytes=seen["bytes"])
    _write_json(os.path.join(d, "conversion.json"), report)
    return report


# ------------------------------------------------------------------ what a job serves, and what a records folder was played with
def identity(d: str, name: str, served_on: dict | None = None) -> dict:
    """``<d>/identity.json``: ``adapter`` (what goes into ``run_config.json``: name, URI, step, hashes, sizes, and
    ``served_on``: the base model of the job, ``dict(model, name)``), the folder to serve and the server's
    ``--max-lora-rank``."""
    if not NAME.match(name):
        raise AdapterError(f"adapter name {name!r}: letters, digits, _ . - (it is a model name of the server and a folder of the records)")
    source = _source(d)
    folder = adapter_folder(d, source)
    seen = describe(folder)
    adapter = dict(schema=SCHEMA, name=name, uri=source["uri"], kind=source["kind"], step=source["step"], sha256=seen["sha256"],
                   tensors_sha256=seen["tensors_sha256"], manifest_sha256=source["manifest_sha256"], r=seen["r"], lora_alpha=seen["lora_alpha"],
                   modules=seen["modules"], tensors=seen["tensors"], parameters=seen["parameters"], dtypes=seen["dtypes"], base_model=seen["base_model"],
                   served_on={k: v for k, v in (served_on or {}).items() if v} or None)
    out = dict(adapter=adapter, folder=folder, max_lora_rank=max_lora_rank(max(seen["ranks"])))
    _write_json(os.path.join(d, "identity.json"), out)
    return out


def label(adapter: dict) -> str:
    """``'trained' (step 80, sha256 0123456789ab, s3://bucket/path/...)``, with what is known of it."""
    known = ([] if adapter.get("step") is None else [f"step {adapter['step']}"]) + ([f"sha256 {adapter['sha256'][:12]}"] if adapter.get("sha256") else []) \
        + ([str(adapter["uri"])] if adapter.get("uri") else [])
    return f"{adapter.get('name')!r}" + (f" ({', '.join(known)})" if known else "")


def setting_problem(run_config: dict | None, records: int, adapter: dict | None, where: str = "the records folder") -> str | None:
    """Why a job must not play into a records folder, or None. ``run_config``: its ``run_config.json`` (None: there is
    none); ``records``: the episode records it holds; ``adapter``: the adapter of the job (None: the base model; without
    ``sha256``: the name alone is known yet)."""
    played = (run_config or {}).get("adapter")
    if adapter is None:
        if played:
            return (f"{where} holds episodes of the adapter {label(played)}: the base model needs a records folder of its own "
                    "(a new RUN_ID, no CAL_FROM_URI of that run)")
        return None
    if not played:
        if run_config is not None or records:
            return (f"{where} holds episodes played without an adapter (the base model): the adapter {adapter.get('name')!r} needs a records "
                    "folder of its own (a new RUN_ID, no CAL_FROM_URI of that run)")
        return None
    if played.get("name") != adapter.get("name") or (adapter.get("sha256") and played.get("sha256") != adapter["sha256"]):
        return f"{where} holds episodes of another adapter, {label(played)}; this job serves {label(adapter)}. Use a new RUN_ID"
    was, now = played.get("served_on"), adapter.get("served_on")
    if was and now and was != now:
        return (f"{where} holds episodes of the adapter {label(played)} on the base model {was.get('model')} (served as {was.get('name')}); "
                f"this job serves it on {now.get('model')} (served as {now.get('name')}). Use a new RUN_ID")
    return None


def folder_state(records: str, count: bool = True) -> tuple[dict | None, int]:
    """(``run_config.json`` or None, number of episode records) of a records folder: a directory or a URI. The records
    are counted only where the answer needs them: ``count`` and no ``run_config.json``."""
    s = _store().Store(records)
    text = s.get_text("run_config.json") if s.exists("run_config.json") else None
    try:
        cfg = json.loads(text) if text else None
    except ValueError:
        raise AdapterError(f"{records}/run_config.json cannot be read") from None
    if cfg is not None and not isinstance(cfg, dict):
        raise AdapterError(f"{records}/run_config.json is not an object")
    return cfg, sum(k.endswith("record.json") for k in s.sizes("episodes")) if count and cfg is None else 0


def update_run_config(cal: str, change) -> bool:
    """Write ``<cal>/run_config.json`` after ``change(cfg)`` if that returns true; under the lock the runner takes for
    its invocations, which it then appends to this file. Returns whether it wrote."""
    os.makedirs(cal, exist_ok=True)
    path = os.path.join(cal, "run_config.json")
    lock = open(path + ".lock", "a", encoding="utf-8")                  # noqa: SIM115  held until the write is done
    try:
        try:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        except (ImportError, OSError):
            pass
        cfg = _read_json(path) or dict(schema=RUN_SCHEMA, created_utc=now_utc(), invocations=[])
        if not change(cfg):
            return False
        _write_json(path, cfg)
        return True
    finally:
        lock.close()


def note_adapter(cal: str, adapter: dict) -> bool:
    """Write the ``adapter`` block into ``<cal>/run_config.json`` unless it has one. Returns whether it wrote."""
    def change(cfg: dict) -> bool:
        if cfg.get("adapter"):
            return False
        cfg["adapter"] = dict(adapter, noted_utc=now_utc())
        return True
    return update_run_config(cal, change)


# ------------------------------------------------------------------ command line
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch")
    p.add_argument("--uri", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("convert")
    p.add_argument("--dir", required=True); p.add_argument("--base", default=None, help="id of the base model, for the config")
    p.add_argument("--alpha", type=float, default=None, help="lora_alpha, where the checkpoint does not state it")
    p = sub.add_parser("identity")
    p.add_argument("--dir", required=True); p.add_argument("--name", required=True)
    p.add_argument("--base", default=None, help="id of the base model the job serves the adapter on")
    p.add_argument("--base-name", default=None, help="the served name of that base model")
    p = sub.add_parser("fits")
    p.add_argument("--dir", required=True); p.add_argument("--model-dir", required=True)
    p = sub.add_parser("setting")
    p.add_argument("--records", action="append", required=True, help="a records folder (.../cal): a directory or a URI; repeatable")
    p.add_argument("--identity", default=None, help="identity.json of the job's adapter; without it and without --name: the base model")
    p.add_argument("--name", default=None, help="the adapter's name, before its hash is known")
    p.add_argument("--write", action="store_true", help="note the adapter in run_config.json of the (one, local) records folder")
    p = sub.add_parser("fake")
    p.add_argument("--out", required=True); p.add_argument("--r", type=int, default=4); p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "fetch":
            s = fetch(a.uri, a.out)
            what = f"a trainer checkpoint of {s['world_size']} rank(s)" if s["kind"] == "checkpoint" else "a PEFT adapter"
            what += "" if s["step"] is None else f", step {s['step']}"
            print(f"adapter source: {what}, {len(s['files'])} file(s), {sum(s['files'].values()) / 1e6:.1f} MB ({s['pulled']} downloaded)")
        elif a.cmd == "convert":
            r = convert(a.dir, a.base, a.alpha)
            print(json.dumps(r, indent=1))
            print(f"converted: {r['layers']} layer(s), {r['tensors']} tensor(s), rank {r['ranks']}, {r['parameters']:,} parameters {r['dtypes']} "
                  f"from {r['files']} file(s) ({' and '.join(r['joined'])})")
        elif a.cmd == "identity":
            i = identity(a.dir, a.name, dict(model=a.base, name=a.base_name))
            ad = i["adapter"]
            print(f"adapter {label(ad)}: r {ad['r']}, alpha {ad['lora_alpha']}, {ad['modules']} layer(s), {ad['parameters']:,} parameters {ad['dtypes']}")
        elif a.cmd == "fits":
            seen = describe(adapter_folder(a.dir))
            r = fits(seen["layers"], base_shapes(a.model_dir))
            if r["problems"]:
                raise AdapterError(f"the adapter is not of this base model: {len(r['problems'])} of {seen['modules']} layer(s) differ (first: {r['problems'][0]})")
            print(f"adapter against the base weights: {r['compared']} of {seen['modules']} layer(s) compared, in and out agree"
                  + (f"; {len(r['unmatched'])} not judged, the weight files hold no tensor of their name (first: {r['unmatched'][0]}.weight)" if r["unmatched"] else ""))
        elif a.cmd == "setting":
            adapter = (_read_json(a.identity) or {}).get("adapter") if a.identity else ({"name": a.name} if a.name else None)
            if a.identity and not adapter:
                raise AdapterError(f"{a.identity}: no identity of an adapter")
            if a.write and not (a.identity and len(a.records) == 1):
                raise AdapterError("--write notes an adapter with its hash (--identity) in one records folder")
            for records in a.records:
                cfg, n = folder_state(records, count=adapter is not None)
                why = setting_problem(cfg, n, adapter, records)
                if why:
                    raise AdapterError(why)
            if a.write and adapter:
                wrote = note_adapter(a.records[0], adapter)
                print(f"records of the adapter {label(adapter)}: {'noted in' if wrote else 'as noted in'} run_config.json")
        elif a.cmd == "fake":
            seen = fake(a.out, a.r, seed=a.seed)
            print(f"{a.out}: a stand-in adapter, r {seen['r']}, {seen['modules']} layer(s), sha256 {seen['sha256'][:12]}")
    except AdapterError as e:
        print(f"adapter: {e}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
