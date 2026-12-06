"""A trained LoRA adapter in the calibration job (``integrations/verl/mrgym_verl/lora.py`` and ``node/calibrate.sh``
with ``CAL_ADAPTER_URI``), without torch, a GPU or a model server: tensors are arrays of numpy, the server is the
stand-in of the simulation.

What is shown
  * names: which entries of the trainer's state dict are the adapter's, and the name each gets in the adapter file
  * joining: the pieces the ranks hold make the whole tensor in rank order (also where a rank holds nothing, where every
    rank holds all of it, with and without a stated shape); a checkpoint that is not two factors of one rank per layer
    is refused
  * the adapter folder: the config, the file format (written and read here without a library), a hash that follows the
    content and not the layout of the file, what a folder is refused for, the comparison with base weights
  * fetching: what is downloaded of a checkpoint folder (the model files of the ranks, not the optimizer) and of an
    adapter folder; a checkpoint that did not arrive in full is refused
  * ``convert`` end to end with a stand-in for torch (``_torch`` below: pickled arrays, the two calls the conversion makes)
  * one records folder, one model: the rule, the note in ``run_config.json`` that the runner keeps, and the job: a
    calibration with an adapter plays under the adapter's name to DONE, is refused on records of the base model, of
    another adapter and of another base model (and the base model on an adapter's), and continues after a kill
  * the stand-in server answers an adapter's name only and counts the requests by the name they carried

What is NOT shown here (it needs torch, safetensors and a model server): that ``torch.load`` reads the model files of a
real checkpoint in one process and that their entries are as ``_load_shards`` expects; that
``safetensors.torch.save_file`` writes what ``read_table`` reads (``test_the_file_format_agrees_with_the_library`` is
skipped without the library); that a model server loads the converted folder and serves it under the name.
"""
import glob
import json
import os
import pickle
import signal
import subprocess
import sys
import types
import urllib.error
import urllib.request

import numpy
import pytest

import mrgym
from mrgym import calibrate
from mrgym.agents import runner

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERL = os.path.join(ROOT, "integrations", "verl")
NODE = os.path.join(VERL, "node")
PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(mrgym.__file__)))     # where a child process finds the package
sys.path.insert(0, VERL)

from mrgym_verl import calsum, lora, mixstub, store  # noqa: E402

NOWRAP = "Scanner/NoWrap-v1"
LAYERS = ["model.layers.0.self_attn.q_proj", "model.layers.0.mlp.down_proj", "model.layers.1.self_attn.q_proj"]
A, B = "base_model.model.{}.lora_A.default.weight", "base_model.model.{}.lora_B.default.weight"


def _factors(layers=LAYERS, r=4, n_in=6, n_out=10, seed=0) -> dict:
    """{name in the trainer's state dict: array}: lora_A (r, in) and lora_B (out, r) of every layer."""
    rng = numpy.random.default_rng(seed)
    out = {}
    for layer in layers:
        out[A.format(layer)] = rng.standard_normal((r, n_in)).astype("<f4")
        out[B.format(layer)] = rng.standard_normal((n_out, r)).astype("<f4")
    return out


def _chunks(array, world: int) -> list:
    """The pieces of ``torch.chunk(array, world)`` along the first axis, and an empty one-axis piece for every rank that
    gets nothing (what a sharded save leaves there)."""
    step = max(1, -(-array.shape[0] // world))
    pieces = [array[k:k + step] for k in range(0, array.shape[0], step)]
    return pieces + [numpy.empty(0, dtype=array.dtype)] * (world - len(pieces))


def _shards(whole: dict, world: int, extra: dict | None = None) -> list:
    """The state dicts of ``world`` ranks: every tensor in pieces, ``extra`` (base weights) whole in each."""
    cut = {k: _chunks(v, world) for k, v in whole.items()}
    return [dict({k: cut[k][rank] for k in whole}, **(extra or {})) for rank in range(world)]


def _named(whole: dict) -> dict:
    return {lora.peft_key(k): v for k, v in whole.items()}


def _same(got: dict, want: dict) -> bool:
    return list(got) == sorted(want) and all(numpy.array_equal(got[k], want[k]) and got[k].shape == want[k].shape for k in want)


# ------------------------------------------------------------------ names
def test_which_entries_are_the_adapters_and_how_they_are_named():
    q = "model.layers.3.self_attn.q_proj"
    assert lora.peft_key(f"base_model.model.{q}.lora_A.default.weight") == f"base_model.model.{q}.lora_A.weight"
    assert lora.peft_key(f"base_model.model.{q}.lora_B.default.weight") == f"base_model.model.{q}.lora_B.weight"
    assert lora.peft_key(f"_fsdp_wrapped_module.base_model.model.{q}.lora_B.default.weight") == f"base_model.model.{q}.lora_B.weight"
    assert lora.peft_key(f"{q}.lora_A.default.weight") == f"base_model.model.{q}.lora_A.weight"     # the prefix is added where it is missing
    assert lora.peft_key(f"base_model.model.{q}.lora_A.weight") == f"base_model.model.{q}.lora_A.weight"   # a name of the adapter file stays
    assert lora.peft_key(f"base_model.model.{q}.lora_A.other-name.weight") == f"base_model.model.{q}.lora_A.weight"
    for base in (f"base_model.model.{q}.weight", f"base_model.model.{q}.base_layer.weight", "base_model.model.model.embed_tokens.weight", "lm_head.bias"):
        assert lora.peft_key(base) is None
    for other in (f"base_model.model.{q}.lora_embedding_A.default", f"base_model.model.{q}.lora_magnitude_vector.default.weight",
                  f"base_model.model.{q}.lora_A.default.bias", "lora_A.default.weight"):
        with pytest.raises(lora.AdapterError):
            lora.peft_key(other)
    assert lora.layer_of(f"base_model.model.{q}.lora_B.weight") == q
    with pytest.raises(lora.AdapterError):
        lora.layer_of(f"base_model.model.{q}.weight")


# ------------------------------------------------------------------ joining the pieces of the ranks
@pytest.mark.parametrize("world", [1, 2, 3, 8])
@pytest.mark.parametrize("stated", [False, True])
def test_the_pieces_of_the_ranks_make_the_whole_tensors(world, stated):
    whole = _factors()                                                    # r = 4: with 8 ranks, four of them hold no row of lora_A
    base = {"base_model.model.model.layers.0.self_attn.q_proj.weight": numpy.zeros((10, 6), "<f4")}
    shards = _shards(whole, world, base)
    shapes = {k: v.shape for k, v in whole.items()} if stated else None
    tensors, facts = lora.assemble(shards, shapes, r=4)
    assert _same(tensors, _named(whole))
    assert facts == dict(files=world, joined=["whole"] if world == 1 else ["pieces"], layers=3, tensors=6, ranks=[4])
    assert all(k.startswith("base_model.model.") and ".default." not in k for k in tensors)
    if world == 8:
        assert sum(x[A.format(LAYERS[0])].size == 0 for x in shards) == 4


def test_a_tensor_every_rank_holds_whole_is_taken_once():
    whole = _factors()
    tensors, facts = lora.assemble([dict(whole) for _ in range(4)], r=4)
    assert _same(tensors, _named(whole)) and facts["joined"] == ["whole"] and facts["files"] == 4
    one = _factors(r=1)                                                   # one row: rank 0 holds lora_A whole, lora_B is in pieces
    tensors, facts = lora.assemble(_shards(one, 4))
    assert _same(tensors, _named(one)) and facts["ranks"] == [1] and facts["joined"] == ["pieces"]


def test_layers_of_several_ranks_and_sizes():
    whole = dict(_factors(LAYERS[:1], r=4, n_in=6, n_out=10), **_factors(LAYERS[1:2], r=8, n_in=12, n_out=5, seed=1))
    tensors, facts = lora.assemble(_shards(whole, 2))
    assert _same(tensors, _named(whole)) and facts["ranks"] == [4, 8]
    with pytest.raises(lora.AdapterError, match="rank 8, but the training run states r = 4"):
        lora.assemble(_shards(whole, 2), r=4)


def test_a_checkpoint_that_is_not_one_plain_adapter_is_refused():
    whole = _factors()
    a0, b0 = A.format(LAYERS[0]), B.format(LAYERS[0])

    def refused(shards, said, **kw):
        with pytest.raises(lora.AdapterError, match=said):
            lora.assemble(shards, **kw)

    refused([], "no file of the checkpoint was read")
    refused([{"base_model.model.model.embed_tokens.weight": numpy.zeros((3, 3))}], "no LoRA tensor among the 1 entries")
    refused(_shards({k: v for k, v in whole.items() if k != b0}, 2), "lora_B is missing; both factors of a layer are needed")
    refused(_shards({k: v for k, v in whole.items() if k != a0}, 2), "lora_A is missing")
    shards = _shards(whole, 2)
    del shards[1][b0]
    refused(shards, "rank 1 holds other LoRA tensors than rank 0")
    refused(_shards(whole, 2), "the training run states r = 32", r=32)
    refused(_shards(dict(whole, **{a0: numpy.zeros((4, 6, 1), "<f4")}), 1), "3 axes; only the two-axis factors")
    refused(_shards(whole, 2), "do not make the shape", shapes={a0: (5, 6)})
    shards = _shards(whole, 2)
    shards[1][a0] = shards[1][a0][:1]                                      # a rank lost a row
    refused(shards, "do not make the shape")
    shards = _shards(whole, 2)
    shards[1][b0] = numpy.zeros((5, 3), "<f4")
    refused(shards, "one rank per layer")
    refused([dict(whole, **{a0.replace(".default.", ".second."): whole[a0]})], "are one tensor of the adapter")
    refused(_shards(dict(whole, **{a0: numpy.zeros((0, 6), "<f4")}), 2), "no rank holds anything of it")
    refused([dict(whole, **{"base_model.model.x.lora_embedding_A.default": numpy.zeros((2, 2))})], "of a kind that is not converted")


# ------------------------------------------------------------------ the adapter folder
def test_the_config_of_a_converted_checkpoint():
    cfg = lora.adapter_config(32, 64.0, ["b.q_proj", "a.q_proj"], base="org/model", task_type="TaskType.CAUSAL_LM")
    assert cfg == dict(peft_type="LORA", task_type="CAUSAL_LM", base_model_name_or_path="org/model", inference_mode=True, r=32, lora_alpha=64,
                       lora_dropout=0.0, target_modules=["a.q_proj", "b.q_proj"], bias="none", fan_in_fan_out=False, modules_to_save=None,
                       use_rslora=False, use_dora=False)
    assert json.loads(json.dumps(cfg)) == cfg and lora.adapter_config(8, 12.5, ["x"])["lora_alpha"] == 12.5
    assert [lora.max_lora_rank(r) for r in (1, 4, 8, 9, 32, 33, 64, 300, 600)] == [8, 8, 8, 16, 32, 64, 64, 320, 600]


def _write(folder, whole: dict, r=4, alpha=8, metadata=None, **config) -> str:
    os.makedirs(folder, exist_ok=True)
    named = _named(whole)
    lora.write_safetensors(os.path.join(folder, lora.WEIGHTS), {k: ("F32", v.shape, v.tobytes()) for k, v in named.items()}, metadata)
    with open(os.path.join(folder, lora.CONFIG), "w") as f:
        json.dump(dict(lora.adapter_config(r, alpha, sorted({lora.layer_of(k) for k in named})), **config), f)
    return str(folder)


def test_the_file_is_read_as_it_was_written_and_the_hash_follows_the_content(tmp_path):
    whole = _factors()
    seen = lora.describe(_write(tmp_path / "a", whole))
    assert (seen["r"], seen["lora_alpha"], seen["ranks"], seen["modules"], seen["tensors"], seen["dtypes"]) == (4, 8, [4], 3, 6, ["F32"])
    assert seen["parameters"] == sum(v.size for v in whole.values()) and seen["layers"][LAYERS[0]] == {"lora_A": [4, 6], "lora_B": [10, 4]}
    path = str(tmp_path / "a" / lora.WEIGHTS)
    table = lora.read_table(path)
    assert [t["name"] for t in table] == sorted(_named(whole))
    with open(path, "rb") as f:
        raw = f.read()
    for t in table:                                                       # the bytes of every tensor, at the place the header names
        assert raw[t["begin"]:t["end"]] == _named(whole)[t["name"]].tobytes() and t["dtype"] == "F32"
    # another layout of the same content (a longer header): another file, the same hashes
    again = lora.describe(_write(tmp_path / "b", whole, metadata={"format": "pt", "note": "x" * 100}))
    assert os.path.getsize(tmp_path / "b" / lora.WEIGHTS) != os.path.getsize(path)
    assert (again["tensors_sha256"], again["sha256"]) == (seen["tensors_sha256"], seen["sha256"]) and len(seen["sha256"]) == 64
    assert lora.describe(_write(tmp_path / "c", whole, alpha=8.0))["sha256"] == seen["sha256"]          # 8 and 8.0 are one adapter
    # one number changed, another scale, another scaling rule: another adapter
    other = dict(whole)
    other[A.format(LAYERS[0])] = whole[A.format(LAYERS[0])].copy()
    other[A.format(LAYERS[0])][0, 0] += 1.0
    changed = lora.describe(_write(tmp_path / "d", other))
    assert changed["tensors_sha256"] != seen["tensors_sha256"] and changed["sha256"] != seen["sha256"]
    scaled = lora.describe(_write(tmp_path / "e", whole, alpha=16))
    assert scaled["tensors_sha256"] == seen["tensors_sha256"] and scaled["sha256"] != seen["sha256"]
    assert lora.describe(_write(tmp_path / "f", whole, use_rslora=True))["sha256"] != seen["sha256"]


def test_a_file_that_is_cut_or_not_one_is_refused(tmp_path):
    path = os.path.join(_write(tmp_path / "a", _factors()), lora.WEIGHTS)
    with open(path, "rb") as f:
        raw = f.read()
    for name, data in (("cut", raw[:-8]), ("empty", b""), ("text", b"not a safetensors file at all"), ("header", raw[:8] + b"[" + raw[9:])):
        bad = tmp_path / name
        bad.write_bytes(data)
        with pytest.raises(lora.AdapterError, match="not a safetensors file"):
            lora.read_table(str(bad))
    with pytest.raises(lora.AdapterError):
        lora.read_table(str(tmp_path / "absent"))
    with pytest.raises(lora.AdapterError, match="bytes for F32"):
        lora.write_safetensors(str(tmp_path / "x"), {"t": ("F32", (2, 2), b"\0" * 15)})


def test_the_file_format_agrees_with_the_library(tmp_path):
    st = pytest.importorskip("safetensors.numpy")
    whole = _named(_factors())
    path = os.path.join(_write(tmp_path / "a", _factors()), lora.WEIGHTS)
    read = st.load_file(path)
    assert sorted(read) == sorted(whole) and all(numpy.array_equal(read[k], whole[k]) for k in whole)
    st.save_file(whole, str(tmp_path / "lib.safetensors"), metadata={"format": "pt"})
    assert lora.tensors_sha256(str(tmp_path / "lib.safetensors")) == lora.tensors_sha256(path)


def test_what_an_adapter_folder_is_refused_for(tmp_path):
    whole = _factors()
    a0 = lora.peft_key(A.format(LAYERS[0]))

    def refused(folder, said):
        with pytest.raises(lora.AdapterError, match=said):
            lora.describe(str(folder))

    refused(tmp_path / "none", "no readable adapter_config.json")
    refused(_write(tmp_path / "r", whole, r=8), "says r = 8, the tensors have rank")
    refused(_write(tmp_path / "dora", whole, use_dora=True), "only a plain LoRA adapter is served")
    refused(_write(tmp_path / "saved", whole, modules_to_save=["lm_head"]), "only a plain LoRA adapter is served")
    refused(_write(tmp_path / "kind", whole, peft_type="IA3"), "only a plain LoRA adapter is served")
    folder = _write(tmp_path / "nor", whole)
    with open(os.path.join(folder, lora.CONFIG), "w") as f:
        json.dump({"peft_type": "LORA", "lora_alpha": 8}, f)
    refused(folder, "no r, target_modules")
    named = {k: ("F32", v.shape, v.tobytes()) for k, v in _named(whole).items()}
    for name, tensors, said in (("half", {k: v for k, v in named.items() if k != a0}, "are not the two factors of one layer"),
                                ("other", dict(named, **{"base_model.model.x.weight": ("F32", (1, 1), b"\0" * 4)}), "only the lora_A / lora_B weights"),
                                ("axes", dict(named, **{a0: ("F32", (4, 6, 1), named[a0][2])}), "only the lora_A / lora_B weights"),
                                ("factors", dict(named, **{a0: ("F32", (3, 8), named[a0][2])}), "are not the two factors of one layer")):
        folder = _write(tmp_path / name, whole)
        lora.write_safetensors(os.path.join(folder, lora.WEIGHTS), tensors)
        refused(folder, said)
    os.makedirs(tmp_path / "empty")
    with open(tmp_path / "empty" / lora.CONFIG, "w") as f:
        json.dump(lora.adapter_config(4, 8, ["x"]), f)
    lora.write_safetensors(str(tmp_path / "empty" / lora.WEIGHTS), {})
    refused(tmp_path / "empty", "not a safetensors file|no tensor")


def test_the_layers_are_compared_with_the_base_weights(tmp_path, capsys):
    whole = _factors(LAYERS[:2])
    adapter = lora.describe(_write(tmp_path / "adapter" / "src", whole))["layers"]
    zeros = lambda *shape: ("F32", shape, b"\0" * 4 * int(numpy.prod(shape)))   # noqa: E731
    os.makedirs(tmp_path / "base")
    lora.write_safetensors(str(tmp_path / "base" / "model-00001-of-00002.safetensors"), {f"{LAYERS[0]}.weight": zeros(10, 6), f"{LAYERS[0]}.bias": zeros(10)})
    lora.write_safetensors(str(tmp_path / "base" / "model-00002-of-00002.safetensors"), {f"{LAYERS[1]}.weight": zeros(10, 6), "model.norm.weight": zeros(6)})
    base = lora.base_shapes(str(tmp_path / "base"))
    assert base[f"{LAYERS[1]}.weight"] == [10, 6] and len(base) == 4
    assert lora.fits(adapter, base) == dict(compared=2, unmatched=[], problems=[])
    wide = dict(base, **{f"{LAYERS[1]}.weight": [10, 7]})
    found = lora.fits(adapter, wide)
    assert found["compared"] == 2 and found["problems"] == [f"{LAYERS[1]}: the adapter is for a layer of (out, in) = (10, 6), the base weight is (10, 7)"]
    renamed = {"language_model." + k: v for k, v in base.items()}        # files that name their tensors otherwise: counted, not judged
    assert lora.fits(adapter, renamed) == dict(compared=0, unmatched=sorted(LAYERS[:2]), problems=[])
    # the command: 0 with the count, 3 with the first layer that differs
    with open(tmp_path / "adapter" / "source.json", "w") as f:
        json.dump(dict(uri="x", kind="peft", prefix="", step=None, manifest_sha256=None, files={}), f)
    assert lora.main(["fits", "--dir", str(tmp_path / "adapter"), "--model-dir", str(tmp_path / "base")]) == 0
    assert "2 of 2 layer(s) compared, in and out agree" in capsys.readouterr().out
    lora.write_safetensors(str(tmp_path / "base" / "model-00002-of-00002.safetensors"), {f"{LAYERS[1]}.weight": zeros(10, 7)})
    assert lora.main(["fits", "--dir", str(tmp_path / "adapter"), "--model-dir", str(tmp_path / "base")]) == 3
    assert "adapter: the adapter is not of this base model: 1 of 2 layer(s) differ" in capsys.readouterr().err


# ------------------------------------------------------------------ fetching
def _listing(world=8, prefix="actor/", more=()) -> dict:
    files = {f"{prefix}model_world_size_{world}_rank_{k}.pt": 100 + k for k in range(world)}
    files.update({f"{prefix}optim_world_size_{world}_rank_{k}.pt": 200 for k in range(world)})
    files.update({f"{prefix}extra_state_world_size_{world}_rank_{k}.pt": 5 for k in range(world)})
    files.update({f"{prefix}lora_train_meta.json": 50, f"{prefix}fsdp_config.json": 40, f"{prefix}huggingface/config.json": 900, "MANIFEST.json": 3000})
    files.update(dict.fromkeys(more, 10))
    return files


def test_what_is_fetched_of_a_checkpoint_and_of_an_adapter_folder():
    plan = lora.plan_fetch(_listing())
    assert (plan["kind"], plan["prefix"], plan["world_size"]) == ("checkpoint", "actor/", 8)
    assert plan["files"] == [f"actor/model_world_size_8_rank_{k}.pt" for k in range(8)] + ["actor/lora_train_meta.json", "actor/fsdp_config.json", "MANIFEST.json"]
    assert not any("optim" in f or "extra_state" in f or "huggingface" in f for f in plan["files"])
    flat = lora.plan_fetch({f"model_world_size_2_rank_{k}.pt": 1 for k in range(2)})          # the actor folder itself
    assert (flat["kind"], flat["prefix"], flat["world_size"], len(flat["files"])) == ("checkpoint", "", 2, 2)
    for prefix in ("", "lora_adapter/", "actor/lora_adapter/"):         # an adapter folder wins over the model files beside it
        plan = lora.plan_fetch(_listing(more=(prefix + lora.CONFIG, prefix + lora.WEIGHTS)))
        assert plan == dict(kind="peft", prefix=prefix, files=[prefix + lora.CONFIG, prefix + lora.WEIGHTS], world_size=None)
    gone = _listing()
    del gone["actor/model_world_size_8_rank_5.pt"]
    with pytest.raises(lora.AdapterError, match=r"not complete: of 8 model files, rank\(s\) \[5\]"):
        lora.plan_fetch(gone)
    with pytest.raises(lora.AdapterError, match="model files of 2 world sizes"):
        lora.plan_fetch(dict(_listing(), **{"actor/model_world_size_4_rank_0.pt": 1}))
    with pytest.raises(lora.AdapterError, match=r"neither a PEFT adapter .* nor a trainer checkpoint .*name one of its folders \(global_step_40, global_step_80\)"):
        lora.plan_fetch({"global_step_80/MANIFEST.json": 1, "global_step_40/MANIFEST.json": 1, "LATEST": 1})
    with pytest.raises(lora.AdapterError, match="adapter_model.bin .a pickle. is not taken"):
        lora.plan_fetch({lora.CONFIG: 1, "adapter_model.bin": 1})


# a stand-in for torch: arrays of numpy with the two methods the conversion calls, pickled as the model files of the ranks
class _Tensor:
    def __init__(self, array):
        self.array = numpy.asarray(array)

    shape = property(lambda self: self.array.shape)

    def detach(self):
        return self

    def contiguous(self):
        return self


class _Sharded:                               # what a sharded save holds: the piece of this rank, and the shape of the whole
    def __init__(self, piece, whole):
        self._local_tensor, self.shape = piece, tuple(whole)


def _torch(monkeypatch):
    torch = types.ModuleType("torch")
    torch.__version__, torch.Tensor = "stand-in", _Tensor

    def load(path, map_location=None, weights_only=True):
        assert map_location == "cpu" and weights_only is False
        with open(path, "rb") as f:
            return pickle.load(f)

    torch.load = load
    torch.cat = lambda xs, dim=0: _Tensor(numpy.concatenate([x.array for x in xs], dim))
    st, st_torch = types.ModuleType("safetensors"), types.ModuleType("safetensors.torch")
    st_torch.save_file = lambda tensors, path, metadata=None: lora.write_safetensors(
        path, {k: ("F32", v.array.shape, v.array.astype("<f4").tobytes()) for k, v in tensors.items()}, metadata)
    st.torch = st_torch
    for name, module in (("torch", torch), ("safetensors", st), ("safetensors.torch", st_torch)):
        monkeypatch.setitem(sys.modules, name, module)


def _checkpoint(tmp_path, whole: dict, world=4, step=80, sharded=True, meta=True, name=None):
    """A checkpoint folder as the trainer leaves it at its destination (``store.publish_checkpoint``): returns its URI."""
    local = tmp_path / "local" / (name or f"global_step_{step}")
    (local / "actor" / "huggingface").mkdir(parents=True)
    base = {"base_model.model.model.embed_tokens.weight": _Tensor(numpy.zeros((3, 3), "<f4"))}
    for rank, shard in enumerate(_shards(whole, world)):
        state = {k: (_Sharded(_Tensor(v), whole[k].shape) if sharded else _Tensor(v)) for k, v in shard.items()}
        for kind, obj in (("model", dict(state, **base)), ("optim", {"state": "x" * 4000}), ("extra_state", {"lr": 1e-5})):
            with open(local / "actor" / f"{kind}_world_size_{world}_rank_{rank}.pt", "wb") as f:
                pickle.dump(obj, f)
    if meta:
        (local / "actor" / "lora_train_meta.json").write_text(json.dumps({"r": 4, "lora_alpha": 8, "task_type": "CAUSAL_LM"}))
    (local / "actor" / "fsdp_config.json").write_text(json.dumps({"FSDP_version": 2, "world_size": world}))
    (local / "actor" / "huggingface" / "config.json").write_text("{}")
    dest = str(tmp_path / "dest" / "ckpt")
    assert store.publish_checkpoint(str(local), dest, step)["published"]
    return f"{dest}/{local.name}"


def test_a_checkpoint_is_fetched_without_its_optimizer_and_only_when_it_arrived_in_full(tmp_path, capsys):
    uri = _checkpoint(tmp_path, _factors())
    source = lora.fetch(uri + "/", str(tmp_path / "work"))
    assert (source["uri"], source["kind"], source["prefix"], source["world_size"], source["step"], source["pulled"]) == (uri, "checkpoint", "actor/", 4, 80, 7)
    with open(os.path.join(uri, "MANIFEST.json"), "rb") as f:
        assert source["manifest_sha256"] == lora.hashlib.sha256(f.read()).hexdigest()
    got = sorted(store.Store(str(tmp_path / "work" / "src")).sizes())
    assert got == sorted(["MANIFEST.json", "actor/fsdp_config.json", "actor/lora_train_meta.json"] + [f"actor/model_world_size_4_rank_{k}.pt" for k in range(4)])
    assert lora.fetch(uri, str(tmp_path / "work"))["pulled"] == 0          # a second start of the job keeps what it has
    os.truncate(tmp_path / "work" / "src" / "actor" / "model_world_size_4_rank_2.pt", 10)
    assert lora.fetch(uri, str(tmp_path / "work"))["pulled"] == 1          # and replaces a file that is not whole
    assert lora.main(["fetch", "--uri", uri, "--out", str(tmp_path / "work")]) == 0
    assert "adapter source: a trainer checkpoint of 4 rank(s), step 80, 7 file(s)" in capsys.readouterr().out
    # the actor folder itself: the model files without the manifest, and no step (the step is the manifest's, or the folder's name)
    actor = lora.fetch(uri + "/actor", str(tmp_path / "work_actor"))
    assert (actor["prefix"], actor["step"], actor["manifest_sha256"], len(actor["files"])) == ("", None, None, 6)
    # a file that is shorter than the manifest states: nothing is fetched
    os.truncate(os.path.join(uri, "actor", "model_world_size_4_rank_1.pt"), 5)
    with pytest.raises(lora.AdapterError, match="1 file.s. are not as the manifest states them .first: actor/model_world_size_4_rank_1.pt."):
        lora.fetch(uri, str(tmp_path / "work2"))
    assert not (tmp_path / "work2" / "src").exists()
    capsys.readouterr()
    assert lora.main(["fetch", "--uri", str(tmp_path / "nothing"), "--out", str(tmp_path / "work3")]) == 3
    said = capsys.readouterr().err
    assert said.startswith("adapter: ") and "nothing there (or no access)" in said and len(said.splitlines()) == 1


def test_an_adapter_folder_is_used_as_it_is(tmp_path):
    whole = _factors()
    folder = _write(tmp_path / "ready" / "global_step_120" / "lora_adapter", whole)
    source = lora.fetch(os.path.dirname(folder), str(tmp_path / "work"))
    assert (source["kind"], source["prefix"], source["step"], source["manifest_sha256"]) == ("peft", "lora_adapter/", 120, None)
    assert lora.adapter_folder(str(tmp_path / "work")) == str(tmp_path / "work" / "src" / "lora_adapter")
    ident = lora.identity(str(tmp_path / "work"), "trained", dict(model="org/base", name="base"))
    ad = ident["adapter"]
    assert ident["folder"] == str(tmp_path / "work" / "src" / "lora_adapter") and ident["max_lora_rank"] == 8
    assert ad["sha256"] == lora.describe(folder)["sha256"] and (ad["name"], ad["kind"], ad["step"], ad["r"], ad["lora_alpha"]) == ("trained", "peft", 120, 4, 8)
    assert ad["uri"] == os.path.dirname(folder) and ad["served_on"] == {"model": "org/base", "name": "base"} and ad["schema"] == lora.SCHEMA
    with open(tmp_path / "work" / "identity.json") as f:
        assert json.load(f) == ident
    with pytest.raises(lora.AdapterError, match="a PEFT adapter already: nothing to convert"):
        lora.convert(str(tmp_path / "work"))
    for name in ("", "a b", "-x", "a/b", "a:b"):
        with pytest.raises(lora.AdapterError, match="adapter name"):
            lora.identity(str(tmp_path / "work"), name)


# ------------------------------------------------------------------ the conversion, with a stand-in for torch
@pytest.mark.parametrize("sharded", [True, False])
def test_a_checkpoint_becomes_an_adapter_folder(tmp_path, monkeypatch, capsys, sharded):
    _torch(monkeypatch)
    whole = _factors()
    uri = _checkpoint(tmp_path, whole, world=4, sharded=sharded)
    work = str(tmp_path / "work")
    lora.fetch(uri, work)
    assert lora.main(["convert", "--dir", work, "--base", "org/base"]) == 0
    assert "converted: 3 layer(s), 6 tensor(s), rank [4], 192 parameters ['F32'] from 4 file(s) (pieces)" in capsys.readouterr().out
    folder = lora.adapter_folder(work)
    assert folder == os.path.join(work, "peft") and sorted(os.listdir(folder)) == [lora.CONFIG, lora.WEIGHTS]
    with open(os.path.join(folder, lora.CONFIG)) as f:
        cfg = json.load(f)
    assert cfg == lora.adapter_config(4, 8, LAYERS, "org/base")
    with open(os.path.join(folder, lora.WEIGHTS), "rb") as f:
        raw = f.read()
    named = _named(whole)
    table = lora.read_table(os.path.join(folder, lora.WEIGHTS))
    assert [t["name"] for t in table] == sorted(named)
    for t in table:                                                       # every number of the adapter, whole and in its place
        assert numpy.array_equal(numpy.frombuffer(raw[t["begin"]:t["end"]], "<f4").reshape(t["shape"]), named[t["name"]])
    with open(os.path.join(work, "conversion.json")) as f:
        report = json.load(f)
    assert (report["step"], report["files"], report["joined"], report["layers"], report["ranks"], report["lora_alpha"]) == (80, 4, ["pieces"], 3, [4], 8)
    assert report["value_types"] == ["_Sharded" if sharded else "_Tensor"] and report["entries"] == [6, 6, 6, 6]       # base weights are left out
    assert report["first_name_before"].endswith(".lora_A.default.weight") and report["first_name_after"].endswith(".lora_A.weight")
    ident = lora.identity(work, "trained")["adapter"]
    assert (ident["kind"], ident["step"], ident["r"], ident["base_model"], ident["served_on"]) == ("checkpoint", 80, 4, "org/base", None)
    assert ident["sha256"] == lora.describe(_write(tmp_path / "same", whole))["sha256"]      # the hash of the content, however it was made
    assert len(ident["manifest_sha256"]) == 64


def test_the_conversion_says_what_it_needs_and_what_the_checkpoint_lacks(tmp_path, monkeypatch, capsys):
    uri = _checkpoint(tmp_path, _factors(), world=2, meta=False)
    work = str(tmp_path / "work")
    lora.fetch(uri, work)
    for name in ("torch", "safetensors", "safetensors.torch"):
        monkeypatch.setitem(sys.modules, name, None)                      # as on a machine without them
    assert lora.main(["convert", "--dir", work]) == 3
    assert "adapter: a trainer checkpoint is converted with torch and safetensors" in capsys.readouterr().err
    _torch(monkeypatch)
    assert lora.main(["convert", "--dir", work]) == 3
    assert "states no lora_alpha (actor/lora_train_meta.json): give --alpha" in capsys.readouterr().err
    assert lora.main(["convert", "--dir", work, "--alpha", "8"]) == 0
    assert lora.describe(os.path.join(work, "peft"))["lora_alpha"] == 8
    with open(os.path.join(work, "src", "actor", "model_world_size_2_rank_1.pt"), "wb") as f:
        pickle.dump(["not", "a", "state", "dict"], f)
    assert lora.main(["convert", "--dir", work, "--alpha", "8"]) == 3
    assert "a list, not a state dict" in capsys.readouterr().err
    with open(os.path.join(work, "src", "actor", "model_world_size_2_rank_1.pt"), "wb") as f:
        f.write(b"written by another torch")                             # a file this torch cannot unpickle: said in one line, with what to do
    assert lora.main(["convert", "--dir", work, "--alpha", "8"]) == 3
    said = capsys.readouterr().err
    assert "model_world_size_2_rank_1.pt: torch stand-in cannot read it (" in said and "give the adapter folder it writes" in said and len(said.splitlines()) == 1
    assert lora.main(["convert", "--dir", str(tmp_path / "absent")]) == 3 and "no source.json (run fetch first)" in capsys.readouterr().err


# ------------------------------------------------------------------ one records folder, one model
ADAPTER = dict(name="trained", uri="s3://bucket/path/ckpt/global_step_80", step=80, sha256="a" * 64, served_on=dict(model="org/base", name="base"))


def test_the_rule_of_one_records_folder():
    plain = dict(schema="mrgym-run/1", invocations=[{}])                  # a folder the base model played into
    noted = dict(plain, adapter=dict(ADAPTER))
    assert lora.setting_problem(None, 0, None) is None and lora.setting_problem(plain, 0, None) is None      # the base model, as before
    assert lora.setting_problem(None, 0, ADAPTER) is None and lora.setting_problem(noted, 0, ADAPTER) is None
    assert lora.setting_problem(noted, 0, {"name": "trained"}) is None                                       # by name, before the hash is known
    said = lora.setting_problem(noted, 0, None, "RUN/records/cal")
    assert said.startswith("RUN/records/cal holds episodes of the adapter 'trained' (step 80, sha256 aaaaaaaaaaaa, s3://bucket/path/ckpt/global_step_80): the base model needs")
    for cfg, n in ((plain, 0), (None, 3), (dict(schema="mrgym-run/1", invocations=[]), 0)):
        assert "holds episodes played without an adapter (the base model): the adapter 'trained' needs a records folder of its own" in lora.setting_problem(cfg, n, ADAPTER)
        assert "played without an adapter" in lora.setting_problem(cfg, n, {"name": "trained"})
    assert "holds episodes of another adapter, 'trained' (step 80" in lora.setting_problem(noted, 0, dict(ADAPTER, sha256="b" * 64))
    assert "holds episodes of another adapter" in lora.setting_problem(noted, 0, dict(ADAPTER, name="other"))
    assert "holds episodes of another adapter" in lora.setting_problem(noted, 0, {"name": "other"})
    other_base = lora.setting_problem(noted, 0, dict(ADAPTER, served_on=dict(model="org/other", name="base")))
    assert "on the base model org/base (served as base); this job serves it on org/other (served as base)" in other_base
    assert lora.label({"name": "x"}) == "'x'" and lora.label(dict(ADAPTER, step=None)) == "'trained' (sha256 aaaaaaaaaaaa, s3://bucket/path/ckpt/global_step_80)"


def test_the_note_in_run_config_is_kept_by_the_runner(tmp_path, capsys):
    assert lora.RUN_SCHEMA == runner.RUN_SCHEMA
    cal = str(tmp_path / "rec" / "cal")
    assert lora.note_adapter(cal, ADAPTER) is True and lora.note_adapter(cal, dict(ADAPTER, sha256="b" * 64)) is False     # the first note stays
    runner._note_invocation(cal, dict(utc="2026-01-01T00:00:00Z", command="mrgym calibrate ..."))
    runner._note_invocation(cal, dict(utc="2026-01-01T00:00:01Z", command="mrgym calibrate ..."))
    with open(os.path.join(cal, "run_config.json")) as f:
        cfg = json.load(f)
    assert cfg["schema"] == runner.RUN_SCHEMA and len(cfg["invocations"]) == 2
    assert {k: cfg["adapter"][k] for k in ADAPTER} == ADAPTER and cfg["adapter"]["noted_utc"].endswith("Z")
    assert lora.folder_state(cal) == (cfg, 0) and lora.folder_state(str(tmp_path / "absent")) == (None, 0)
    # the command the job runs: quiet when the folder fits, exit code 3 and one line when it does not
    ident = tmp_path / "identity.json"
    ident.write_text(json.dumps({"adapter": ADAPTER}))
    assert lora.main(["setting", "--records", cal, "--identity", str(ident)]) == 0 and capsys.readouterr().out == ""
    assert lora.main(["setting", "--records", cal, "--identity", str(ident), "--write"]) == 0
    assert "as noted in run_config.json" in capsys.readouterr().out
    assert lora.main(["setting", "--records", cal, "--name", "trained"]) == 0
    assert lora.main(["setting", "--records", cal]) == 3
    assert capsys.readouterr().err.startswith(f"adapter: {cal} holds episodes of the adapter 'trained'")
    base = tmp_path / "base" / "cal" / "episodes" / "m" / "e" / "L2" / "s1" / "e0"
    base.mkdir(parents=True)
    (base / "record.json").write_text("{}")                               # records without a run_config.json: still the base model's
    assert lora.folder_state(str(tmp_path / "base" / "cal")) == (None, 1)
    assert lora.main(["setting", "--records", str(tmp_path / "new"), "--records", str(tmp_path / "base" / "cal"), "--name", "trained"]) == 3
    assert "played without an adapter" in capsys.readouterr().err
    assert lora.main(["setting", "--records", str(tmp_path / "base" / "cal")]) == 0
    assert lora.main(["setting", "--records", cal, "--name", "trained", "--write"]) == 3            # a note needs the hash
    assert lora.main(["setting", "--records", str(tmp_path / "new"), "--identity", str(ident), "--write"]) == 0
    with open(tmp_path / "new" / "run_config.json") as f:
        assert json.load(f)["adapter"]["sha256"] == "a" * 64


# ------------------------------------------------------------------ the stand-in server under an adapter's name
def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.load(r)


def _ask(url: str, model: str):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 64}).encode()
    req = urllib.request.Request(url + "/chat/completions", data=body, headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_the_stand_in_answers_the_adapters_name_only_and_counts(tmp_path):
    assert mixstub.parse_served_as(["trained=mix:0.6:0.0", "b=stub:reference"]) == {"trained": "mix:0.6:0.0", "b": "stub:reference"}
    for bad in ("trained", "=mix:1", "trained=org/model", "mix:1=mix:1", "stub:x=stub:reference"):
        with pytest.raises(ValueError):
            mixstub.parse_served_as([bad])
    port_file = tmp_path / "port"
    p = subprocess.Popen([sys.executable, "-m", "mrgym_verl.mixstub", "--port", "0", "--port-file", str(port_file), "--nonce", "n1", "--cells", f"{NOWRAP}:2",
                          "--seeds", "train:9000-9001", "--serve-as", "trained=stub:reference"],
                         env=dict(os.environ, PYTHONPATH=os.pathsep.join([PACKAGE, VERL, os.environ.get("PYTHONPATH", "")])),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        line = p.stdout.readline()
        assert "models: trained (as stub:reference)" in line, line
        url = f"http://127.0.0.1:{port_file.read_text()}"
        assert _get(url + "/health") == {"status": "ok", "nonce": "n1", "served_as": {"trained": "stub:reference"}, "requests": {}}
        assert _get(url + "/v1/models")["data"] == [{"id": "trained", "object": "model", "parent": "stub:reference"}]
        # played through the runner: the records carry the adapter's name, and the outcome is the one of the model behind it
        r = calibrate.run(NOWRAP, "trained", url + "/v1", str(tmp_path / "cal"), levels=[2], n=2, episodes=1, first_seed=9000, max_turns=0, quiet=True)
        assert r["infra_errors"] == 0 and r["calibration"][0]["pass"] == 1.0 and r["calibration"][0]["model"] == "trained"
        assert sorted(os.listdir(tmp_path / "cal" / "episodes")) == ["trained"]
        asked = _get(url + "/health")["requests"]
        assert list(asked) == ["trained"] and asked["trained"] >= 2

        def job_check():                                                  # what calibrate.sh runs after its plan (lib.sh: served_requests)
            script = (f'RUN_ID=x OUT_URI={tmp_path}/out REPO={ROOT} W={tmp_path}/w STUB=1 HOLD_S=0 BOOT_PY={sys.executable}; source {NODE}/lib.sh; '
                      f'PORTS=({port_file.read_text()}); SERVED_ADAPTER=trained; served_requests')
            return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)

        ok = job_check()
        assert ok.returncode == 0 and ok.stdout.strip() == f'requests by model name: {{"trained": {asked["trained"]}}}', ok.stdout + ok.stderr
        # any other name is refused as a server refuses a model it does not serve, and counted: the job fails on it
        for other in ("stub:reference", "mix:0.6:0.0", "base"):
            status, reply = _ask(url + "/v1", other)
            assert status == 400 and f"The model `{other}` does not exist (this stand-in answers as trained only)" in reply["error"]["message"], reply
        assert _get(url + "/health")["requests"] == dict(asked, **{"stub:reference": 1, "mix:0.6:0.0": 1, "base": 1})
        bad = job_check()
        assert bad.returncode == 1 and '"base": 1' in bad.stdout and '"trained"' in bad.stdout, bad.stdout + bad.stderr
    finally:
        p.kill()
        p.wait(timeout=10)


def test_without_a_served_name_the_stand_in_is_as_it_was():
    httpd, url = mixstub.start(0, [(NOWRAP, 2)], {"train": [9000]}, nonce="n2")
    try:
        assert _get(url.rsplit("/v1", 1)[0] + "/health") == {"status": "ok", "nonce": "n2"}
        status, reply = _ask(url, "trained")
        assert status == 400 and "this stand-in answers as" not in reply["error"]["message"]
        assert mixstub.SERVED_AS == {} and mixstub.REQUESTS == {}
    finally:
        httpd.shutdown()


# ------------------------------------------------------------------ the job
def _env(tmp_path, run_id: str, work: str = "work", **more) -> dict:
    return dict(dict(PATH=os.environ["PATH"], HOME=os.environ.get("HOME", "/tmp"), MRGYM_STUB="1", STUB_SKIP_VENV="1", STUB_PYTHON=sys.executable,
                     RUN_ID=run_id, OUT_URI=str(tmp_path / "out"), REPO_SRC=ROOT, WORK_ROOT=str(tmp_path / work), HOLD_S="0", HEARTBEAT_S="0",
                     SYNC_EVERY="1", SUMMARY_EVERY="0", OMP_NUM_THREADS="1", MODEL_HF="stand-in/none", MODEL_NAME="mix:0.5:0.0", CAL_PLAN=f"{NOWRAP}:2",
                     CAL_N="2", CAL_K="2", CAL_WORKERS="2", CAL_PROCS="1", SELFTEST="0"), **more)


def _job(env: dict, timeout: int = 150):
    return subprocess.run(["bash", os.path.join(NODE, "calibrate.sh")], env=env, capture_output=True, text=True, timeout=timeout)


def _records(run) -> list:
    return sorted(glob.glob(str(run / "records" / "cal" / "episodes" / "*" / "*" / "*" / "*" / "*" / "record.json")))


def _leftovers(marker: str) -> list:
    out = subprocess.run(["ps", "-eo", "pid,cmd"], capture_output=True, text=True).stdout.splitlines()
    return [x for x in out if marker in x and " ps " not in x]


def test_the_calibration_of_an_adapter_plays_under_its_name(tmp_path):
    folder = str(tmp_path / "adapter")
    sha = lora.fake(folder)["sha256"]
    p = _job(_env(tmp_path, "t1", CAL_ADAPTER_URI=folder, SELFTEST="1", MODEL_PROFILE="qwen3.8-27b"))
    assert p.returncode == 0, p.stdout[-3000:]
    out = p.stdout
    assert 'self-test ok: 4 episodes, pass 1.0 engine' in out and 'requests by model name {"trained": ' in out      # the self-test asked for the adapter
    assert f"adapter ok: adapter 'trained' (sha256 {sha[:12]}, {folder}): r 4, alpha 8, 2 layer(s), 128 parameters ['F32']" in out
    assert "noted in run_config.json" in out and ", adapter trained " in [x for x in out.splitlines() if x.startswith("servers ready")][0]
    asked = json.loads([x for x in out.splitlines() if x.startswith("requests by model name: ")][0].split(": ", 1)[1].rsplit(" ", 1)[0])
    assert list(asked) == ["trained"] and asked["trained"] >= 4                  # every request of the plan carried the adapter's name
    assert "calibration complete: 4 episode record(s); cells in rule: " in out and f"; adapter trained (sha256 {sha[:12]})" in out
    # what a node would start: LoRA on, the adapter under its name, and no variant with speculative decoding
    node = [x.split("on a node: ", 1)[1] for x in out.splitlines() if "on a node: variant=" in x]
    assert [x.split()[0] for x in node] == ["variant=nomtp"] * 2 + ["variant=plain"] * 2
    for x in node:
        assert "--speculative-config" not in x and "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True" in x
        assert x.endswith("--enable-lora --max-lora-rank 8 --max-loras 2 --max-cpu-loras 4 --lora-modules trained=WORK/adapter/src")
    run = tmp_path / "out" / "runs" / "t1"
    assert (run / "DONE.txt").exists() and len(_records(run)) == 4
    assert sorted(os.listdir(run / "records" / "cal" / "episodes")) == ["trained"]
    recs = calibrate.read_records(str(run / "records" / "cal"), NOWRAP, "trained")
    assert len(recs) == 4 and {r["agent"] for r in recs} == {"trained"}
    with open(run / "records" / "cal" / "run_config.json") as f:
        cfg = json.load(f)
    ad = cfg["adapter"]
    assert (ad["name"], ad["uri"], ad["kind"], ad["step"], ad["sha256"], ad["r"]) == ("trained", folder, "peft", None, sha, 4)
    assert ad["served_on"] == {"model": "stand-in/none", "name": "mix:0.5:0.0"}
    assert all(i["models"] == ["trained"] for i in cfg["invocations"]) and cfg["invocations"]
    with open(run / "calibration_summary.json") as f:
        s = json.load(f)
    assert s["complete"] and s["model"] == "trained" and s["adapter"]["sha256"] == sha and s["adapter"]["uri"] == folder and s["episodes"] == 4
    with open(run / "calibration_summary.md") as f:
        assert f.readline().startswith(f"Calibration of `trained`, a trained adapter (sha256 {sha[:12]}, `{folder}`) on `")
    with open(run / "train_arms.json") as f:
        assert json.load(f)["adapter"]["name"] == "trained"
    with open(run / "logs" / "adapter_identity.json") as f:
        assert json.load(f)["adapter"]["sha256"] == sha
    assert not _leftovers(str(tmp_path))
    # the block of the summary is the adapter's alone: asked for under another name, the records name none
    assert calsum.served_adapter(str(run / "records" / "cal"), "trained")["adapter"]["sha256"] == sha
    assert calsum.served_adapter(str(run / "records" / "cal"), "mix:0.5:0.0") == {} and calsum.served_adapter(str(tmp_path / "absent"), "trained") == {}


def test_a_wrong_adapter_name_stops_the_job_before_it_starts(tmp_path):
    folder = str(tmp_path / "adapter")
    lora.fake(folder)
    for name in ("mix:0.5:0.0", "a b", "policy-x", "-x"):
        p = _job(_env(tmp_path, "n1", CAL_ADAPTER_URI=folder, CAL_ADAPTER_NAME=name))
        assert p.returncode == 2 and f"[boot] FATAL: CAL_ADAPTER_NAME={name}" in p.stdout, p.stdout[-800:]
    assert not (tmp_path / "out").exists()
    p = _job(_env(tmp_path, "n2", CAL_ADAPTER_URI=str(tmp_path / "absent")))                 # a URI that holds nothing: a failed job, before the servers
    assert p.returncode == 1 and "FAILED adapter: " in p.stdout and "nothing there" in p.stdout and "servers ready" not in p.stdout
    p = _job(_env(tmp_path, "n3", CAL_ADAPTER_URI=folder, CAL_ADAPTER_NAME="step-80.a"))
    assert p.returncode == 0 and "servers ready" in p.stdout and ", adapter step-80.a " in p.stdout, p.stdout[-2000:]
    assert sorted(os.listdir(tmp_path / "out" / "runs" / "n3" / "records" / "cal" / "episodes")) == [runner.slug("step-80.a")]


def test_one_records_folder_holds_one_model(tmp_path):
    first, second = str(tmp_path / "adapter"), str(tmp_path / "adapter2")
    lora.fake(first)
    lora.fake(second, seed=1)
    runs = tmp_path / "out" / "runs"
    base = _job(_env(tmp_path, "base"))
    assert base.returncode == 0 and "adapter trained" not in base.stdout and "requests by model name" not in base.stdout, base.stdout[-2000:]
    with open(runs / "base" / "records" / "cal" / "run_config.json") as f:
        before = f.read()
    assert "adapter" not in json.loads(before)
    with open(runs / "base" / "calibration_summary.json") as f:
        assert "adapter" not in json.load(f)
    tuned = _job(_env(tmp_path, "tuned", CAL_ADAPTER_URI=first))
    assert tuned.returncode == 0, tuned.stdout[-2000:]

    def refused(run_id, said, **more):
        p = _job(_env(tmp_path, run_id, **more))
        assert p.returncode == 2 and "REFUSED records: " in p.stdout and said in p.stdout, p.stdout[-2000:]
        assert "servers ready" not in p.stdout and "nothing was played, no marker was written" in p.stdout
        assert not (runs / run_id / "FAILED.txt").exists() and not (runs / run_id / "DONE.txt").exists() and not _records(runs / run_id)
        return p

    # an adapter on the records of the base model, and the base model on an adapter's: refused before anything is installed
    p = refused("x1", "holds episodes played without an adapter (the base model)", CAL_ADAPTER_URI=first, CAL_FROM_URI=str(runs / "base" / "records"))
    assert "adapter ok" not in p.stdout
    p = refused("x2", "holds episodes of the adapter 'trained'", CAL_FROM_URI=str(runs / "tuned" / "records"))
    assert "the base model needs a records folder of its own" in p.stdout
    refused("x3", "holds episodes of another adapter", CAL_ADAPTER_URI=first, CAL_ADAPTER_NAME="other", CAL_FROM_URI=str(runs / "tuned" / "records"))
    # another adapter under the same name, and the same adapter on another base model: refused once its hash is known
    p = refused("x4", "holds episodes of another adapter, 'trained'", CAL_ADAPTER_URI=second, CAL_FROM_URI=str(runs / "tuned" / "records"))
    assert "adapter ok" in p.stdout
    refused("x5", "this job serves it on stand-in/none (served as mix:0.9:0.0)", CAL_ADAPTER_URI=first, MODEL_NAME="mix:0.9:0.0", CAL_FROM_URI=str(runs / "tuned" / "records"))
    # nothing of the two folders changed
    with open(runs / "base" / "records" / "cal" / "run_config.json") as f:
        assert f.read() == before
    assert sorted(os.listdir(runs / "base" / "records" / "cal" / "episodes")) == ["mix_0.5_0.0"] and len(_records(runs / "tuned")) == 4
    # the same adapter continues its records with more instances; the base model continues its own
    more = _job(_env(tmp_path, "tuned2", CAL_ADAPTER_URI=first, CAL_N="3", CAL_FROM_URI=str(runs / "tuned" / "records")))
    assert more.returncode == 0 and "as noted in run_config.json" in more.stdout and "records already present: 4" in more.stdout, more.stdout[-2000:]
    assert "calibration complete: 6 episode record(s)" in more.stdout
    with open(runs / "tuned2" / "records" / "cal" / "run_config.json") as f:
        cfg = json.load(f)
    assert cfg["invocations"][-1]["episodes_already_finished"] == 4 and cfg["invocations"][-1]["episodes_started"] == 2
    again = _job(_env(tmp_path, "base2", CAL_N="3", CAL_FROM_URI=str(runs / "base" / "records")))
    assert again.returncode == 0 and "calibration complete: 6 episode record(s)" in again.stdout, again.stdout[-2000:]
    assert not _leftovers(str(tmp_path))


def test_a_preempted_run_continues_with_its_adapter_and_with_no_other(tmp_path):
    folder = str(tmp_path / "adapter")
    sha = lora.fake(folder)["sha256"]
    env = _env(tmp_path, "k1", CAL_ADAPTER_URI=folder, CAL_N="4", CAL_K="4", CAL_WORKERS="1", CAL_PROCS="2")
    first = _job(dict(env, SIM_DIE_AT="calibrate", SIM_DIE_AFTER_S="4"))
    assert first.returncode == -signal.SIGKILL, first.stdout[-1500:]
    assert not _leftovers(str(tmp_path))
    run = tmp_path / "out" / "runs" / "k1"
    uploaded = _records(run)
    assert not (run / "DONE.txt").exists() and not (run / "FAILED.txt").exists()
    with open(run / "records" / "cal" / "run_config.json") as f:
        assert json.load(f)["adapter"]["sha256"] == sha                    # the note is in the folder before the first episode
    # started again without the adapter, or with another one: refused, and the run can still be continued
    lora.fake(str(tmp_path / "adapter2"), seed=1)
    for work, uri, said in (("work_base", "", "the base model needs a records folder of its own"),
                            ("work_other", str(tmp_path / "adapter2"), "holds episodes of another adapter")):
        p = _job(dict(env, WORK_ROOT=str(tmp_path / work), CAL_ADAPTER_URI=uri))
        assert p.returncode == 2 and "REFUSED records: " in p.stdout and said in p.stdout, p.stdout[-2000:]
        assert not (run / "FAILED.txt").exists() and not (run / "DONE.txt").exists() and _records(run) == uploaded
    second = _job(dict(env, WORK_ROOT=str(tmp_path / "work_fresh")))        # a fresh node
    assert second.returncode == 0, second.stdout[-2500:]
    assert f"records already present: {len(uploaded)}" in second.stdout and "as noted in run_config.json" in second.stdout
    assert "calibration complete: 16 episode record(s)" in second.stdout and f"; adapter trained (sha256 {sha[:12]})" in second.stdout
    with open(run / "calibration_summary.json") as f:
        s = json.load(f)
    assert s["complete"] and s["episodes"] == 16 and s["model"] == "trained" and s["adapter"]["sha256"] == sha
    assert sorted(os.listdir(run / "records" / "cal" / "episodes")) == ["trained"] and len(_records(run)) == 16
    third = _job(dict(env, WORK_ROOT=str(tmp_path / "work_third")))         # a finished run is not started again
    assert third.returncode == 0 and "Nothing to do" in third.stdout
    assert not _leftovers(str(tmp_path))
