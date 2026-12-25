#!/usr/bin/env python3
"""Fail-closed inspector for the ISTA GSQ-RCO Coder multi-shard GGUF.

Reads headers only (no tensor data is loaded), validates every tensor against
its shard, and writes a JSON manifest.  Usage:
    deepseek41_inspect_coder.py DIR [-o manifest.json]
DIR holds IQ2_XXS/*-of-*.gguf backbone shards (the 1017 Coder has 6 with the
Engram as a symlinked shard 6; the 1214 GSQ-RCO has 5) and the Engram GGUF.
"""
import glob, json, os, struct, sys
from collections import Counter

# ggml type id -> (name, values per block, bytes per block)
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36), 10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4),
    27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
}


class Fail(Exception):
    pass


def parse(path):
    f = open(path, "rb")
    size = os.fstat(f.fileno()).st_size

    def r(fmt):
        n = struct.calcsize(fmt)
        b = f.read(n)
        if len(b) != n:
            raise Fail(f"{path}: truncated header")
        return struct.unpack("<" + fmt, b)[0]

    def rs():
        n = r("Q")
        if n > 1 << 28:
            raise Fail(f"{path}: absurd string length {n}")
        return f.read(n).decode("utf8", "replace")

    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def rv(t):
        if t == 8:
            return rs()
        if t == 9:
            et = r("I"); n = r("Q")
            if et == 8 or et == 9 or n > 1 << 24:
                return [rv(et) for _ in range(n)] if n <= 1 << 24 else None
            fmt = scal[et]
            raw = f.read(struct.calcsize(fmt) * n)
            return list(struct.unpack("<%d%s" % (n, fmt), raw))
        return r(scal[t])

    if f.read(4) != b"GGUF":
        raise Fail(f"{path}: not GGUF")
    ver = r("I"); nt = r("Q"); nk = r("Q")
    if ver != 3:
        raise Fail(f"{path}: GGUF version {ver} unsupported")
    kv = {}
    for _ in range(nk):
        k = rs(); t = r("I"); kv[k] = rv(t)
    infos = []
    for _ in range(nt):
        name = rs(); nd = r("I")
        dims = [r("Q") for _ in range(nd)]
        ty = r("I"); off = r("Q")
        infos.append((name, dims, ty, off))
    align = kv.get("general.alignment", 32)
    data_start = (f.tell() + align - 1) // align * align
    return kv, infos, data_start, align, size


def tensor_bytes(dims, ty, path, name):
    if ty not in TYPES:
        raise Fail(f"{path}: tensor {name}: unsupported ggml type {ty}")
    tn, blk, bpb = TYPES[ty]
    n = 1
    for d in dims:
        n *= d
    if dims[0] % blk:
        raise Fail(f"{path}: tensor {name} ({tn}): row {dims[0]} not a multiple of block {blk}")
    return n // blk * bpb, tn


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    root = sys.argv[1]
    out = sys.argv[sys.argv.index("-o") + 1] if "-o" in sys.argv else None
    # 1017 layout: IQ2_XXS/*-of-00006.gguf with the Engram as symlinked shard 6.
    # 1214 layout: IQ2_XXS/*-of-00005.gguf with the Engram as a separate file.
    shards = sorted(glob.glob(os.path.join(root, "IQ2_XXS", "*-of-*.gguf")))
    if not shards:
        raise Fail(f"no shards under {root}/IQ2_XXS")
    # The 1017 layout's shard 6 is a symlink to the Engram file, not a shard
    # with its own tensors; drop it from the shard list.
    engram = None
    for cand in (os.path.join(root, "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf"),
                 os.path.join(root, "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf")):
        if os.path.isfile(cand):
            engram = cand
            break
    if engram is None:
        for p in shards:
            if os.path.islink(p) and "Engram" in os.path.basename(os.path.realpath(p)):
                engram = os.path.realpath(p)
                break
    backbone = []
    for p in shards:
        if engram and os.path.realpath(p) == engram:
            continue
        backbone.append(p)
    if engram is None:
        raise Fail(f"no Engram GGUF found under {root}")
    files = backbone + [engram]
    for p in files:
        if not os.path.isfile(p):
            raise Fail(f"missing shard file {p}")
    kv0, _, _, _, _ = parse(backbone[0])
    n_shards = int(backbone[0].rsplit("-of-", 1)[1].split(".")[0])
    if len(backbone) != n_shards or kv0.get("split.count") != n_shards:
        raise Fail(f"expected {n_shards} backbone shards + Engram "
                   f"(split.count={kv0.get('split.count')}, found {len(backbone)})")
    manifest = {"arch": kv0.get("general.architecture"), "shards": [], "tensors": []}
    seen = set()
    for idx, p in enumerate(files):
        kv, infos, ds, align, size = parse(p)
        manifest["shards"].append({"index": idx, "file": os.path.relpath(p, root), "bytes": size,
                                   "data_start": ds, "alignment": align, "tensors": len(infos)})
        for name, dims, ty, off in infos:
            if name in seen:
                raise Fail(f"duplicate tensor {name}")
            seen.add(name)
            nbytes, tn = tensor_bytes(dims, ty, p, name)
            abs_off = ds + off
            if off % align:
                raise Fail(f"{p}: tensor {name} offset {off} not aligned to {align}")
            if abs_off + nbytes > size:
                raise Fail(f"{p}: tensor {name} [{abs_off}, +{nbytes}) beyond EOF {size}")
            row = nbytes // dims[1] if len(dims) > 1 else nbytes
            manifest["tensors"].append({"name": name, "type": tn, "dims": dims, "bytes": nbytes,
                                        "shard": idx, "offset": abs_off,
                                        "expert_count": dims[2] if len(dims) == 3 else None,
                                        "expert_stride": nbytes // dims[2] if len(dims) == 3 else None,
                                        "row_bytes": row})
    expect = kv0.get("split.tensors.count")
    manifest["split_tensors_count_meta"] = expect
    manifest["tensor_count"] = len(manifest["tensors"])
    if expect is not None and expect != len(manifest["tensors"]):
        raise Fail(f"tensor count {len(manifest['tensors'])} != split.tensors.count {expect}")
    inv = Counter(t["type"] for t in manifest["tensors"])
    manifest["type_inventory"] = dict(inv)
    manifest["type_bytes"] = {k: sum(t["bytes"] for t in manifest["tensors"] if t["type"] == k) for k in inv}
    s = json.dumps(manifest, indent=1)
    if out:
        open(out, "w").write(s)
    print(json.dumps({k: manifest[k] for k in ("tensor_count", "type_inventory", "type_bytes")}, indent=1))


if __name__ == "__main__":
    try:
        main()
    except Fail as e:
        sys.exit(f"inspect: FAIL: {e}")
