#!/usr/bin/env python3
"""Check that every manifest tensor resolves to its original Coder bytes. Usage: CODER_DIR MANIFEST INVENTORY_JSON"""
import sys, json, os, struct
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deepseek41_inspect_coder as I, deepseek41_coder_manifest as M
D, mp, inv = sys.argv[1:4]
kv = {k: v for k, v, _ in M.raw_kvs(mp)}
_, inf, ds, _, sz = I.parse(mp)
files = [os.path.join(os.path.dirname(mp), f) for f in kv['ds4.composite.files']]
fo, vo, ln = kv['ds4.composite.file_offset'], kv['ds4.composite.virt_offset'], kv['ds4.composite.length']
J = json.load(open(inv)); orig = {t['name']: t for t in J['tensors']}
def loc(a):
    for i in range(len(vo)):
        if vo[i] <= a < vo[i] + ln[i]: return files[i], a - vo[i] + fo[i]
    raise AssertionError(f"offset {a} outside every piece")
n = 0
widened = 0
for name, d, t, rel in inf:
    a = ds + rel; b, _ = I.tensor_bytes(d, t, mp, name)
    if name == 'ds4.dspark_token_embd.weight':
        assert t == 1 and a + b <= sz  # drafter-only F16 copy stored in the manifest
        continue
    if name.endswith('engram_k_norm.weight'):
        assert a + b <= sz
        with open(mp, 'rb') as f: f.seek(a); assert set(struct.unpack('<%df' % (b // 4), f.read(b))) == {1.0}
        continue
    src0 = orig.get(name)
    if src0 and src0['type'] == 'BF16' and t in (0, 1):
        # Widened copy in the manifest: every value must equal the original BF16 value.
        assert a + b <= sz
        sf = os.path.join(D, J['shards'][src0['shard']]['file'])
        with open(sf, 'rb') as fh: fh.seek(src0['offset']); raw = np.frombuffer(fh.read(src0['bytes']), '<u2')
        ref = (raw.astype(np.uint32) << 16).view(np.float32)
        with open(mp, 'rb') as fh: fh.seek(a); got = np.frombuffer(fh.read(b), '<f4' if t == 0 else '<f2').astype(np.float32)
        assert np.array_equal(ref, got), name
        widened += 1
        continue
    f, off = loc(a); assert loc(a + b - 1)[0] == f
    if name.endswith('engram_embd.weight'):
        # blk.1 occupies the first rows[0] rows of the shared table; blk.14
        # starts right after them.  rows[0] is the engine's fixed blk.1 row
        # count (ds4.c engram rows[] = {384006168, 384016682}); the table is
        # never re-split, so blk.14's data begins at rows[0] * 144.
        src = orig['per_layer_token_embd.weight']
        row0 = 384006168
        assert src['dims'][0] == 256, name
        so = src['offset'] + (0 if name.startswith('blk.1.') else row0 * 144)
    else:
        src = orig[name.replace('engram_q_norm', 'engram_gate')]; so = src['offset']
    sf = os.path.join(D, J['shards'][src['shard']]['file'])
    assert os.path.samefile(f, sf) and off == so, (name, f, off, sf, so)
    n += 1
print(f'verified {n} tensors at original file offsets, {widened} widened tensors value-exact, 2 ones tensors')
