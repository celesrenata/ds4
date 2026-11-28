#!/usr/bin/env python3
"""Build a small ds4 composite manifest GGUF for the ISTA GSQ-RCO Coder.

No tensor bytes are copied or changed.  The output is a GGUF header (ds4-native
DeepSeek V4.1 metadata plus a tensor directory) whose tensor offsets address a
composite space: the manifest itself at 0, then backbone shards 2..5 mapped at
page-aligned virtual offsets, then the IQ4_NL Engram file (never mapped; read
by path).  ds4 maps the pieces with MAP_FIXED into one contiguous region.

Lossless normalizations, each checked:
  * metadata keys: copied from a ds4 V4.1 1017 GGUF (same base checkpoint),
    then every overlapping Coder key is compared against the result;
  * n_routed_experts = 192 (from the Coder; router/expert shapes checked);
  * engram.encoding = iq4_nl_row144; per_layer_token_embd is split into the
    two per-layer views blk.{1,14}.engram_embd at their row boundaries;
  * blk.L.engram_gate (== f32(q_norm*k_norm), proven bit-exact) becomes
    engram_q_norm, and engram_k_norm is an all-ones F32 tensor stored in this
    manifest (x*1.0f == x exactly, so the gate product is unchanged);
  * exact type widening, stored in this manifest: BF16 -> F32 for the router,
    compressor and indexer attn_k/proj (the ds4 V4.1 graph has F32 paths but
    no BF16 kernels there), and BF16 -> F16 for indexer.attn_q_b, which is
    verified value-exact before it is written.  Nothing is rounded.

Usage: deepseek41_coder_manifest.py [--dspark-embd-from F16_EMBD_V41.gguf] CODER_DIR REFERENCE_V41.gguf OUT.gguf
(--dspark-embd-from adds a 1.3 GB F16 drafter embedding; needs LLAMA_CPP_DIR for gguf-py.)
"""
import json, os, struct, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import deepseek41_inspect_coder as insp  # noqa: E402

PAGE = 16384
ALIGN = 32
CODER_REPO = "ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF"
CODER_REV = "54229d38d588a66d1c6cff08af7b281b9326c656"
ENGRAM_FILE = "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf"
GGUF_U32, GGUF_STRING, GGUF_ARRAY, GGUF_U64 = 4, 8, 9, 10
IQ4_NL, F32, F16, BF16 = 20, 0, 1, 30
WIDEN_F32 = ("ffn_gate_inp.weight", "attn_compressor_kv.weight", "attn_compressor_gate.weight",
             "indexer.attn_k.weight", "indexer.proj.weight")
EXACT_F16 = ("indexer.attn_q_b.weight",)


def pstr(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def kv_u32(k, v): return pstr(k) + struct.pack("<II", GGUF_U32, v)
def kv_str(k, v): return pstr(k) + struct.pack("<I", GGUF_STRING) + pstr(v)


def kv_arr(k, kind, vals):
    h = pstr(k) + struct.pack("<IIQ", GGUF_ARRAY, kind, len(vals))
    if kind == GGUF_STRING:
        return h + b"".join(pstr(v) for v in vals)
    return h + struct.pack("<%d%s" % (len(vals), {GGUF_U32: "I", GGUF_U64: "Q"}[kind]), *vals)


def raw_kvs(path):
    """Return [(key, value, raw_record_bytes)] for a GGUF header."""
    f = open(path, "rb")
    data = f.read(64 << 20)

    class C:
        p = 0
    def rd(fmt):
        n = struct.calcsize(fmt); v = struct.unpack_from("<" + fmt, data, C.p)[0]; C.p += n; return v
    def rs():
        n = rd("Q"); s = data[C.p:C.p + n].decode("utf8", "replace"); C.p += n; return s
    scal = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    def rv(t):
        if t == 8: return rs()
        if t == 9:
            et = rd("I"); n = rd("Q")
            if et in (8, 9): return [rv(et) for _ in range(n)]
            fmt = scal[et]; v = list(struct.unpack_from("<%d%s" % (n, fmt), data, C.p))
            C.p += struct.calcsize(fmt) * n; return v
        return rd(scal[t])
    assert data[:4] == b"GGUF"; C.p = 4
    rd("I"); rd("Q"); nk = rd("Q")
    out = []
    for _ in range(nk):
        s = C.p; k = rs(); t = rd("I"); v = rv(t); out.append((k, v, data[s:C.p]))
    return out


def fail(msg):
    sys.exit(f"coder-manifest: FAIL: {msg}")


def main():
    args = sys.argv[1:]
    dspark_src = None
    if "--dspark-embd-from" in args:
        i = args.index("--dspark-embd-from")
        dspark_src = args[i + 1]
        del args[i:i + 2]
    if len(args) != 3:
        sys.exit(__doc__)
    src, ref_path, out_path = args
    src = os.path.abspath(src)
    shard_paths = [os.path.join(src, "IQ2_XXS", "DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-%05d-of-00006.gguf" % i)
                   for i in range(1, 6)]
    engram_path = os.path.join(src, ENGRAM_FILE)
    for p in shard_paths + [engram_path]:
        if not os.path.isfile(p): fail(f"missing {p}")
    coder = {k: v for k, v, _ in raw_kvs(shard_paths[0])}
    ref = raw_kvs(ref_path)
    refd = {k: v for k, v, _ in ref}
    P = "deepseek41."
    if refd.get("general.architecture") != "deepseek41" or \
            refd.get("general.source.revision") != "1bae0e1088993b9b82de08f59de5be5a34e42170":
        fail("reference must be a ds4 DeepSeek V4.1 Flash 1017 GGUF")
    if coder.get("general.architecture") != "deepseek41" or coder.get("split.count") != 6:
        fail("not the Coder metadata shard")

    # Coder llama.cpp-style key -> expected value in ds4 terms.
    n_expert = coder[P + "expert_count"]
    expect = {
        P + "num_hidden_layers": coder[P + "block_count"],
        P + "hidden_size": coder[P + "embedding_length"],
        P + "num_attention_heads": coder[P + "attention.head_count"],
        P + "num_key_value_heads": coder[P + "attention.head_count_kv"],
        P + "head_dim": coder[P + "attention.key_length"],
        P + "qk_rope_head_dim": coder[P + "rope.dimension_count"],
        P + "q_lora_rank": coder[P + "attention.q_lora_rank"],
        P + "o_lora_rank": coder[P + "attention.output_lora_rank"],
        P + "o_groups": coder[P + "attention.output_group_count"],
        P + "n_shared_experts": coder[P + "expert_shared_count"],
        P + "num_experts_per_tok": coder[P + "expert_used_count"],
        P + "moe_intermediate_size": coder[P + "expert_feed_forward_length"],
        P + "max_position_embeddings": coder[P + "context_length"],
        P + "sliding_window": coder[P + "attention.sliding_window"],
        P + "index_n_heads": coder[P + "attention.indexer.head_count"],
        P + "index_head_dim": coder[P + "attention.indexer.key_length"],
        P + "index_topk": coder[P + "attention.indexer.top_k"],
        P + "candidate_source_layer_id": coder[P + "attention.indexer.candidate_source_layer"],
        P + "candidate_topk_blocks": coder[P + "attention.indexer.candidate_top_k_blocks"],
        P + "candidate_block_size": coder[P + "attention.indexer.candidate_block_size"],
        P + "hc_mult": coder[P + "hyper_connection.count"],
        P + "hc_sinkhorn_iters": coder[P + "hyper_connection.sinkhorn_iterations"],
        P + "rope_theta": int(coder[P + "rope.freq_base"]),
        P + "compress_rope_theta": int(coder[P + "attention.compress_rope_freq_base"]),
        P + "kv_source_layer_ids": coder[P + "attention.kv_source_layers"],
        P + "index_source_layer_ids": coder[P + "attention.indexer.source_layers"],
        P + "compress_ratios": coder[P + "attention.compress_ratios"][:coder[P + "block_count"]],
        P + "norm_topk_prob": coder[P + "expert_weights_norm"],
        P + "engram.layer_ids": coder[P + "ple.layers"],
        P + "engram.multipliers": coder[P + "ple.layer_multipliers"],
        P + "engram.primes": coder[P + "ple.head_vocab_sizes"],
        P + "engram.token_map": coder[P + "engram.token_map"],
        P + "engram.compressed_vocab_size": max(coder[P + "engram.token_map"]) + 1,
        P + "engram.pad_id": coder[P + "engram.token_map"][coder[P + "engram.pad_token_id"]],
        "tokenizer.ggml.tokens": coder["tokenizer.ggml.tokens"],
        "tokenizer.ggml.merges": coder["tokenizer.ggml.merges"],
        "tokenizer.ggml.bos_token_id": coder["tokenizer.ggml.bos_token_id"],
        "tokenizer.ggml.eos_token_id": coder["tokenizer.ggml.eos_token_id"],
        "tokenizer.ggml.model": coder["tokenizer.ggml.model"],
        "tokenizer.ggml.pre": coder["tokenizer.ggml.pre"],
    }
    fexpect = {
        P + "rms_norm_eps": coder[P + "attention.layer_norm_rms_epsilon"],
        P + "hc_eps": coder[P + "hyper_connection.epsilon"],
        P + "routed_scaling_factor": coder[P + "expert_weights_scale"],
        P + "rope_scaling.factor": coder[P + "rope.scaling.factor"],
        P + "rope_scaling.beta_fast": coder[P + "rope.scaling.yarn_beta_fast"],
        P + "rope_scaling.beta_slow": coder[P + "rope.scaling.yarn_beta_slow"],
        P + "rope_scaling.original_max_position_embeddings": coder[P + "rope.scaling.original_context_length"],
    }
    clamps = set(coder[P + "swiglu_clamp_exp"]) | set(coder[P + "swiglu_clamp_shexp"])
    if len(clamps) != 1: fail(f"non-uniform swiglu clamp {clamps}")
    fexpect[P + "swiglu_limit"] = clamps.pop()
    hv, ho = coder[P + "ple.head_vocab_sizes"], coder[P + "ple.head_offsets"]
    heads = coder[P + "ple.heads_per_ngram"] * (coder[P + "ple.ngram_size"] - 1)
    if len(hv) != 2 * heads or any(ho[i] != sum(hv[:i]) for i in range(len(hv))):
        fail("Engram head offsets are not the cumulative head vocab sizes")
    rows = [sum(hv[:heads]), sum(hv[heads:])]
    expect[P + "engram.rows"] = rows
    if coder[P + "hash_layer_count"] != 0: fail("hash layers not supported")
    if coder[P + "expert_gating_func"] != 4: fail("unexpected expert gating func")

    overrides = {"general.name", P + "n_routed_experts", P + "engram.encoding", P + "quantization",
                 P + "calibration", P + "config", "general.alignment", "tokenizer.chat_template"}
    for k, v in expect.items():
        if k not in refd: fail(f"reference lacks {k}")
        if refd[k] != v: fail(f"{k}: Coder value differs from reference")
    for k, v in fexpect.items():
        if abs(refd[k] - v) > 1e-6 * max(1.0, abs(v)): fail(f"{k}: {refd[k]} != {v}")

    cfg = json.loads(refd[P + "config"])
    cfg["text_config"]["n_routed_experts"] = n_expert
    cfg["ds4_note"] = f"ISTA GSQ-RCO Coder {CODER_REV}: experts pruned to {n_expert}; per-tensor GGUF types kept"
    records = []
    for k, v, raw in ref:
        if k in overrides or k.startswith("ds4.composite."): continue
        records.append(raw)
    records += [
        kv_str("general.name", "DeepSeek V4.1 Flash 1017 GSQ-RCO Coder"),
        kv_u32("general.alignment", ALIGN),
        kv_u32(P + "n_routed_experts", n_expert),
        kv_str(P + "engram.encoding", "iq4_nl_row144"),
        kv_str(P + "quantization", "GSQ-RCO IQ2_XXS build: IQ1_M/IQ2_XXS/IQ2_XS experts; Q5_K/Q8_0 dense; IQ4_NL Engram"),
        kv_str(P + "calibration", "gsq-rco"),
        kv_str(P + "config", json.dumps(cfg, sort_keys=True, separators=(",", ":"))),
        kv_str("general.quantized_by", "ISTA DASLab"),
        kv_str("ds4.variant", "gsq-rco-coder"),
        kv_str("ds4.source.repo", CODER_REPO),
        kv_str("ds4.source.revision", CODER_REV),
    ]
    if "tokenizer.chat_template" in coder:
        records.append(kv_str("tokenizer.chat_template", coder["tokenizer.chat_template"]))

    # Tensor directory from shards 2..5 and the Engram file.
    pieces, tensors = [], []
    for idx, p in enumerate(shard_paths[1:] + [engram_path]):
        kv, infos, ds, al, size = insp.parse(p)
        if al != ALIGN: fail(f"{p}: alignment {al}")
        floor = ds // PAGE * PAGE
        pieces.append({"path": p, "file_offset": floor, "length": size - floor, "data": ds,
                       "file_size": size, "mapped": int(idx < 4), "infos": infos})
    names = set()
    derived = bytearray()

    def add_blob(b):
        while len(derived) % ALIGN:
            derived.append(0)
        off = len(derived)
        derived.extend(b)
        return off
    ones_off = add_blob(struct.pack("<%df" % (5120 * 4), *([1.0] * (5120 * 4))))

    def bf16_values(pc, off, n):
        with open(pc["path"], "rb") as f:
            f.seek(pc["data"] + off)
            raw = np.frombuffer(f.read(2 * n), dtype="<u2")
        return (raw.astype(np.uint32) << 16).view(np.float32)
    widened = {"f32": 0, "f16": 0}
    # Directory entries: (name, dims, type, piece_index or -1 for manifest blob, offset in piece data)
    entries = []
    for pi, pc in enumerate(pieces):
        for name, dims, ty, off in pc["infos"]:
            insp.tensor_bytes(dims, ty, pc["path"], name)
            if name in names: fail(f"duplicate {name}")
            names.add(name)
            if name == "per_layer_token_embd.weight":
                if ty != IQ4_NL or dims != [256, sum(rows)]: fail("unexpected Engram table shape")
                entries.append(("blk.1.engram_embd.weight", [256, rows[0]], IQ4_NL, pi, off))
                entries.append(("blk.14.engram_embd.weight", [256, rows[1]], IQ4_NL, pi, off + rows[0] * 144))
            elif name.endswith(".engram_gate.weight"):
                if ty != F32 or dims != [5120, 4]: fail(f"unexpected {name}")
                layer = name.split(".")[1]
                entries.append((f"blk.{layer}.engram_q_norm.weight", dims, ty, pi, off))
                entries.append((f"blk.{layer}.engram_k_norm.weight", dims, ty, -1, ones_off))
            else:
                if name.endswith("ffn_gate_inp.weight") and dims[1] != n_expert: fail(f"{name} router width")
                if "_exps." in name and dims[2] != n_expert: fail(f"{name} expert count")
                n = 1
                for dd in dims:
                    n *= dd
                if ty == BF16 and name.endswith(WIDEN_F32):
                    x = bf16_values(pc, off, n)
                    entries.append((name, dims, F32, -1, add_blob(x.astype("<f4").tobytes())))
                    widened["f32"] += 1
                elif ty == BF16 and name.endswith(EXACT_F16):
                    x = bf16_values(pc, off, n)
                    h = x.astype(np.float16)
                    if not np.array_equal(h.astype(np.float32), x):
                        fail(f"{name} is not exactly F16")
                    entries.append((name, dims, F16, -1, add_blob(h.astype("<f2").tobytes())))
                    widened["f16"] += 1
                elif ty == BF16:
                    fail(f"BF16 tensor {name} has no exact conversion rule")
                else:
                    entries.append((name, dims, ty, pi, off))
    if len(names) != coder["split.tensors.count"]: fail("tensor count mismatch")
    if dspark_src:
        # DSpark drafters borrow an F16 token embedding. The target keeps its
        # own Q5_K table; this copy is read only by the drafter. Source: the
        # original-precision F16 table of a ds4 1017 GGUF (same base model,
        # embedding not pruned), checked against the Coder's own table.
        _, dinf, dds, _, _ = insp.parse(dspark_src)
        dt = [(n, d, t, o) for n, d, t, o in dinf if n == "token_embd.weight"]
        if not dt or dt[0][2] != F16 or dt[0][1] != [5120, 129280]:
            fail("--dspark-embd-from needs an F16 [5120,129280] token_embd")
        nbytes = 5120 * 129280 * 2
        with open(dspark_src, "rb") as f:
            f.seek(dds + dt[0][3])
            f16 = f.read(nbytes)
        coder_t = [(pi, off) for pi, pc in enumerate(pieces) for n, d, t, off in pc["infos"] if n == "token_embd.weight"]
        pi, off = coder_t[0]
        if os.environ.get("LLAMA_CPP_DIR"):
            sys.path.insert(0, os.path.join(os.environ["LLAMA_CPP_DIR"], "gguf-py"))
        emb_rows = np.frombuffer(f16, dtype="<f2").reshape(129280, 5120)[:4096].astype(np.float64)
        with open(pieces[pi]["path"], "rb") as f:
            f.seek(pieces[pi]["data"] + off)
            q5 = f.read(4096 * 5120 // 256 * 176)
        try:
            from gguf import quants
            from gguf.constants import GGMLQuantizationType as Q
            deq = quants.dequantize(np.frombuffer(q5, np.uint8).reshape(4096, -1), Q.Q5_K).astype(np.float64)
            rel = float(np.sqrt(((deq - emb_rows) ** 2).mean() / (emb_rows ** 2).mean()))
            if rel > 0.1: fail(f"F16 embedding does not match the Coder table (rel rms {rel:.3f})")
            print(f"dspark embedding: Q5_K vs F16 rel rms on 4096 rows = {rel:.4f}")
        except ImportError:
            fail("gguf-py is needed to check the drafter embedding: set LLAMA_CPP_DIR")
        entries.append(("ds4.dspark_token_embd.weight", [5120, 129280], F16, -1, add_blob(f16)))

    kv_blob = b"".join(records)
    ncomp = len(pieces)
    def header_bytes(comp_records, dir_blob):
        return b"GGUF" + struct.pack("<IQQ", 3, len(entries), len(records) + len(comp_records)) + \
            kv_blob + b"".join(comp_records) + dir_blob
    # Composite records have fixed size given fixed-width values; compute layout iteratively.
    virt = [0] * ncomp
    for _ in range(3):
        def comp_recs():
            rel = [os.path.relpath(pc["path"], os.path.dirname(os.path.abspath(out_path))) for pc in pieces]
            return [kv_u32("ds4.composite.version", 1),
                    kv_arr("ds4.composite.files", GGUF_STRING, rel),
                    kv_arr("ds4.composite.file_offset", GGUF_U64, [pc["file_offset"] for pc in pieces]),
                    kv_arr("ds4.composite.virt_offset", GGUF_U64, virt),
                    kv_arr("ds4.composite.length", GGUF_U64, [pc["length"] for pc in pieces]),
                    kv_arr("ds4.composite.file_size", GGUF_U64, [pc["file_size"] for pc in pieces]),
                    kv_arr("ds4.composite.mapped", GGUF_U32, [pc["mapped"] for pc in pieces])]
        dir_size = sum(len(pstr(n)) + 4 + 8 * len(d) + 4 + 8 for n, d, *_ in entries)
        hdr_len = len(header_bytes(comp_recs(), b"\0" * dir_size))
        data_pos = (hdr_len + ALIGN - 1) // ALIGN * ALIGN
        manifest_end = data_pos + len(derived)
        v = (manifest_end + PAGE - 1) // PAGE * PAGE
        new = []
        for pc in pieces:
            new.append(v)
            v = (v + pc["length"] + PAGE - 1) // PAGE * PAGE
        if new == virt: break
        virt = new
    dir_blob = b""
    for name, dims, ty, pi, off in entries:
        if pi < 0:
            abs_off = data_pos + off
        else:
            pc = pieces[pi]
            abs_off = virt[pi] + (pc["data"] - pc["file_offset"]) + off
        rel = abs_off - data_pos
        if rel % ALIGN: fail(f"{name} misaligned in composite space")
        dir_blob += pstr(name) + struct.pack("<I", len(dims)) + struct.pack("<%dQ" % len(dims), *dims) + \
            struct.pack("<IQ", ty, rel)
    hdr = header_bytes(comp_recs(), dir_blob)
    if (len(hdr) + ALIGN - 1) // ALIGN * ALIGN != data_pos: fail("layout did not converge")
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(hdr + b"\0" * (data_pos - len(hdr)) + bytes(derived))
    os.replace(tmp, out_path)
    print(json.dumps({"manifest": out_path, "bytes": data_pos + len(derived), "widened": widened, "tensors": len(entries),
                      "virt_offset": virt, "resident_end": virt[3] + pieces[3]["length"],
                      "engram_rows": rows}, indent=1))


if __name__ == "__main__":
    main()
