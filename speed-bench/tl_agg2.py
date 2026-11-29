import sys, collections
# Everything after the last prefill batch (indexed mixed attention marks prefill) is decode/verify.
def prof(p, cycles):
    recs = []; cur = None; last_prefill = -1
    for line in open(p):
        if line.startswith('E '):
            f = line.split(); recs.append((f[1], float(f[5]), f[11]))
            if 'indexed_mixed_attention' in f[11]: last_prefill = len(recs)
    tot = collections.Counter(); n = collections.Counter()
    for seq, dur, name in recs[last_prefill:]:
        tot[name] += dur / 1000.0; n[name] += 1
    return {k: v / cycles for k, v in tot.items()}, {k: v / cycles for k, v in n.items()}
ca, cb = int(sys.argv[3]), int(sys.argv[4])
a, an = prof(sys.argv[1], ca); b, bn = prof(sys.argv[2], cb)
print("GPU kernel ms per verify cycle: A=%.1f (%d disp)  B=%.1f (%d disp)" % (sum(a.values()), sum(an.values()), sum(b.values()), sum(bn.values())))
keys = sorted(set(a) | set(b), key=lambda k: -(b.get(k, 0) - a.get(k, 0)))
print("%-56s %7s %7s %7s %6s %6s" % ("kernel", "A ms", "B ms", "B-A", "A n", "B n"))
for k in keys[:int(sys.argv[5]) if len(sys.argv) > 5 else 25]:
    print("%-56s %7.2f %7.2f %7.2f %6.0f %6.0f" % (k[:56], a.get(k, 0), b.get(k, 0), b.get(k, 0) - a.get(k, 0), an.get(k, 0), bn.get(k, 0)))
