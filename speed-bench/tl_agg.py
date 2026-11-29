import sys, collections
# Group encoder records by batch; the verify batches are the long ones (>60 ms of GPU time).
def load(p):
    batches = collections.OrderedDict()
    for line in open(p):
        if line.startswith('B '):
            _, seq, n, s, e = line.split()[:5]
            batches.setdefault(seq, {'gpu_ms': (float(e) - float(s)) / 1e6, 'k': collections.Counter(), 'n': collections.Counter()})
        elif line.startswith('E '):
            f = line.split()
            seq, dur, name = f[1], float(f[5]), f[11]
            b = batches.setdefault(seq, {'gpu_ms': 0, 'k': collections.Counter(), 'n': collections.Counter()})
            b['k'][name] += dur / 1000.0; b['n'][name] += 1
    return batches
def verify_profile(p, min_ms):
    bs = [b for b in load(p).values() if sum(b['k'].values()) > min_ms]
    tot = collections.Counter(); cnt = collections.Counter()
    for b in bs:
        tot.update(b['k']); cnt.update(b['n'])
    n = max(len(bs), 1)
    return {k: v / n for k, v in tot.items()}, {k: v / n for k, v in cnt.items()}, n
a, an, na = verify_profile(sys.argv[1], float(sys.argv[3]))
b, bn, nb = verify_profile(sys.argv[2], float(sys.argv[3]))
print("verify batches: A %d  B %d   per-cycle ms  A=%.1f  B=%.1f" % (na, nb, sum(a.values()), sum(b.values())))
keys = sorted(set(a) | set(b), key=lambda k: -(b.get(k, 0) - a.get(k, 0)))
print("%-58s %8s %8s %8s %6s %6s" % ("kernel", "A ms", "B ms", "B-A", "A n", "B n"))
for k in keys[:28]:
    print("%-58s %8.2f %8.2f %8.2f %6.0f %6.0f" % (k[:58], a.get(k, 0), b.get(k, 0), b.get(k, 0) - a.get(k, 0), an.get(k, 0), bn.get(k, 0)))
