"""Standard-library DS41C16B fixture and independent scalar reference for test-host."""
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

prefix = Path("build/test_p33b_fixture")
H, C, V, E, M = 5120, 16, 129280, 6, 16
ids = list(range(12)) + [32320, 32321, 64640, V-1]
x = [(i % 23 - 11)/16 for i in range(H)]
v = [2-i/8 for i in range(16)]
lse = 4.25


def matrix(rows, cols, scale):
    return [[((i*37+j*17+i*j*7) % 31-15)/scale for j in range(cols)] for i in range(rows)]


proj = matrix(C, H, 1024)
emb = matrix(16, E, 32)
ctx = matrix(E, C, 64)
hidden = matrix(M, C+8, 128)
bias, output = matrix(2, M, 64)


def pack(a):
    return b"".join(struct.pack("<f", val)[2:] for row in a for val in row)


table = bytearray(V*E*2)
for i, token in enumerate(ids):
    table[token*12:token*12+12] = pack([emb[i]])
payload = pack(proj) + table + pack(ctx + hidden + [bias, output])
digest = 14695981039346656037
for byte in payload:
    digest = ((digest ^ byte) * 1099511628211) & ((1 << 64)-1)
prefix.with_suffix(".bin").write_bytes(
    struct.pack("<8s8IQ", b"DS41C16B", 1, V, H, 16, C, E, 8, M, digest) + payload)


def dot(a, b):
    return sum(s*t for s, t in zip(a, b))


h = [math.tanh(dot(row, x)) for row in proj]
u = [dot(row, h) for row in ctx]
p = [math.exp(z-lse) for z in v]
entropy = -sum(a*math.log(a) for a in p+[1-sum(p)]) / 5
expected = []
for i in range(16):
    f = [(v[i]-v[0])/4, p[i], i/15, (v[i]-v[0 if i else 1])/4, entropy, .75, i == 0, .03125]
    y = [max(0, b+dot(w, h+f)) for w, b in zip(hidden, bias)]
    expected.append(v[i]+math.tanh(dot(u, emb[i])+dot(output, y)))
prefix.with_suffix(".ref").write_bytes(struct.pack("<16f", *expected))

# Interleaving, same step ID on different slots, K+1 advancement,
# equal position, reset and discontinuous forward jump.
path = prefix.with_suffix(".trc2")
with path.open("wb") as stream:
    stream.write(struct.pack("<8s6I", b"DS41TRC2", 2, 4, 32, V, 4, 1))
    for sid, slot, pos in [(0, 0, 100), (0, 1, 5), (1, 0, 102), (2, 1, 6),
                           (3, 0, 102), (4, 1, 2), (5, 0, 200), (6, 1, 3)]:
        stream.write(struct.pack("<QI7i6f", sid, pos, slot, 0, 1, 0, 1, 1, 1, .5, 1., 1., 1., 0., 0.))
        stream.write(bytes(512+8))
summary = subprocess.check_output([sys.executable, "-B", "tools/train_p19e_res16_adapter.py",
                                   "--verify-trc2", str(path)])
assert json.loads(summary)["n_episodes"] == 5
path.unlink()

# On training machines exercise the actual trainer/exporter too. The independent
# implementation above keeps make test-host usable without PyTorch.
try:
    import torch
    import numpy
except ImportError:
    sys.exit(0)

sys.path.insert(0, str(Path("tools").resolve()))
import train_p33b_b2_adapter as trainer

model = trainer.B2()
with torch.no_grad():
    model.proj.weight.copy_(torch.tensor(proj))
    model.emb.weight[ids] = torch.tensor(emb)
    model.context.weight.copy_(torch.tensor(ctx))
    model.hidden.weight.copy_(torch.tensor(hidden))
    model.hidden.bias.copy_(torch.tensor(bias))
    model.out.weight.copy_(torch.tensor([output]))
    values = torch.tensor([v])
    features = trainer.features(values, torch.tensor([lse]), torch.tensor([3]),
                                torch.ones_like(values, dtype=torch.bool))
    result = values + model(torch.tensor([x]), torch.tensor([ids]), features)
    torch.testing.assert_close(result[0], torch.tensor(expected), atol=1e-5, rtol=0)
    binary = prefix.with_suffix(".bin")
    original = binary.read_bytes()
    model.export(binary)
    assert binary.read_bytes() == original
    q = values.softmax(-1)
    torch.testing.assert_close(trainer.agreement(q, q), q)
    torch.testing.assert_close(trainer.agreement(q*0, q), torch.zeros_like(q))
