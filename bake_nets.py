"""Writes the two networks that look at a photo into files net.odin can run, one of them again as plain steps in the order they happen.

    python bake_nets.py <glr_head_large/model.tflite> <gmr_head/model.tflite>       writes found/marks.net and guess.net, together about 1.7 GB

Large tables are kept in half precision, in strips of 32 outputs, the way the multiplication wants them.
"""
import os, sys
import numpy as np
from ai_edge_litert import schema_py_generated as sg
HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) != 3: sys.exit(__doc__)
NETS = {"marks": (sys.argv[1], 0, ["image"], ["landmarks_pixel", "landmarks_variances"]),
        "guess": (sys.argv[2], 1, ["color_image", "camera_to_image"], ["identity.coefficients", "expression.coefficients", "rotations.rotmats", "translation.camera"])}
KINDS = "FULL MATCH SOFTMAX GELU MEAN TRANSPOSE SLICE PLACE PATCH ADD SUB SUBRELU MUL DIV MINIMUM MAXIMUM LESS LESS_EQUAL GREATER_EQUAL SELECT RSQRT ABS SIGN EXP LOG RELU NEG SQUARE SIN COS".split()  # the same order as Kind in net.odin
TWO = "ADD SUB MUL DIV MINIMUM MAXIMUM LESS LESS_EQUAL GREATER_EQUAL".split()
ONE = "RSQRT ABS SIGN EXP LOG RELU NEG SQUARE SIN COS GELU SOFTMAX".split()
names = lambda c: {v: k for k, v in vars(c).items() if isinstance(v, int)}


def bake(name, path, which, ins, outs):
    raw = np.memmap(path, dtype=np.uint8, mode="r"); m = sg.Model.GetRootAsModel(raw, 0); G = m.Subgraphs(which)
    op_names, dtypes = names(sg.BuiltinOperator), {0: np.float32, 2: np.int32, 3: np.uint8, 4: np.int64, 6: bool}
    tensors, const = [], {}
    for i in range(G.TensorsLength()):
        t = G.Tensors(i); b = m.Buffers(t.Buffer()); s = [int(x) for x in t.ShapeAsNumpy()] if t.ShapeLength() else []
        assert len(s) <= 4, s
        if b.Offset() > 1: const[i] = raw[b.Offset():b.Offset() + b.Size()].view(dtypes[t.Type()]).reshape(s)
        elif b.DataLength(): const[i] = b.DataAsNumpy().view(dtypes[t.Type()]).reshape(s)
        tensors.append(s)
    alias, ops, strips = {}, [], {}
    root = lambda i: root(alias[i]) if i in alias else i
    four = lambda s: [1] * (4 - len(s)) + list(s)
    axis = lambda a, s: (a % len(s)) + 4 - len(s)

    def put(kind, i, o, *par): ops.append((KINDS.index(kind), [*i, -1, -1, -1][:3], o, [*map(int, par), *[0] * 8][:8]))
    for k in range(G.OperatorsLength()):
        o = G.Operators(k); q = m.OperatorCodes(o.OpcodeIndex()); n = op_names[max(q.BuiltinCode(), q.DeprecatedBuiltinCode())]
        i, r = [int(x) for x in o.InputsAsNumpy() if x >= 0], [int(x) for x in o.OutputsAsNumpy()]
        def opt(c):
            x = c(); x.Init(o.BuiltinOptions().Bytes, o.BuiltinOptions().Pos); return x
        if n in ("RESHAPE", "CAST"): alias[r[0]] = i[0]
        elif n == "FULLY_CONNECTED": strips[i[1]] = const[i[1]]; put("FULL", i, r[0])
        elif n == "CONV_2D":
            c = opt(sg.Conv2DOptions); w = const[i[1]]; assert (c.StrideW(), c.StrideH()) == (14, 14) == w.shape[1:3]
            strips[i[1]] = w.reshape(len(w), -1); put("PATCH", i, r[0])
        elif n == "BATCH_MATMUL": c = opt(sg.BatchMatMulOptions); put("MATCH", i, r[0], c.AdjX(), c.AdjY())
        elif n == "GELU": assert opt(sg.GeluOptions).Approximate(); put(n, i, r[0])
        elif n == "SUB" and opt(sg.SubOptions).FusedActivationFunction() == 1: put("SUBRELU", i, r[0])
        elif n in TWO or n in ONE: put(n, i, r[0])
        elif n == "SELECT": put(n, i, r[0])
        elif n == "MEAN":
            a = [int(x) % len(tensors[i[0]]) for x in const[i[1]].ravel()]; assert a == [len(tensors[i[0]]) - 1], (a, tensors[i[0]])
            put(n, i[:1], r[0])
        elif n == "TRANSPOSE":
            p = [int(x) for x in const[i[1]].ravel()]; e = 4 - len(p); put(n, i[:1], r[0], *range(e), *[x + e for x in p])
        elif n == "SLICE": put(n, i[:1], r[0], *[0] * (4 - len(tensors[i[0]])), *const[i[1]].ravel())
        elif n == "SPLIT":
            a, at = axis(int(const[i[0]].ravel()[0]), tensors[i[1]]), 0
            for x in r: b = [0] * 4; b[a] = at; put("SLICE", [i[1]], x, *b); at += four(tensors[x])[a]
        elif n in ("CONCATENATION", "PACK"):
            c = opt(sg.ConcatenationOptions if n == "CONCATENATION" else sg.PackOptions); a, at = axis(c.Axis(), tensors[r[0]]), 0
            for x in i:
                s = tensors[x]
                if n == "PACK": s = list(s); s.insert(a - 4 + len(tensors[r[0]]), 1)
                b = [0] * 4; b[a] = at; put("PLACE", [x], r[0], *b, *four(s)); at += four(s)[a]
        else: raise SystemExit(n)
    # where each result lies: a place is used again when nobody reads what is in it any more
    sig = next(m.SignatureDefs(s) for s in range(m.SignatureDefsLength()) if m.SignatureDefs(s).SubgraphIndex() == which)
    find = lambda f, n, w: next(f(x).TensorIndex() for x in range(n) if f(x).Name().decode() == w)
    I, O = [find(sig.Inputs, sig.InputsLength(), w) for w in ins], [find(sig.Outputs, sig.OutputsLength(), w) for w in outs]
    last = {}
    for k, (_, i, o, _) in enumerate(ops):
        for x in (*i, o):
            if x >= 0: last[root(x)] = k
    for x in O: last[root(x)] = len(ops)
    size = lambda s: (int(np.prod(s)) * 4 + 127) // 64 * 64
    place, live, top = {}, [], 0

    def lay(x, k):
        nonlocal top
        live[:] = [l for l in live if last[l[2]] >= k]; live.sort(); at, n = 0, size(tensors[x])
        for a, b, _ in live:
            if a - at >= n: break
            at = max(at, b)
        place[x] = at; live.append((at, at + n, x)); top = max(top, at + n)
    for x in I: lay(root(x), 0)
    for k, (_, i, o, _) in enumerate(ops):
        if root(o) not in place: lay(root(o), k)
    os.makedirs(HERE + "/found", exist_ok=True)
    with open(f"{HERE}/found/{name}.net", "wb") as f:
        head = np.array([len(tensors), len(ops), top, *I, *[-1] * (4 - len(I)), *O, *[-1] * (4 - len(O)), 0], np.int64)
        table = np.zeros((len(tensors), 6), np.int64); f.seek(head.nbytes + table.nbytes + len(ops) * 56); used = {root(x) for _, i, o, _ in ops for x in (*i, o) if x >= 0}
        for x, s in enumerate(tensors):
            r = root(x); table[x, :4] = four(s)
            if r in place: table[x, 4:] = 0, place[r]; continue
            if x != r or x not in used: table[x, 4] = -1; continue
            f.write(b"\0" * (-f.tell() % 64)); table[x, 5] = f.tell()
            if x in strips:
                w = strips[x]; table[x, 4] = 2; full = np.zeros(((len(w) + 31) // 32 * 32, w.shape[1]), np.float16); full[:len(w)] = w
                assert np.isfinite(full).all()
                f.write(full.reshape(-1, 32, w.shape[1]).transpose(0, 2, 1).tobytes())
            else: table[x, 4] = 1; f.write(np.asarray(const[x], np.float32).tobytes())
        for x in range(len(tensors)):  # a constant under another shape
            r = root(x)
            if table[x, 4] == -1 and x != r and r in used and table[r, 4] == 1: table[x, 4:] = table[r, 4:]
        f.write(b"\0" * 64); f.seek(0); f.write(head.tobytes()); f.write(table.tobytes())
        for kind, i, o, p in ops: f.write(np.array([kind, *i, o, *p, 0], np.int32).tobytes())
    print(name, len(ops), "steps", top // 1000000, "MB while it runs", os.path.getsize(f"{HERE}/found/{name}.net") // 1000000, "MB")


for n, a in NETS.items(): bake(n, *a)
