package fitter

// Runs a network that bake_nets.py wrote: a list of plain steps, one after the other, on tables of numbers. Nearly all the time goes into
// multiplying tables, so that part is written for the widest numbers the processor has. The rest only has to be right.

import "base:intrinsics"
import "core:math"
import "core:mem"
import "core:mem/virtual"
import "core:simd"
import "core:simd/x86"
import "core:slice"
import "core:sys/info"

// The same order as KINDS in bake_nets.py.
Kind :: enum i32 {
	Full,
	Match,
	Softmax,
	Gelu,
	Mean,
	Transpose,
	Slice,
	Place,
	Patch,
	Add,
	Sub,
	Sub_Relu,
	Mul,
	Div,
	Minimum,
	Maximum,
	Less,
	Less_Equal,
	Greater_Equal,
	Select,
	Rsqrt,
	Abs,
	Sign,
	Exp,
	Log,
	Relu,
	Neg,
	Square,
	Sin,
	Cos,
}
Table :: struct {
	n:     [4]int,
	where_: int, // 0 worked out on the way, 1 fixed, 2 fixed and in strips of half numbers
	at:    int,
}
Step :: struct {
	kind: Kind,
	from: [3]i32,
	to:   i32,
	with: [8]i32,
	_:    i32,
}
Net :: struct {
	file:   []byte,
	room:   []byte,
	tables: []Table,
	steps:  []Step,
	ins:    [4]int,
	outs:   [4]int,
}
F16 :: #simd[16]f32
STRIP :: 32
DEEP :: 256 // how many rows of a strip are worked on at once, so that they stay close to the processor

// Opens a network. Its tables stay in the file and are only looked at.
open :: proc(path: string) -> (net: ^Net, ok: bool) {
	file, err := virtual.map_file(path, {.Read})
	if err != nil do return nil, false
	net = new(Net)
	net.file = file
	h := slice.reinterpret([]int, file[:12 * 8])
	net.tables = slice.reinterpret([]Table, file[12 * 8:][:h[0] * size_of(Table)])
	net.steps = slice.reinterpret([]Step, file[12 * 8 + h[0] * size_of(Table):][:h[1] * size_of(Step)])
	room, bad := mem.alloc_bytes_non_zeroed(h[2] + 64, 64)
	if bad != nil do return nil, false
	net.room = room
	copy(net.ins[:], h[3:7]); copy(net.outs[:], h[7:11])
	return net, true
}
// The numbers of a table, to be filled in or read.
table :: proc(net: ^Net, i: int) -> []f32 {
	t := net.tables[i]
	return slice.from_ptr((^f32)(raw_data(t.where_ == 0 ? net.room : net.file)[t.at:]), t.n[0] * t.n[1] * t.n[2] * t.n[3])
}

run :: proc(net: ^Net) {
	for &s in net.steps do step(net, &s)
}

// ---- multiplying

// One strip of outputs, for a few rows at once: to += rows x strip. `deep` numbers of each row are used.
@(private)
Strip :: #type proc(rows: [^]f32, along: int, strip: [^]f32, deep: int, to: [^]f32, far: int, many: int)

@(private)
strip_of :: #force_inline proc($ROWS, $LANES: int, rows: [^]f32, along: int, strip: [^]f32, deep: int, to: [^]f32, far: int) {
	sum: [ROWS][LANES]F16
	#unroll for r in 0 ..< ROWS {
		#unroll for l in 0 ..< LANES do sum[r][l] = intrinsics.unaligned_load((^F16)(to[r * far + l * 16:]))
	}
	for i in 0 ..< deep {
		w: [LANES]F16
		#unroll for l in 0 ..< LANES do w[l] = intrinsics.unaligned_load((^F16)(strip[i * STRIP + l * 16:]))
		#unroll for r in 0 ..< ROWS {
			x := F16(rows[r * along + i])
			#unroll for l in 0 ..< LANES do sum[r][l] = intrinsics.fused_mul_add(x, w[l], sum[r][l])
		}
	}
	#unroll for r in 0 ..< ROWS {
		#unroll for l in 0 ..< LANES do intrinsics.unaligned_store((^F16)(to[r * far + l * 16:]), sum[r][l])
	}
}

@(private, enable_target_feature = "avx512f,avx512bw,avx512dq,avx512vl,avx2,fma")
strip_wide :: proc(rows: [^]f32, along: int, strip: [^]f32, deep: int, to: [^]f32, far: int, many: int) {
	r := 0
	for ; r + 12 <= many; r += 12 do strip_of(12, 2, rows[r * along:], along, strip, deep, to[r * far:], far)
	for ; r + 4 <= many; r += 4 do strip_of(4, 2, rows[r * along:], along, strip, deep, to[r * far:], far)
	for ; r < many; r += 1 do strip_of(1, 2, rows[r * along:], along, strip, deep, to[r * far:], far)
}
@(private, enable_target_feature = "avx2,fma")
strip_small :: proc(rows: [^]f32, along: int, strip: [^]f32, deep: int, to: [^]f32, far: int, many: int) {
	for half in 0 ..< 2 {
		r := 0
		for ; r + 6 <= many; r += 6 do strip_of(6, 1, rows[r * along:], along, strip[half * 16:], deep, to[r * far + half * 16:], far)
		for ; r < many; r += 1 do strip_of(1, 1, rows[r * along:], along, strip[half * 16:], deep, to[r * far + half * 16:], far)
	}
}
@(private)
strip_now: Strip

@(private, enable_target_feature = "avx2,f16c")
whole_numbers :: proc(from: [^]f16, to: [^]f32, n: int) {
	for i := 0; i < n; i += 8 do intrinsics.unaligned_store((^F8)(to[i:]), x86._mm256_cvtph_ps(intrinsics.unaligned_load((^x86.__m128i)(from[i:]))))
}

// A table times another, rows x deep times deep x wide. The second comes in strips of half numbers, or is cut into strips here.
@(private)
Product :: struct {
	a:                []f32,
	strips:           [^]f16,
	b:                [^]f32,
	flat:             bool, // b lies deep x wide, else wide x deep
	plus:             []f32,
	to:               []f32,
	rows, deep, wide: int,
	cut:              int, // rows in one piece
}
@(private)
ROWS_CUT :: 348

@(private)
piece_of :: proc(p: ^Product, i: int) {
	strips := (p.wide + STRIP - 1) / STRIP
	cuts := (p.rows + p.cut - 1) / p.cut
	pages := i / (strips * cuts)
	strip, cut := i % (strips * cuts) / cuts, i % cuts
	from := cut * p.cut
	many := min(p.cut, p.rows - from)
	n := min(STRIP, p.wide - strip * STRIP)
	a := raw_data(p.a)[(pages * p.rows + from) * p.deep:]
	to := raw_data(p.to)[(pages * p.rows + from) * p.wide + strip * STRIP:]
	buffer: [DEEP * STRIP]f32 = ---
	extra: [ROWS_CUT * STRIP]f32 = ---
	out, far := to, p.wide
	if n < STRIP do out, far = raw_data(extra[:]), STRIP
	for r in 0 ..< many {
		row := out[r * far:][:STRIP]
		slice.zero(row)
		if len(p.plus) > 0 do copy(row, p.plus[strip * STRIP:][:n])
	}
	for d := 0; d < p.deep; d += DEEP {
		deep := min(DEEP, p.deep - d)
		if p.strips != nil {
			whole_numbers(p.strips[(strip * p.deep + d) * STRIP:], raw_data(buffer[:]), deep * STRIP)
		} else {
			b := p.b[pages * p.deep * p.wide:]
			if p.flat {
				for k in 0 ..< deep {
					row := buffer[k * STRIP:][:STRIP]
					copy(row, b[(d + k) * p.wide + strip * STRIP:][:n])
					if n < STRIP do slice.zero(row[n:])
				}
			} else {
				if n < STRIP do slice.zero(buffer[:deep * STRIP])
				for j in 0 ..< n {
					line := b[(strip * STRIP + j) * p.deep + d:]
					for k in 0 ..< deep do buffer[k * STRIP + j] = line[k]
				}
			}
		}
		strip_now(a[d:], p.deep, raw_data(buffer[:]), deep, out, far, many)
	}
	if n < STRIP do for r in 0 ..< many do copy(to[r * p.wide:][:n], extra[r * STRIP:][:n])
}

@(private)
multiply :: proc(p: Product, pages := 1) {
	p := p
	if strip_now == nil {
		f := info.cpu_features()
		strip_now = .avx512f in f && .avx512bw in f && .avx512dq in f && .avx512vl in f ? strip_wide : strip_small
	}
	p.cut = p.rows > ROWS_CUT ? ROWS_CUT : p.rows
	share_out(&p, pages * ((p.wide + STRIP - 1) / STRIP) * ((p.rows + p.cut - 1) / p.cut), piece_of)
}

// ---- everything else

@(private)
Lines :: struct {
	kind:    Kind,
	n:       [4]int,
	a, b, c: [^]f32,
	to:      [^]f32,
	A, B, C: [4]int, // how far to go for the next one, along each side
}
// How far to go in a table for the next number along each side, 0 where it is only one thick.
@(private)
gaps :: proc(n: [4]int) -> (g: [4]int) {
	s := 1
	#reverse for x, i in n {g[i] = x == 1 ? 0 : s; s *= x}
	return
}

@(private)
exp8 :: #force_inline proc(x: F8) -> F8 {
	v := intrinsics.simd_clamp(x, F8(-87.3), F8(88.3))
	k := intrinsics.simd_nearest(v * F8(1.44269504088896341))
	r := v - k * F8(0.693359375) - k * F8(-2.12194440e-4)
	p := F8(1.9875691500e-4)
	p = p * r + F8(1.3981999507e-3)
	p = p * r + F8(8.3334519073e-3)
	p = p * r + F8(4.1665795894e-2)
	p = p * r + F8(1.6666665459e-1)
	p = p * r + F8(5.0000001201e-1)
	p = p * r * r + r + F8(1)
	return p * transmute(F8)(simd.shl((#simd[8]i32)(k) + (#simd[8]i32)(127), (#simd[8]u32)(23)))
}

@(private, enable_target_feature = "avx2,fma")
line_of :: proc(s: ^Lines, line: int) {
	at := [3]int{line / (s.n[1] * s.n[2]), line / s.n[2] % s.n[1], line % s.n[2]}
	n := s.n[3]
	a, b, c := s.a, s.b, s.c
	for k in 0 ..< 3 {
		a = a[at[k] * s.A[k]:]
		if b != nil do b = b[at[k] * s.B[k]:]
		if c != nil do c = c[at[k] * s.C[k]:]
	}
	to := s.to[line * n:]
	da, db, dc := s.A[3], s.B[3], s.C[3]
	fast :: #force_inline proc($K: Kind, a, b, to: [^]f32, da, db, n: int) {
		x, y := F8(a[0]), F8(b[0])
		i := 0
		for ; i + 8 <= n; i += 8 {
			if da != 0 do x = intrinsics.unaligned_load((^F8)(a[i:]))
			if db != 0 do y = intrinsics.unaligned_load((^F8)(b[i:]))
			when K == .Add do z := x + y
			when K == .Sub do z := x - y
			when K == .Mul do z := x * y
			intrinsics.unaligned_store((^F8)(to[i:]), z)
		}
		for ; i < n; i += 1 {
			when K == .Add do to[i] = a[i * da] + b[i * db]
			when K == .Sub do to[i] = a[i * da] - b[i * db]
			when K == .Mul do to[i] = a[i * da] * b[i * db]
		}
	}
	switch s.kind {
	case .Add: fast(.Add, a, b, to, da, db, n)
	case .Sub: fast(.Sub, a, b, to, da, db, n)
	case .Mul: fast(.Mul, a, b, to, da, db, n)
	case .Sub_Relu: for i in 0 ..< n do to[i] = max(a[i * da] - b[i * db], 0)
	case .Div: for i in 0 ..< n do to[i] = a[i * da] / b[i * db]
	case .Minimum: for i in 0 ..< n do to[i] = min(a[i * da], b[i * db])
	case .Maximum: for i in 0 ..< n do to[i] = max(a[i * da], b[i * db])
	case .Less: for i in 0 ..< n do to[i] = a[i * da] < b[i * db] ? 1 : 0
	case .Less_Equal: for i in 0 ..< n do to[i] = a[i * da] <= b[i * db] ? 1 : 0
	case .Greater_Equal: for i in 0 ..< n do to[i] = a[i * da] >= b[i * db] ? 1 : 0
	case .Select: for i in 0 ..< n do to[i] = a[i * da] != 0 ? b[i * db] : c[i * dc]
	case .Transpose: for i in 0 ..< n do to[i] = a[i * da]
	case .Rsqrt: for i in 0 ..< n do to[i] = 1 / math.sqrt(a[i])
	case .Abs: for i in 0 ..< n do to[i] = abs(a[i])
	case .Sign: for i in 0 ..< n do to[i] = a[i] > 0 ? 1 : a[i] < 0 ? -1 : 0
	case .Exp: for i in 0 ..< n do to[i] = math.exp(a[i])
	case .Log: for i in 0 ..< n do to[i] = math.ln(a[i])
	case .Relu: for i in 0 ..< n do to[i] = max(a[i], 0)
	case .Neg: for i in 0 ..< n do to[i] = -a[i]
	case .Square: for i in 0 ..< n do to[i] = a[i] * a[i]
	case .Sin: for i in 0 ..< n do to[i] = math.sin(a[i])
	case .Cos: for i in 0 ..< n do to[i] = math.cos(a[i])
	case .Gelu:
		eight :: #force_inline proc(x: F8) -> F8 {return x / (F8(1) + exp8(F8(-2 * 0.7978845608) * (x + F8(0.044715) * x * x * x)))}
		i := 0
		for ; i + 8 <= n; i += 8 do intrinsics.unaligned_store((^F8)(to[i:]), eight(intrinsics.unaligned_load((^F8)(a[i:]))))
		for ; i < n; i += 1 do to[i] = intrinsics.simd_extract(eight(F8(a[i])), 0)
	case .Softmax:
		top := min(f32)
		for x in a[:n] do top = max(top, x)
		sum: f32
		i := 0
		total: F8
		for ; i + 8 <= n; i += 8 {
			y := exp8(intrinsics.unaligned_load((^F8)(a[i:])) - F8(top))
			total += y
			intrinsics.unaligned_store((^F8)(to[i:]), y)
		}
		sum = simd.reduce_add_ordered(total)
		for ; i < n; i += 1 {to[i] = math.exp(a[i] - top); sum += to[i]}
		f := 1 / sum
		for &x in to[:n] do x *= f
	case .Mean: // here a line is as long as what comes in, and gives one number
		total: F8
		i := 0
		for ; i + 8 <= n; i += 8 do total += intrinsics.unaligned_load((^F8)(a[i:]))
		sum := simd.reduce_add_ordered(total)
		for ; i < n; i += 1 do sum += a[i]
		s.to[line] = sum / f32(n)
	case .Full, .Match, .Slice, .Place, .Patch:
	}
}

@(private)
Batch :: struct {
	lines:       ^Lines,
	many, piece: int,
}

@(private)
step :: proc(net: ^Net, s: ^Step) {
	to, n := table(net, int(s.to)), net.tables[s.to].n
	t := net.tables[s.from[0]]
	x := table(net, int(s.from[0]))
	#partial switch s.kind {
	case .Full:
		w := net.tables[s.from[1]]
		p := Product{a = x, strips = ([^]f16)(raw_data(net.file)[w.at:]), to = to, deep = w.n[3], wide = w.n[2]}
		p.rows = len(x) / p.deep
		if s.from[2] >= 0 do p.plus = table(net, int(s.from[2]))
		multiply(p)
		return
	case .Patch:
		w := net.tables[s.from[1]]
		side := w.n[1]
		deep := side * side * w.n[3]
		rows := n[1] * n[2]
		cut := make([]f32, rows * deep, context.temp_allocator)
		line := side * w.n[3]
		for r in 0 ..< rows do for y in 0 ..< side do copy(cut[r * deep + y * line:][:line], x[(r / n[2] * side + y) * t.n[2] * t.n[3] + r % n[2] * line:])
		multiply({a = cut, strips = ([^]f16)(raw_data(net.file)[w.at:]), plus = table(net, int(s.from[2])), to = to, rows = rows, deep = deep, wide = w.n[0]})
		return
	case .Match:
		b := net.tables[s.from[1]]
		y := table(net, int(s.from[1]))
		rows, deep := t.n[2], t.n[3]
		pages := t.n[0] * t.n[1]
		if s.with[0] != 0 {
			rows, deep = deep, rows
			turned := make([]f32, len(x), context.temp_allocator)
			for p in 0 ..< pages do for r in 0 ..< rows do for d in 0 ..< deep do turned[(p * rows + r) * deep + d] = x[(p * deep + d) * rows + r]
			x = turned
		}
		multiply({a = x, b = raw_data(y), flat = s.with[1] == 0, to = to, rows = rows, deep = deep, wide = b.n[s.with[1] == 0 ? 3 : 2]}, pages)
		return
	case .Slice, .Place:
		at := [4]int{int(s.with[0]), int(s.with[1]), int(s.with[2]), int(s.with[3])}
		big, small := t.n, n
		if s.kind == .Place do big, small = n, {int(s.with[4]), int(s.with[5]), int(s.with[6]), int(s.with[7])}
		k := 0
		for i in 0 ..< small[0] do for j in 0 ..< small[1] do for l in 0 ..< small[2] {
			o := (((at[0] + i) * big[1] + at[1] + j) * big[2] + at[2] + l) * big[3] + at[3]
			if s.kind == .Slice do copy(to[k:][:small[3]], x[o:])
			else do copy(to[o:][:small[3]], x[k:])
			k += small[3]
		}
		return
	}
	l := Lines{kind = s.kind, n = n, a = raw_data(x), A = gaps(t.n), to = raw_data(to)}
	if s.from[1] >= 0 do l.b, l.B = raw_data(table(net, int(s.from[1]))), gaps(net.tables[s.from[1]].n)
	if s.from[2] >= 0 do l.c, l.C = raw_data(table(net, int(s.from[2]))), gaps(net.tables[s.from[2]].n)
	if s.kind == .Mean do l.n = t.n
	if s.kind == .Transpose {
		g := l.A
		for k in 0 ..< 4 do l.A[k] = g[s.with[k]]
	}
	lines := l.n[0] * l.n[1] * l.n[2]
	b := Batch{&l, lines, clamp(16384 / max(l.n[3], 1), 1, lines)}
	share_out(&b, (lines + b.piece - 1) / b.piece, proc(b: ^Batch, i: int) {
		for k in i * b.piece ..< min((i + 1) * b.piece, b.many) do line_of(b.lines, k)
	})
}
