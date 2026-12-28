package fitter

// Everything a good fit wants is a sum of squares: each thing that is wrong is one number, and one row says how that number changes with
// each of the 253 + 383 + 15 numbers of a photo. Rows are all the solver needs.

import "base:intrinsics"
import "core:math/linalg"
import "core:simd"

Rows :: struct {
	m:     ^Model,
	o:     ^Posed,
	bent:  [4][3]M3, // how the turn of each joint changes with its three numbers
	axis:  [4][3]V3, // and around which axis in the room that is
	wrong: [dynamic]f32,
	by:    [dynamic][WIDE]f32,
	sum:   f64, // of the squares
	only:  bool, // only the sum
}
// Which way a point would have to go.
Pull :: struct {
	at: i32,
	g:  V3,
}

F8 :: #simd[8]f32

dot :: proc(a, b: []f32) -> f32 {
	s: F8
	n := len(a) / 8 * 8
	for i := 0; i < n; i += 8 do s += intrinsics.unaligned_load((^F8)(&a[i])) * intrinsics.unaligned_load((^F8)(&b[i]))
	t := simd.reduce_add_ordered(s)
	for i in n ..< len(a) do t += a[i] * b[i]
	return t
}
@(private)
add :: proc(to, a: []f32, by: f32) {
	b := F8(by)
	n := len(a) / 8 * 8
	for i := 0; i < n; i += 8 {
		p := (^F8)(&to[i])
		intrinsics.unaligned_store(p, intrinsics.unaligned_load(p) + intrinsics.unaligned_load((^F8)(&a[i])) * b)
	}
	for i in n ..< len(a) do to[i] += a[i] * by
}

@(private)
cross_with :: proc(a: V3) -> M3 {return M3{0, -a.z, a.y, a.z, 0, -a.x, -a.y, a.x, 0}}

rows_for :: proc(m: ^Model, o: ^Posed, p: ^Photo, only: bool) -> (s: Rows) {
	s.m, s.o, s.only = m, o, only
	if only do return
	s.wrong, s.by = make([dynamic]f32, 0, 1800, context.temp_allocator), make([dynamic][WIDE]f32, 0, 1800, context.temp_allocator)
	for j in 0 ..< 4 {
		a := p.turn[j]
		w := linalg.length(a)
		J := M3(1)
		if w > 1e-4 {
			K := cross_with(a / w)
			J += K * M3((1 - linalg.cos(w)) / w) + K * K * M3((w - linalg.sin(w)) / w)
		}
		for i in 0 ..< 3 {
			e: V3
			e[i] = 1
			s.bent[j][i] = cross_with(J * e) * o.local[j]
			s.axis[j][i] = HANGS_ON[j] < 0 ? J * e : o.up[HANGS_ON[j]] * (J * e)
		}
	}
	return
}

// One thing that is wrong, and where the points it hangs on would have to go to make it bigger.
wrong :: proc(s: ^Rows, r: f32, pulls: ..Pull) {
	s.sum += f64(r) * f64(r)
	if s.only do return
	append(&s.wrong, r)
	append(&s.by, [WIDE]f32{})
	row := &s.by[len(s.by) - 1]
	m, o := s.m, s.o
	bones: [4]V3
	twist: [4]V3
	bend: [36]f32
	for p in pulls {
		i, g := int(p.at), p.g
		if g == 0 do continue
		w := m.share[i]
		b := linalg.transpose(o.own[i]) * g
		for k in 0 ..< 3 {
			add(row[:POSE], m.basis[i][k][:], b[k])
			add(bend[:], m.bend[i][k][:], b[k])
		}
		neck, head := linalg.transpose(o.up[0]) * g, linalg.transpose(o.up[1]) * g
		bones[0] += g - neck
		bones[1] += (neck - head) * (1 - w[0])
		for j in 2 ..< 4 do if w[j] != 0 do bones[j] += (head - linalg.transpose(o.up[j]) * g) * w[j]
		row[POSE + 12] += g.x; row[POSE + 13] += g.y; row[POSE + 14] += g.z
		for d in 0 ..< 4 do if w[d] != 0 {
			x := o.up[d] * (o.rest[i] - o.bone[d]) + o.at[d]
			for j := d; j >= 0; j = HANGS_ON[j] do twist[j] += linalg.cross(x - o.at[j], g) * w[d]
		}
	}
	for j in 0 ..< 4 {
		for k in 0 ..< 3 do add(row[:OWN], m.joints[j][k][:], bones[j][k])
		for i in 0 ..< 3 {
			t := linalg.dot(s.axis[j][i], twist[j])
			for r in 0 ..< 3 do for c in 0 ..< 3 do t += bend[j * 9 + r * 3 + c] * s.bent[j][i][r, c]
			row[POSE + j * 3 + i] = t
		}
	}
}

// The same for something that hangs on one number only.
wrong_number :: proc(s: ^Rows, r, by: f32, at: int) {
	s.sum += f64(r) * f64(r)
	if s.only do return
	append(&s.wrong, r)
	append(&s.by, [WIDE]f32{})
	s.by[len(s.by) - 1][at] = by
}
