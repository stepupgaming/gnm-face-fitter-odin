package fitter

// Finds the numbers. Every step looks how each thing that is wrong changes with each number, and goes straight to where they would all
// be best if that were a straight line. When it turns out worse there, it takes a shorter step.
// One head can be in many photos. What only one photo knows is worked out inside that photo, and the 253 are found from all together.

import "base:intrinsics"
import "core:math"
import "core:slice"

F4 :: #simd[8]f64

Found :: struct {
	steps: int,
	left:  f64, // how much is still wrong
	first: f64,
}

@(private)
Work :: struct {
	m:           ^Model,
	head:        ^[HEAD]f32,
	photo:       ^Photo,
	part:        f32,
	seen:        int,
	only:        bool,
	sum:         f64,
	h, g:        []f64, // what the rows say together: WIDE x WIDE, and WIDE
	// with a certain shortness of step
	damp:        f64,
	low, across: []f64, // the photo's own part split into a triangle, and the way it hangs on the head
	give:        []f64, // what is left for the head: OWN x OWN and OWN
}
LEFT :: WIDE - OWN

@(private)
look :: proc(w: ^Work) {
	defer free_all(context.temp_allocator)
	o := posed(w.m, w.head, w.photo)
	s := rows_for(w.m, &o, w.photo, w.only)
	judge(&s, w.photo, w.part, w.seen)
	w.sum = s.sum
	if w.only do return
	together(s.by[:], s.wrong[:], w.h, w.g)
}

// All rows times all rows, only the part right of the diagonal.
@(private, enable_target_feature = "avx2,fma")
together :: proc(rows: [][WIDE]f32, wrong: []f32, h, g: []f64) {
	slice.zero(h); slice.zero(g)
	for r := 0; r < len(rows); r += 4 {
		n := min(4, len(rows) - r)
		part: [4][WIDE]f64
		for k in 0 ..< n {
			for i := 0; i < WIDE; i += 8 do intrinsics.unaligned_store((^F4)(&part[k][i]), F4(intrinsics.unaligned_load((^F8)(&rows[r + k][i]))))
			e := F4(f64(wrong[r + k]))
			for i := 0; i < WIDE; i += 8 {
				p := (^F4)(&g[i])
				intrinsics.unaligned_store(p, intrinsics.fused_mul_add(e, intrinsics.unaligned_load((^F4)(&part[k][i])), intrinsics.unaligned_load(p)))
			}
		}
		for i in 0 ..< WIDE {
			if part[0][i] == 0 && part[1][i] == 0 && part[2][i] == 0 && part[3][i] == 0 do continue
			a, b, c, d := F4(part[0][i]), F4(part[1][i]), F4(part[2][i]), F4(part[3][i])
			for j := i / 8 * 8; j < WIDE; j += 8 {
				p := (^F4)(&h[i * WIDE + j])
				x := intrinsics.unaligned_load(p)
				x = intrinsics.fused_mul_add(a, intrinsics.unaligned_load((^F4)(&part[0][j])), x)
				x = intrinsics.fused_mul_add(b, intrinsics.unaligned_load((^F4)(&part[1][j])), x)
				x = intrinsics.fused_mul_add(c, intrinsics.unaligned_load((^F4)(&part[2][j])), x)
				x = intrinsics.fused_mul_add(d, intrinsics.unaligned_load((^F4)(&part[3][j])), x)
				intrinsics.unaligned_store(p, x)
			}
		}
	}
}

@(private, enable_target_feature = "avx2,fma")
less :: proc(to, a: []f64, by: f64) {
	b := F4(-by)
	n := len(a) / 8 * 8
	for i := 0; i < n; i += 8 {
		p := (^F4)(raw_data(to)[i:])
		intrinsics.unaligned_store(p, intrinsics.fused_mul_add(b, intrinsics.unaligned_load((^F4)(raw_data(a)[i:])), intrinsics.unaligned_load(p)))
	}
	for i in n ..< len(a) do to[i] -= a[i] * by
}

// Splits a symmetric table into a triangle times itself, working on what lies right of the diagonal. `more` columns to the right of it are taken along.
@(private)
split :: proc(a: []f64, n, wide: int) -> bool {
	for i in 0 ..< n {
		d := a[i * wide + i]
		if !(d > 0) do return false
		d = 1 / math.sqrt(d)
		row := a[i * wide:][i:wide]
		for &x in row do x *= d
		for j in i + 1 ..< n do if f := a[i * wide + j]; f != 0 do less(a[j * wide:][j:wide], a[i * wide:][j:wide], f)
	}
	return true
}
@(private)
back :: proc(a: []f64, n, wide: int, x: []f64) { // the triangle is right of the diagonal, x comes in as the right side
	for i := n - 1; i >= 0; i -= 1 {
		s := x[i]
		for j in i + 1 ..< n do s -= a[i * wide + j] * x[j]
		x[i] = s / a[i * wide + i]
	}
}

FULL :: LEFT + OWN + 1 // the photo's own part, then how it hangs on the head, then the right side

@(private)
reduce :: proc(w: ^Work) {
	a := w.low
	for i in 0 ..< LEFT {
		row := a[i * FULL:][:FULL]
		copy(row[i:LEFT], w.h[(OWN + i) * WIDE:][OWN + i:WIDE])
		for j in 0 ..< OWN do row[LEFT + j] = w.h[j * WIDE + OWN + i]
		row[LEFT + OWN] = -w.g[OWN + i]
		row[i] += w.damp * max(row[i], 1e-9)
		if row[i] <= 0 do row[i] = 1 // an empty column
	}
	ok := split(a, LEFT, FULL)
	slice.zero(w.give)
	if !ok {w.give[0] = math.nan_f64(); return}
	for i in 0 ..< LEFT {
		row := a[i * FULL + LEFT:][:OWN + 1]
		for j in 0 ..< OWN do if row[j] != 0 do less(w.give[j * (OWN + 1):][j:OWN + 1], row[j:], row[j])
	}
}

@(private)
all :: proc(works: []Work, what: proc(_: ^Work)) {
	if len(works) == 1 {what(&works[0]); return}
	Job :: struct {
		works: []Work,
		what:  proc(_: ^Work),
	}
	share_out(&Job{works, what}, len(works), proc(j: ^Job, i: int) {j.what(&j.works[i]); free_all(context.temp_allocator)})
}

// The head that is in all these photos. It starts from what is in head and in the photos, and puts what it finds there.
fit :: proc(head: ^[HEAD]f32, photos: []Photo, most := 100, enough := 1e-5) -> (o: Found) {
	m := Read
	works := make([]Work, len(photos))
	seen := 0
	for p in photos do for t in p.trust do if t > 0 do seen += 1
	for &w, i in works {
		w = {m = m, head = head, photo = &photos[i], part = 1 / f32(len(photos)), seen = seen}
		w.h, w.g = make([]f64, WIDE * WIDE), make([]f64, WIDE)
		w.low, w.give = make([]f64, LEFT * FULL), make([]f64, OWN * (OWN + 1))
	}
	defer {
		for w in works {delete(w.h); delete(w.g); delete(w.low); delete(w.give)}
		delete(works)
	}
	total :: proc(works: []Work, head: ^[HEAD]f32) -> (s: f64) {
		for w in works do s += w.sum
		for x, i in head do s += f64(x * x * likely_head(i))
		return
	}
	all(works, look)
	now := total(works, head)
	o.first, o.left = now, now
	damp := 1e-3
	S, x := make([]f64, OWN * (OWN + 1)), make([]f64, OWN)
	old, was := make([]Photo, len(photos)), head^
	defer {delete(S); delete(x); delete(old)}
	calm := 0
	for o.steps < most {
		o.steps += 1
		for &w in works do w.damp = damp
		all(works, reduce)
		slice.zero(S)
		for w in works do for v, i in w.give do S[i] += v
		for i in 0 ..< OWN {
			row := S[i * (OWN + 1):][:OWN + 1]
			diagonal: f64
			for w in works {
				for j in i ..< OWN do row[j] += w.h[i * WIDE + j]
				row[OWN] -= w.g[i]
				diagonal += w.h[i * WIDE + i]
			}
			if i < HEAD {
				k := f64(likely_head(i))
				row[i] += k
				row[OWN] -= k * f64(head[i])
				diagonal += k
			} else do row[i] = 1
			row[i] += damp * diagonal
		}
		good := split(S, OWN, OWN + 1)
		if good {
			for i in 0 ..< OWN do x[i] = S[i * (OWN + 1) + OWN]
			back(S, OWN, OWN + 1, x)
			was = head^
			copy(old, photos)
			for i in 0 ..< HEAD do head[i] += f32(x[i])
			for &w, k in works {
				y: [LEFT]f64
				for &v, i in y {
					row := w.low[i * FULL + LEFT:][:OWN + 1]
					v = row[OWN]
					for j in 0 ..< OWN do v -= row[j] * x[j]
				}
				back(w.low, LEFT, FULL, y[:])
				p := &photos[k]
				for i in 0 ..< DOES do p.does[i] += f32(y[i])
				for i in 0 ..< 12 do p.turn[i / 3][i % 3] += f32(y[POSE - OWN + i])
				for i in 0 ..< 3 do p.at[i] += f32(y[POSE - OWN + 12 + i])
				w.only = true
			}
			all(works, look)
			for &w in works do w.only = false
			sum := total(works, head)
			good = sum < now
			if good {
				calm = now - sum < enough * now ? calm + 1 : 0
				now = sum
				damp = max(damp * 0.2, 1e-9)
			} else {
				head^ = was
				copy(photos, old)
			}
		}
		if !good {
			damp *= 6
			if damp > 1e6 do break
			continue
		}
		if calm >= 2 do break
		all(works, look)
	}
	o.left = now
	return
}

// How much is wrong with one photo, each wish by itself, and how the sum changes with every number. For tests.
slopes :: proc(head: ^[HEAD]f32, p: ^Photo) -> (tell: [Wish]f64, slope: [651]f32) {
	defer free_all(context.temp_allocator)
	m := Read
	seen := 0
	for t in p.trust do if t > 0 do seen += 1
	o := posed(m, head, p)
	s := rows_for(m, &o, p, false)
	judge(&s, p, 1, seen, &tell)
	for x, i in head {
		tell[.Likely_Head] += f64(x * x * likely_head(i))
		slope[i] = 2 * x * likely_head(i)
	}
	for r, k in s.by do for i in 0 ..< 651 do slope[i] += 2 * s.wrong[k] * r[i < HEAD ? i : i + 3 + (i >= HEAD + DOES ? 1 : 0)]
	return
}
