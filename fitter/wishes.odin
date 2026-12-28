package fitter

// What makes a fit good. The marks have to be met. Beside that a head should be a likely one, lips that nearly touch should touch, lids
// lie on the eyes, and lips and cheeks stay out of the teeth and the tongue.

import "core:math"
import "core:math/linalg"

Wish :: enum {
	Marks,
	Likely_Head,
	Likely_Face,
	Likely_Pose,
	Lips,
	Lids_Touch,
	Lids_Clear,
	Lower_Teeth,
	Upper_Teeth,
	Tongue_Tip,
	Tongue_Middle,
	Tongue_Back,
}
MARKS :: 2.0
LIKELY_HEAD :: 1e-3 // a hundred times as much for the teeth, which a photo hardly shows
LIKELY_FACE :: 5e-2
LIKELY_POSE :: 1e-1
LIPS :: 1e-3
LIP_GAP :: 0.0015 // lips closer than this belong together
LIDS :: 1e5
HULLS := [5]f32{1e8, 1e8, 1e5, 1e5, 1e5}
OFF_THE_HULL :: 0.002
TEETH :: 173 // the numbers of the head from here on are teeth

likely_head :: proc(i: int) -> f32 {return LIKELY_HEAD * (i < TEETH ? 1 : 100) / HEAD}

// Everything that is wrong with the head in one photo, except how likely the head itself is: that counts once for all photos.
// part: how much one photo counts, seen: how many marks all photos have together.
judge :: proc(s: ^Rows, p: ^Photo, part: f32, seen: int, tell: ^[Wish]f64 = nil) {
	m, x := s.m, s.o.x
	last := s.sum
	told :: proc(s: ^Rows, tell: ^[Wish]f64, w: Wish, last: ^f64) {
		if tell != nil do tell[w] += s.sum - last^
		last^ = s.sum
	}
	for at, i in m.marks do if p.trust[i] > 0 {
		v := x[at]
		w := math.sqrt(MARKS * p.trust[i] / f32(2 * seen))
		z := v.z != 0 ? 1 / v.z : 0
		dx, dy := v.x * z * p.focal.x + p.mid.x - p.marks[i].x, v.y * z * p.focal.y + p.mid.y - p.marks[i].y
		fx, fy := p.focal.x * z * w, p.focal.y * z * w
		wrong(s, dx * w, {at, {fx, 0, -fx * v.x * z}})
		wrong(s, dy * w, {at, {0, fy, -fy * v.y * z}})
	}
	told(s, tell, .Marks, &last)
	f := math.sqrt(LIKELY_FACE / DOES * part)
	for v, i in p.does do wrong_number(s, v * f, f, OWN + i)
	told(s, tell, .Likely_Face, &last)
	f = math.sqrt(LIKELY_POSE / 3 * part)
	for v, i in p.turn[1] do wrong_number(s, v * f, f, POSE + 3 + i)
	told(s, tell, .Likely_Pose, &last)
	lips(s, part)
	told(s, tell, .Lips, &last)
	lids(s, m.touch, -0.0002, math.sqrt(LIDS * part / f32(2 * len(m.touch[0]))), false)
	told(s, tell, .Lids_Touch, &last)
	lids(s, m.clear, 0.001, math.sqrt(LIDS * part / f32(2 * len(m.clear[0]))), true)
	told(s, tell, .Lids_Clear, &last)
	for &h, i in m.hulls {
		stay_out(s, &h, math.sqrt(HULLS[i] * part / f32(len(h.ask))))
		told(s, tell, Wish(int(Wish.Lower_Teeth) + i), &last)
	}
}

@(private)
unit :: proc(a: V3) -> (V3, f32) {
	l := linalg.length(a)
	return l > 1e-12 ? a / l : {}, l
}

// How the direction a face looks in changes with its corners: g pulls at the direction, what comes out pulls at the corners.
@(private)
tilt :: proc(a, b, c, g: V3) -> (n, pa, pb, pc: V3) {
	e, f := b - a, c - a
	l: f32
	n, l = unit(linalg.cross(e, f))
	if l < 1e-14 do return
	d := (g - n * linalg.dot(g, n)) / l
	pb, pc = linalg.cross(f, d), linalg.cross(d, e)
	pa = -pb - pc
	return
}

// The way lips stand to each other: in each of 19 columns the foremost place of one lip is held against the nearest place of the other.
@(private)
lips :: proc(s: ^Rows, part: f32) {
	m, x := s.m, s.o.x
	for side in 0 ..< 2 {
		mine, other := side == 0 ? m.upper : m.lower, side == 0 ? m.lower : m.upper
		for c in 0 ..< 19 {
			peak, close: i32
			best := max(f32)
			for r in 0 ..< 5 do for q in other do for o in q {
				d := x[mine[r][c]] - x[o]
				if l := linalg.dot(d, d); l < best do best, peak, close = l, mine[r][c], o
			}
			way := x[peak] - x[close]
			sum: V3
			for t in m.lips do for k in 0 ..< 3 do if t[k] == close {
				a, b, e := x[t[k]], x[t[(k + 1) % 3]], x[t[(k + 2) % 3]]
				n, _ := unit(linalg.cross(b - a, e - a))
				u, _ := unit(b - a)
				v, _ := unit(e - a)
				sum += n * math.acos(clamp(linalg.dot(u, v), -1, 1))
			}
			n, l := unit(sum)
			d := linalg.dot(way, n)
			full := math.sqrt(2 * LIPS * part / 38)
			h := clamp(d / LIP_GAP, 0, 1) * math.PI / 2
			if h <= 0 do continue
			r := full * math.sin(h)
			by := d < LIP_GAP ? full * math.cos(h) * math.PI / 2 / LIP_GAP : 0
			pulls := make([dynamic]Pull, 0, 32, context.temp_allocator)
			if !s.only && by != 0 {
				append(&pulls, Pull{peak, n * by}, Pull{close, -n * by})
				g := (way - n * d) / l * by
				for t in m.lips do for k in 0 ..< 3 do if t[k] == close {
					ib, ie := t[(k + 1) % 3], t[(k + 2) % 3]
					a, b, e := x[close], x[ib], x[ie]
					u, lu := unit(b - a)
					v, lv := unit(e - a)
					co := clamp(linalg.dot(u, v), -1, 1)
					si := max(math.sqrt(1 - co * co), 1e-6)
					f, pa, pb, pe := tilt(a, b, e, g * math.acos(co))
					w := linalg.dot(f, g)
					qb, qe := (u * co - v) / (si * lu) * w, (v * co - u) / (si * lv) * w
					append(&pulls, Pull{close, pa - qb - qe}, Pull{ib, pb + qb}, Pull{ie, pe + qe})
				}
			}
			wrong(s, r, ..pulls[:])
		}
	}
}

// An eye is a ball with a smaller bulge in front. How far points are from it, against how far they should be.
@(private)
lids :: proc(s: ^Rows, which: [2][]i32, off, w: f32, only_inside: bool) {
	x := s.o.x
	for e, side in s.m.eye {
		a, b := x[e[0]], x[e[1]]
		mid := (a + b) / 2
		across, d := unit(a - b)
		round := d / 2
		front, reach := unit(x[e[2]] - mid)
		rim, rl := unit(x[e[3]] - mid)
		bulge := reach - round
		co_rim := clamp(linalg.dot(front, rim), -1, 1)
		rim_at := math.acos(co_rim)
		for i in which[side] {
			u, l := unit(x[i] - mid)
			r := off + round - l
			gu, gf, gr: V3 = -u, 0, 0
			by_round: f32 = 1
			if co := clamp(linalg.dot(u, front), -1, 1); co > co_rim && rim_at > 0 {
				at := math.acos(co)
				h := (1 + math.cos(math.PI * at / rim_at)) / 2
				r += h * bulge
				by_round = 1 - h
				gf = front * h
				k := math.sin(math.PI * at / rim_at) * math.PI / (2 * rim_at) * bulge
				if si := math.sin(at); si > 1e-5 {
					gu += (front - u * co) * (k / (si * l))
					gf += (u - front * co) * (k / (si * reach))
				}
				if si := math.sin(rim_at); si > 1e-5 {
					k *= at / rim_at
					gr -= (front - rim * co_rim) * (k / (si * rl))
					gf -= (rim - front * co_rim) * (k / (si * reach))
				}
			}
			if only_inside && r <= 0 do continue
			c := -(gu + gf + gr) / 2
			q := across * (by_round / 2)
			wrong(s, r * w, {i, gu * w}, {e[0], (c + q) * w}, {e[1], (c - q) * w}, {e[2], gf * w}, {e[3], gr * w})
		}
	}
}

@(private)
stay_out :: proc(s: ^Rows, h: ^Hull, w: f32) {
	x := s.o.x
	Side :: struct {
		n:    V3,
		far:  f32,
		at:   i32,
		face: int,
		sign: f32,
	}
	sides := make([dynamic]Side, 0, len(h.faces), context.temp_allocator)
	mid: V3
	for i in h.on do mid += x[i]
	mid /= f32(len(h.on))
	for t, face in h.faces {
		e, _ := unit(x[t[1]] - x[t[0]])
		f, _ := unit(x[t[2]] - x[t[0]])
		n, l := unit(linalg.cross(e, f))
		if l <= 1.2e-7 do continue
		o := Side{face = face, sign = linalg.dot(n, x[t[0]] - mid) < 0 ? -1 : 1, far = min(f32)}
		o.n = n * o.sign
		for i in h.on do if v := linalg.dot(o.n, x[i]); v > o.far do o.far, o.at = v, i
		append(&sides, o)
	}
	for q in h.ask {
		far, best := min(f32), 0
		for o, k in sides {
			if v := linalg.dot(o.n, x[q]) - o.far; v > far do far, best = v, k
			if far >= OFF_THE_HULL do break // outside already
		}
		if len(sides) == 0 || far >= OFF_THE_HULL do continue
		o := sides[best]
		t := h.faces[o.face]
		_, pa, pb, pc := tilt(x[t[0]], x[t[1]], x[t[2]], (x[q] - x[o.at]) * (o.sign * w))
		wrong(s, (far - OFF_THE_HULL) * w, {q, o.n * w}, {o.at, -o.n * w}, {t[0], pa}, {t[1], pb}, {t[2], pc})
	}
}
