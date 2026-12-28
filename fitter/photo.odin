package fitter

// From a picture to a head. The network that marks the points wants a square with the face in it, so it is asked a few times: first with
// the whole picture, then with a square around what it found. The other network gives the first guess of the numbers, the pose is set
// right by itself, and then the solver takes over.

import "core:math"
import "core:math/linalg"
import "core:os"
import "core:slice"
import "core:strings"
import "vendor:stb/image"

Picture :: struct {
	wide, high: int,
	dots:       [][3]u8,
}
// A box in a picture: the upper left corner, and how large.
Box :: struct {
	at, size: V2,
}
// What came out of a photo besides its numbers.
Look :: struct {
	sure:  f32, // how sure the network is of its marks, 1 is all. The faces tried so far gave 0.997, noise 0.80, a neck alone 0.94
	first: [HEAD]f32, // the head as the network guesses it
}
Marks, Guess: ^Net
ROOM_AROUND :: 0.2
A_FACE :: 0.97 // less sure than this, and there is no face

// Opens everything that is needed to look at photos. The files come from bake_head.py and bake_nets.py.
ready_to_look :: proc(folder := "found") -> bool {
	name :: proc(folder, file: string) -> string {return strings.concatenate({folder, "/", file}, context.temp_allocator)}
	ready(name(folder, "head.bin")) or_return
	if Marks == nil do Marks = open(name(folder, "marks.net")) or_return
	if Guess == nil do Guess = open(name(folder, "guess.net")) or_return
	return true
}

picture_from :: proc(path: string) -> (p: Picture, ok: bool) {
	data, err := os.read_entire_file(path, context.allocator)
	if err != nil do return
	defer delete(data)
	w, h, n: i32
	dots := image.load_from_memory(raw_data(data), i32(len(data)), &w, &h, &n, 3)
	if dots == nil do return
	defer image.image_free(dots)
	return {int(w), int(h), slice.clone(slice.from_ptr((^[3]u8)(dots), int(w * h)))}, true
}

// The square around a box, with some room.
@(private)
square :: proc(b: Box) -> Box {
	side := max(b.size.x, b.size.y)
	size := V2(side * (1 + ROOM_AROUND))
	return {b.at + b.size / 2 - size / 2, size}
}

@(private)
around :: proc(points: []V2) -> Box {
	low, high := V2(max(f32)), V2(min(f32))
	for p in points do low, high = linalg.min(low, p), linalg.max(high, p)
	return {low, high - low}
}

@(private)
overlap :: proc(a, b: Box) -> f32 {
	c := linalg.max(linalg.min(a.at + a.size, b.at + b.size) - linalg.max(a.at, b.at), V2(0))
	both := c.x * c.y
	return both / (a.size.x * a.size.y + b.size.x * b.size.y - both)
}

// A picture made smaller: every new dot is the mean of what it covers.
@(private)
smaller :: proc(p: Picture, by: f32) -> Picture {
	o := Picture{int(math.round(f32(p.wide) * by)), int(math.round(f32(p.high) * by)), nil}
	o.dots = make([][3]u8, o.wide * o.high, context.temp_allocator)
	Part :: struct {
		from: int,
		much: []f32,
	}
	parts :: proc(n, of: int, by: f32) -> []Part {
		s := make([]Part, n, context.temp_allocator)
		for &x, i in s {
			a, b := f32(i) / by, min(f32(i + 1) / by, f32(of))
			x.from = int(a)
			x.much = make([]f32, max(int(math.ceil(b)) - x.from, 1), context.temp_allocator)
			for &m, k in x.much do m = max(min(b, f32(x.from + k + 1)) - max(a, f32(x.from + k)), 0) / (b - a)
		}
		return s
	}
	Job :: struct {
		from, to: Picture,
		x, y:     []Part,
	}
	share_out(&Job{p, o, parts(o.wide, p.wide, by), parts(o.high, p.high, by)}, o.high, proc(j: ^Job, y: int) {
		for &dot, x in j.to.dots[y * j.to.wide:][:j.to.wide] {
			sum: V3
			for m, k in j.y[y].much {
				row := j.from.dots[min(j.y[y].from + k, j.from.high - 1) * j.from.wide:][:j.from.wide]
				for n, l in j.x[x].much {
					c := row[min(j.x[x].from + l, j.from.wide - 1)]
					sum += V3{f32(c.r), f32(c.g), f32(c.b)} * (m * n)
				}
			}
			for v, c in sum do dot[c] = u8(clamp(v + 0.5, 0, 255))
		}
	})
	return o
}

// Cuts a square out and draws it `side` dots wide. Outside of the picture it is black, or the edge goes on.
@(private)
cut_out :: proc(p: Picture, b: Box, side: int, edge_goes_on: bool, to: []f32) {
	p := p
	grow := f32(side) / b.size.x
	off := -b.at * grow
	if grow * 2 < 1 {
		p = smaller(p, grow * 2)
		grow = 0.5
	}
	dot :: proc(p: Picture, x, y: int, on: bool) -> V3 {
		if !on && (x < 0 || y < 0 || x >= p.wide || y >= p.high) do return 0
		c := p.dots[clamp(y, 0, p.high - 1) * p.wide + clamp(x, 0, p.wide - 1)]
		return {f32(c.r), f32(c.g), f32(c.b)}
	}
	for y in 0 ..< side do for x in 0 ..< side {
		s := (V2{f32(x), f32(y)} - off) / grow
		f := linalg.floor(s)
		i, j := int(f.x), int(f.y)
		f = s - f
		c := linalg.lerp(
			linalg.lerp(dot(p, i, j, edge_goes_on), dot(p, i + 1, j, edge_goes_on), V3(f.x)),
			linalg.lerp(dot(p, i, j + 1, edge_goes_on), dot(p, i + 1, j + 1, edge_goes_on), V3(f.x)),
			V3(f.y),
		)
		for v, k in c do to[(y * side + x) * 3 + k] = math.floor(v + 0.5)
	}
}

// Marks the points inside a square of the picture. `off` is how far off each may be, both in dots of the picture.
@(private)
mark :: proc(p: Picture, b: Box, marks: []V2, off: []f32) {
	side := Marks.tables[Marks.ins[0]].n[1]
	cut_out(p, b, side, false, table(Marks, Marks.ins[0]))
	run(Marks)
	grow := f32(side) / b.size.x
	at, spread := slice.reinterpret([]V2, table(Marks, Marks.outs[0])), table(Marks, Marks.outs[1])
	for &m, i in marks do m, off[i] = at[i] / grow + b.at, math.sqrt(max(spread[i], 0)) / grow
}

// How much each mark counts: more when the network is sure of it, nothing outside of the picture, and the same for a large face as for a
// small one.
@(private)
trust_in :: proc(p: Picture, marks: []V2, off: []f32) -> []f32 {
	trust := make([]f32, len(marks))
	seen, each := make([dynamic]V2, context.temp_allocator), make([dynamic]f32, context.temp_allocator)
	for m, i in marks {
		if !(m.x >= 0 && m.y >= 0 && m.x < f32(p.wide) && m.y < f32(p.high)) do continue
		o := max(off[i], 1e-3)
		trust[i] = 0.5 / (o * o)
		append(&seen, m); append(&each, trust[i])
	}
	if len(seen) == 0 do return trust
	slice.sort(each[:])
	middle := (each[len(each) / 2] + each[(len(each) - 1) / 2]) / 2
	size := around(seen[:]).size
	for &t in trust do if t > 0 do t = 25000 * math.pow(t / middle, 0.25) / linalg.dot(size, size)
	return trust
}

// Puts the whole head where its points lie best on the marks, without changing anything else about it.
@(private)
set_right :: proc(head: ^[HEAD]f32, p: ^Photo) {
	for _ in 0 ..< 20 {
		o := posed(Read, head, p)
		h: matrix[6, 6]f64
		g: [6]f64
		for i, k in Read.marks do if p.trust[k] > 0 {
			x := o.x[i]
			r := x - o.at[0]
			d := x.xy / x.z * p.focal + p.mid - p.marks[k]
			w := 1 / (1 + linalg.dot(d, d) / 64) // a mark that is far off says little
			for a in 0 ..< 2 {
				s: V3
				s[a] = p.focal[a] / x.z
				s.z = -p.focal[a] * x[a] / (x.z * x.z)
				t := linalg.cross(r, s)
				row := [6]f64{f64(t.x), f64(t.y), f64(t.z), f64(s.x), f64(s.y), f64(s.z)}
				for m in 0 ..< 6 {
					g[m] -= row[m] * f64(d[a] * w)
					for n in 0 ..< 6 do h[m, n] += row[m] * row[n] * f64(w)
				}
			}
		}
		// six numbers, solved one after the other
		for m in 0 ..< 6 {
			h[m, m] *= 1 + 1e-6
			if h[m, m] <= 0 do return
			for n in m + 1 ..< 6 {
				f := h[n, m] / h[m, m]
				for q in m ..< 6 do h[n, q] -= f * h[m, q]
				g[n] -= f * g[m]
			}
		}
		#reverse for &v, m in g {
			for q in m + 1 ..< 6 do v -= h[m, q] * g[q]
			v /= h[m, m]
		}
		p.turn[0] = turn_of(turned({f32(g[0]), f32(g[1]), f32(g[2])}) * turned(p.turn[0]))
		p.at += {f32(g[3]), f32(g[4]), f32(g[5])}
		if abs(g[0]) + abs(g[1]) + abs(g[2]) + abs(g[3]) + abs(g[4]) + abs(g[5]) < 1e-6 do return
	}
}

// The way around which something is turned, as long as the turn.
@(private)
turn_of :: proc(m: M3) -> V3 {
	q := linalg.normalize(linalg.quaternion_from_matrix3_f32(m))
	if q.w < 0 do q = -q
	v := V3{q.x, q.y, q.z}
	s := linalg.length(v)
	return s < 1e-7 ? v * 2 : v * (2 * math.atan2(s, q.w) / s)
}

// Looks at a picture and gives everything the solver starts from. Not ok when there is no face.
// `lens` is how far the camera sees, in dots. Without it, it is the longer side of the picture, as Google takes it. That fits a portrait. A
// small face in a wide picture gets a wrong head that way: cut it out first, or say the lens.
look_at :: proc(p: Picture, lens: f32 = 0) -> (o: Photo, l: Look, ok: bool) {
	defer free_all(context.temp_allocator)
	side := f32(max(p.wide, p.high))
	o.focal, o.mid = lens > 0 ? lens : side, V2{f32(p.wide), f32(p.high)} / 2
	o.marks = make([]V2, len(Read.marks))
	off := make([]f32, len(Read.marks), context.temp_allocator)
	b := Box{o.mid - side / 2, side}
	last: Box
	for i in 0 ..< 3 {
		mark(p, b, o.marks, off)
		now := around(o.marks)
		if !(now.size.x >= 1 && now.size.y >= 1 && now.size.x < 32 * side && now.size.y < 32 * side) do return
		b = square(now)
		if i > 0 && overlap(last, now) >= 0.95 do break
		last = now
	}
	mark(p, b, o.marks, off)
	sum: f32
	for x in off do sum += x / b.size.x
	l.sure = 1 / (1 + sum / f32(len(off)))
	if !(l.sure >= A_FACE) do return
	o.trust = trust_in(p, o.marks, off)
	seen := make([dynamic]V2, context.temp_allocator)
	for t, i in o.trust do if t > 0 do append(&seen, o.marks[i])
	if len(seen) < 6 do return

	// the first guess
	b = square(around(seen[:]))
	small := Guess.tables[Guess.ins[0]].n[1]
	cut_out(p, b, small, true, table(Guess, Guess.ins[0]))
	grow := f32(small) / b.size.x
	mid := (o.mid - b.at) * grow
	copy(table(Guess, Guess.ins[1]), []f32{o.focal.x * grow, 0, mid.x, 0, o.focal.y * grow, mid.y, 0, 0, 1})
	run(Guess)
	copy(l.first[:], table(Guess, Guess.outs[0]))
	copy(o.does[:], table(Guess, Guess.outs[1]))
	turns := table(Guess, Guess.outs[2])
	for &t, j in o.turn {
		m: M3
		for r in 0 ..< 3 do for c in 0 ..< 3 do m[r, c] = turns[j * 9 + r * 3 + c]
		t = turn_of(m)
	}
	copy(o.at[:], table(Guess, Guess.outs[3]))
	// it likes to exaggerate
	size: f32
	for x in l.first do size += x * x
	size = math.sqrt(size / HEAD)
	if size > 1.5 do for &x in l.first do x *= 1.5 / size
	set_right(&l.first, &o)
	if only_seen(&l.first, &o) do set_right(&l.first, &o)
	return o, l, true
}

// The network marks the far side of a face too, where nobody sees it, and those marks are guesses. From the side half of them are, and they
// pull the nose to a point. A mark that looks away from the camera hardly counts.
@(private)
only_seen :: proc(head: ^[HEAD]f32, p: ^Photo) -> (any: bool) {
	HIDDEN, BACK :: 0.02, 0.07 // in metres: so far behind the face lies the middle that it is round about
	o := posed(Read, head, p)
	mid: V3
	for i in Read.marks do mid += o.rest[i] / f32(len(Read.marks))
	mid.z -= BACK
	for i, k in Read.marks do if p.trust[k] > 0 {
		out := linalg.normalize(o.own[i] * (o.rest[i] - mid))
		if linalg.dot(out, linalg.normalize(-o.x[i])) < -0.05 {
			p.trust[k] *= HIDDEN
			any = true
		}
	}
	return
}

// The colour of the skin in a picture: how much light it throws back, red, green and blue. The brightest dots are shine and the dark ones shadow,
// brows and lips, so it is taken from between them, in the middle of the face.
colour_of :: proc(p: Picture, o: Photo) -> V3 {return colour_in(p, around(o.marks), {0.2, 0.15}, {0.8, 0.75}, 30, 60)}

// The colour of the hair at the crown, its shine with it.
hair_colour_of :: proc(p: Picture, o: Photo) -> V3 {
	return out_of_shade(colour_in(p, around(o.marks), {0.3, 0.02}, {0.7, 0.06}, 30, 70))
}
out_of_shade :: proc(c: V3) -> V3 {
	return c * linalg.lerp(f32(1), 2, clamp((linalg.dot(c, V3{0.2126, 0.7152, 0.0722}) - 0.015) / 0.06, 0, 1)) // it lies in its own shade there. Black hair has nothing to lose
}

// The mean colour in a part of a box, without its darkest and lightest dots: from how many of a hundred to how many.
@(private)
colour_in :: proc(p: Picture, b: Box, low, high: V2, darker, lighter: int) -> (c: V3) {
	from, to := b.at + b.size * low, b.at + b.size * high
	Dot :: struct {
		light: f32,
		c:     V3,
	}
	dots := make([dynamic]Dot, context.temp_allocator)
	for y in max(int(from.y), 0) ..< min(int(to.y), p.high) do for x in max(int(from.x), 0) ..< min(int(to.x), p.wide) {
		d: Dot
		for v, i in p.dots[y * p.wide + x] {
			s := f32(v) / 255
			d.c[i] = s <= 0.04045 ? s / 12.92 : math.pow((s + 0.055) / 1.055, 2.4)
		}
		d.light = linalg.dot(d.c, V3{0.2126, 0.7152, 0.0722})
		append(&dots, d)
	}
	slice.sort_by(dots[:], proc(a, b: Dot) -> bool {return a.light < b.light})
	some := dots[len(dots) * darker / 100:len(dots) * lighter / 100]
	for d in some do c += d.c / f32(len(some))
	return
}

// The head of the person in these pictures: one head for all of them, and for each its own expression and pose.
// The first picture decides. Two pictures never agree to the dot, least of all made ones, and a head halfway between them looks like neither: its
// eyes and lips come out small and beside their places. The others only say what the first can't show, how far things stand out.
// `lens` is how many longer sides of the picture the camera sees far. A picture doesn't say it, and a wrong one makes a wrong face: a
// portrait taken from two metres comes out wide and flat when it is read as one held in the hand. Without it several are tried, and the
// one under which the head fits best stays. All pictures are taken to come from one camera.
BESIDE :: 0.06 // so much a mark in a further picture counts
from_pictures :: proc(pictures: []Picture, lens: f32 = 0) -> (head: [HEAD]f32, photos: []Photo, found: Found, ok: bool) {
	photos = make([]Photo, len(pictures))
	for p, i in pictures {
		l: Look
		photos[i], l = look_at(p, lens * f32(max(p.wide, p.high))) or_return
		if i > 0 do for &t in photos[i].trust do t *= BESIDE
		for x, k in l.first do head[k] += x * (i == 0 ? 1 : BESIDE) / (1 + BESIDE * f32(len(pictures) - 1))
	}
	if len(photos) == 0 do return
	found = fit(&head, photos)
	if lens > 0 do return head, photos, found, true
	others := make([]Photo, len(photos))
	defer delete(others)
	for step in ([?]f32{2, 2, 1.5}) { // twice, four and six times as far
		other := head
		copy(others, photos)
		for &p in others {
			p.focal *= step
			p.at.z *= step // so far away it is as large as before
		}
		now := fit(&other, others)
		if now.left > found.left do break
		found, head = now, other
		copy(photos, others)
	}
	return head, photos, found, true
}

// Writes only the numbers, as f32: 253 for the head, then 383 for the expression.
write :: proc(path: string, head: ^[HEAD]f32, p: ^Photo) -> bool {
	data := make([]f32, HEAD + DOES, context.temp_allocator)
	copy(data, head[:])
	copy(data[HEAD:], p.does[:])
	return os.write_entire_file(path, slice.to_bytes(data)) == nil
}

// Where the marks of a photo are, and where the fitted head has them: a head is never quite on its photo. Only those that one can see.
beside :: proc(head: ^[HEAD]f32, p: ^Photo) -> (o: [dynamic][2]V2) {
	on := posed(Read, head, p)
	most: f32
	for t in p.trust do most = max(most, t)
	for i, k in Read.marks do if x := on.x[i]; p.trust[k] > 0.05 * most do append(&o, [2]V2{x.xy / x.z * p.focal + p.mid, p.marks[k]})
	return
}

// How the head is held in a photo: for neck, head, left and right eye the turn, the joint at rest and where that is before the camera, in
// metres, and the turns as the skin wants them.
pose_in :: proc(head: ^[HEAD]f32, p: ^Photo) -> (up: [4]M3, bone, at: [4]V3, turns: [36]f32) {
	o := posed(Read, head, p)
	for j in 0 ..< 4 do for r in 0 ..< 3 do for c in 0 ..< 3 do turns[j * 9 + r * 3 + c] = o.local[j][r, c] - (r == c ? 1 : 0)
	return o.up, o.bone, o.at, turns
}
