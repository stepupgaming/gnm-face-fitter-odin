package fitter

// Which head is in a photo. A head is an average plus many small changes, each times one number: 253 say who it is, 383 what the face
// does. Two networks look at the photo: one marks 729 points on the face, one makes a first guess of all the numbers. The solver then
// turns the numbers until the points of the head lie on the marks. Several photos of one person share the 253 and keep the rest to
// themselves.

import "core:math"
import "core:math/linalg"
import "core:os"
import "core:slice"

V2 :: [2]f32
V3 :: [3]f32
M3 :: matrix[3, 3]f32

HEAD :: 253 // numbers that say who it is
DOES :: 383 // numbers that say what the face does
OWN :: 256 // where the numbers of one photo begin in a row: first the head, then the expression, then the pose
POSE :: 640 // four turns of three numbers, then the place
WIDE :: 656

// Things that must not go into each other: the points `ask` have to stay outside of the hull.
Hull :: struct {
	faces: [][3]i32,
	on:    []i32,
	ask:   []i32,
}
// What was read from the file. See bake_head.py.
Model :: struct {
	points:       int,
	mean:         []V3,
	share:        [][4]f32, // how much each point goes with neck, head and the two eyes
	basis:        [][3][POSE]f32,
	bend:         [][3][36]f32, // what the turns do to the skin
	joint:        []V3,
	joints:       [][3][OWN]f32,
	marks:        []i32,
	lips:         [][3]i32,
	upper, lower: [][19]i32,
	eye:          [][4]i32, // two sides of the white, the front, the rim of the iris
	touch, clear: [2][]i32, // the edges of the lids, which lie on the eye, and the skin around it, which stays off
	hulls:        [5]Hull,
}
Read: ^Model

// One photo: what was seen in it, and what the head does in it.
Photo :: struct {
	marks: []V2, // in pixels
	trust: []f32,
	focal: V2,
	mid:   V2,
	does:  [DOES]f32,
	turn:  [4]V3, // neck, head, left eye, right eye
	at:    V3, // in metres, away from the camera is z
}

ready :: proc(path := "found/head.bin") -> bool {
	if Read != nil do return true
	data, err := os.read_entire_file(path, context.allocator)
	if err != nil do return false
	at := 0
	take :: proc(data: []byte, at: ^int, $T: typeid, n: int) -> []T {
		x := slice.reinterpret([]T, data[at^:][:n * size_of(T)])
		at^ += n * size_of(T)
		return x
	}
	n := take(data, &at, [20]i32, 1)[0]
	m := new(Model)
	m.points = int(n[0])
	m.mean, m.share, m.basis = take(data, &at, V3, m.points), take(data, &at, [4]f32, m.points), take(data, &at, [3][POSE]f32, m.points)
	m.bend, m.joint, m.joints = take(data, &at, [3][36]f32, m.points), take(data, &at, V3, 4), take(data, &at, [3][OWN]f32, 4)
	m.marks, m.lips = take(data, &at, i32, int(n[1])), take(data, &at, [3]i32, int(n[2]))
	m.upper, m.lower, m.eye = take(data, &at, [19]i32, 5), take(data, &at, [19]i32, 5), take(data, &at, [4]i32, 2)
	for &x in m.touch do x = take(data, &at, i32, int(n[3]))
	for &x in m.clear do x = take(data, &at, i32, int(n[4]))
	for &h, i in m.hulls do h = {take(data, &at, [3]i32, int(n[5 + i * 3])), take(data, &at, i32, int(n[6 + i * 3])), take(data, &at, i32, int(n[7 + i * 3]))}
	Read = m
	return true
}

// The head in one photo: every point where it stands, and what is needed to say where it goes when a number changes.
Posed :: struct {
	x:         []V3,
	own:       []M3, // the turn of each point
	rest:      []V3,
	local, up: [4]M3, // the turn of each joint against the one it hangs on, and in the room
	bone, at:  [4]V3, // the joints at rest and where they went
}

HANGS_ON := [4]int{-1, 0, 1, 1}

turned :: proc(a: V3) -> M3 {
	w := math.sqrt(max(linalg.dot(a, a), 1e-8))
	return linalg.matrix3_from_quaternion_f32(linalg.quaternion_angle_axis_f32(w, a / w))
}

posed :: proc(m: ^Model, head: ^[HEAD]f32, p: ^Photo) -> (o: Posed) {
	o.x, o.own, o.rest = make([]V3, m.points, context.temp_allocator), make([]M3, m.points, context.temp_allocator), make([]V3, m.points, context.temp_allocator)
	much: [POSE]f32
	copy(much[:], head[:])
	copy(much[OWN:], p.does[:])
	turns: [36]f32
	for j in 0 ..< 4 {
		o.local[j] = turned(p.turn[j])
		for r in 0 ..< 3 do for c in 0 ..< 3 do turns[j * 9 + r * 3 + c] = o.local[j][r, c] - (r == c ? 1 : 0)
		o.bone[j] = m.joint[j]
		for k in 0 ..< 3 do o.bone[j][k] += dot(m.joints[j][k][:], much[:OWN])
	}
	for j in 0 ..< 4 {
		h := HANGS_ON[j]
		if h < 0 {o.up[j], o.at[j] = o.local[j], o.bone[j] + p.at; continue}
		o.up[j], o.at[j] = o.up[h] * o.local[j], o.at[h] + o.up[h] * (o.bone[j] - o.bone[h])
	}
	for i in 0 ..< m.points {
		b := m.mean[i]
		for k in 0 ..< 3 {
			b[k] += dot(m.basis[i][k][:], much[:])
			for x, f in turns do b[k] += x * m.bend[i][k][f]
		}
		o.rest[i] = b
		for w, j in m.share[i] do if w != 0 {
			o.own[i] += o.up[j] * M3(w)
			o.x[i] += (o.up[j] * (b - o.bone[j]) + o.at[j]) * w
		}
	}
	return
}
