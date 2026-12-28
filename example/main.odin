package main

// Fits one head to one or more pictures of the same person and writes what it found as JSON.
//     fit out.json front.png [side.png ...]

import "core:encoding/json"
import "core:fmt"
import "core:math/linalg"
import "core:os"
import "core:time"
import "../fitter"

Photo_Out :: struct {
	picture:    string,
	expression: []f32, // 383
	turns:      [4][3]f32, // neck, head, left eye, right eye: axis times angle, in radians
	place:      [3]f32, // metres. x right, y down, z away from the camera
	focal, mid: [2]f32, // the camera, in pixels
	off_by:     f32, // mean distance between a mark and its point on the head, in pixels, for the marks that count
}
Out :: struct {
	identity: []f32, // 253
	photos:   []Photo_Out,
}

main :: proc() {
	if len(os.args) < 3 {
		fmt.eprintln("fit out.json front.png [side.png ...]")
		os.exit(1)
	}
	if !fitter.ready_to_look("found") {
		fmt.eprintln("found/head.bin, marks.net or guess.net is missing: see README.md")
		os.exit(1)
	}
	pictures: [dynamic]fitter.Picture
	for path in os.args[2:] {
		p, ok := fitter.picture_from(path)
		if !ok {
			fmt.eprintln("can't read", path)
			os.exit(1)
		}
		append(&pictures, p)
	}
	from := time.now()
	head, photos, _, ok := fitter.from_pictures(pictures[:])
	if !ok {
		fmt.eprintln("no face found in one of the pictures")
		os.exit(1)
	}
	fmt.printfln("fitted in %.1f s", time.duration_seconds(time.since(from)))
	out := Out{head[:], make([]Photo_Out, len(photos))}
	for &o, i in out.photos {
		p := &photos[i]
		o = {picture = os.args[2 + i], expression = p.does[:], place = p.at, focal = p.focal, mid = p.mid}
		for t, k in p.turn do o.turns[k] = t
		marks := fitter.beside(&head, p)
		for m in marks {
			d := m[0] - m[1]
			o.off_by += linalg.length(d) / f32(len(marks))
		}
		fmt.printfln("%s: %d marks, %.1f pixels off on average", o.picture, len(marks), o.off_by)
	}
	data, err := json.marshal(out, {pretty = true})
	if err != nil || os.write_entire_file(os.args[1], data) != nil {
		fmt.eprintln("can't write", os.args[1])
		os.exit(1)
	}
}
