package fitter

// Hands for work that falls apart into many equal pieces.

import "base:intrinsics"
import "core:os"
import "core:sync"
import "core:thread"

HANDS :: 11 // with the one that asks
@(private)
Crew: struct {
	piece:       proc(what: rawptr, i: int),
	what:        rawptr,
	many:        int,
	next, ready: int,
	round:       u32,
	there:       bool,
	hands:       int,
}

@(private)
toil :: proc() {
	for {
		i := intrinsics.atomic_add(&Crew.next, 1)
		if i >= Crew.many do return
		Crew.piece(Crew.what, i)
	}
}

// Does piece 0, 1, 2 ... many - 1 of a work, several at once, and comes back when all are done. Only one part of a program may ask at a time.
@(private)
share_out :: proc(what: ^$T, many: int, piece: proc(what: ^T, i: int)) {
	if many <= 1 {
		if many == 1 do piece(what, 0)
		return
	}
	if !Crew.there {
		Crew.there = true
		Crew.hands = clamp(os.get_processor_core_count() - 1, 1, HANDS) - 1
		for _ in 0 ..< Crew.hands do thread.create_and_start(proc() {
			seen: u32
			for {
				for tries := 0; intrinsics.atomic_load(&Crew.round) == seen; tries += 1 {
					if tries < 20000 do intrinsics.cpu_relax()
					else do sync.futex_wait((^sync.Futex)(&Crew.round), seen)
				}
				seen += 1
				toil()
				intrinsics.atomic_add(&Crew.ready, 1)
			}
		}, self_cleanup = true)
	}
	Crew.what, Crew.many = rawptr(what), many
	Crew.piece = (proc(what: rawptr, i: int))(rawptr(piece))
	Crew.next, Crew.ready = 0, 0
	intrinsics.atomic_add(&Crew.round, 1)
	sync.futex_broadcast((^sync.Futex)(&Crew.round))
	toil()
	for intrinsics.atomic_load(&Crew.ready) < Crew.hands do intrinsics.cpu_relax()
}
