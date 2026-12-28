# Face fitter in Odin

Give it one photo of a face, or several of the same person, and it finds the head that fits: 253 numbers for who it is, plus 383 for the expression, the pose and the place for each photo. It is a port of the image fitter from Google's GNM (https://github.com/google/gnm) to plain Odin. It runs on the processor and needs no Python once the model files are converted.

On our PC (24 threads) three 1024x1280 pictures take about 12 seconds and one takes about 4.

## Setup

You need a processor with AVX2, FMA and F16C (AVX-512 is used if it is there), a recent Odin (we use dev-2026-12) and Python 3.12 for the conversion.

1. Next to this folder, get Google's code and models. The models are not in this repo.

       git clone https://github.com/google/gnm.git gnm-code
       pip install huggingface_hub
       hf download google/gnm-v4 --local-dir gnm-v4
       hf download google/glr-v4 --local-dir glr-v4
       hf download google/gmr-v4 --local-dir gmr-v4

   We used commit 69a73d4e of the code. If `bake_head.py` fails on a newer one, check that one out.

2. Install what the converters import:

       pip install numpy scipy jax ai-edge-litert flatbuffers absl-py etils jaxtyping typeguard opt-einsum opencv-python

   That list comes from watching what gets loaded here. It was not tried on an empty Python, so one may be missing.

3. Run the converters from inside this folder. They write about 1.76 GB into `found/`.

       python bake_head.py ../gnm-code ../gnm-v4/v4_0/gnm_head.npz ../glr-v4/v4_0/tflite/glr_head_large
       python bake_nets.py ../glr-v4/v4_0/tflite/glr_head_large/model.tflite ../gmr-v4/v4_0/tflite/gmr_head/model.tflite

4. Build and run:

       odin build example -out:fit.exe -o:speed
       fit out.json front.png side.png
       python to_obj.py ../gnm-v4/v4_0/gnm_head.npz out.json head.obj      (at rest)
       python to_obj.py ../gnm-v4/v4_0/gnm_head.npz out.json head.obj 0    (as in photo 0)

## What is where

| File | What it does |
|---|---|
| `fitter/photo.odin` | The way from pictures to a head: finds the face, tries lenses, weighs the photos. Start reading here |
| `fitter/net.odin` | Runs the two networks: one marks 729 points, one makes the first guess |
| `fitter/fitter.odin` | The head model, and where every point goes for a set of numbers |
| `fitter/solve.odin` | The solver, one shared head across all photos |
| `fitter/wishes.odin` | Everything that counts as wrong: marks, lids on the eyes, lips, teeth, tongue |
| `fitter/rows.odin` | How each of those errors changes with each number |
| `fitter/crew.odin` | Spreads work over threads |
| `example/main.odin` | A small program that writes JSON |
| `to_obj.py` | Full 17821 point mesh from that JSON |

The `fitter` package only uses Odin's `core` and `vendor:stb/image`, so you can drop the folder into your own project.

    fitter.ready_to_look("found")
    picture, ok := fitter.picture_from("front.png")
    head, photos, found, ok2 := fitter.from_pictures({picture})

## Good to know

- The first picture decides. The others count only 6 percent, set by `BESIDE` in `photo.odin`. We picked that because made-up pictures of one person never agree exactly. With real photos of one person, try a higher number.
- Without a lens, `from_pictures` tries several and keeps the best. If you know it, pass focal length in pixels divided by the longer side of the picture.
- All pictures are taken to come from the same camera.
- A small face in a wide picture gives a wrong head. Crop it first, or pass the lens.
- Camera space is x right, y down, z away, in metres. Turns are axis times angle, for neck, head, left eye and right eye.
- `head.bin` holds only the 2466 points the solver needs. The full mesh comes from Google's `gnm_head.npz`, as `to_obj.py` shows.
- It gives shape only, no skin or texture.
- Only one fit can run at a time in one program: the threads and the network memory are shared.
- It was built and tested on Windows only.
