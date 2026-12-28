"""Writes the points of Google's head that a photo is compared with, and what may not touch what in it, into one file for fitter.odin.

    python bake_head.py <the GNM code> <gnm_head.npz> <the folder glr_head_large>      writes found/head.bin

Of the 17821 points only about 2500 are needed: the marks of the photo models, the lids, eyes, lips, teeth and tongue.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) != 4: sys.exit(__doc__)
sys.path[:0] = [sys.argv[1], HERE + "/stand_ins"]  # the stand-ins replace chex, immutabledict and mediapy, which are hardly used here
os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np
from gnm.shape import gnm_numpy
from gnm.prediction import gnm_loader
from gnm.prediction.fitter.losses import face_losses
V4 = sys.argv[2]
MARKS = sys.argv[3]
WIDE = 640  # 253 numbers for the head and 3 empty ones, 383 for the expression and 1 empty one


def marks():
    from gnm.prediction.predictors import landmarks
    m = landmarks.LandmarkModel.from_custom_dir(MARKS)
    return np.asarray(m.decoder.metadata.landmark_indices)


def main():
    h = np.load(V4)
    g = gnm_numpy.GNM.from_custom_file(V4); g = gnm_loader.register_fitter_vertex_groups(g) or g
    L = {l.name: l for l in face_losses.build_face_loss(gnm_np=g)}
    seen, lips = marks(), L["sticky_lips"]
    touch, inside = L["eyeball_contact"].eyeball_surface_data, L["eyeball_intersection"].eyeball_surface_data
    hulls = [L[n + "_intersection"].intersection_tests[0] for n in ("lower_teeth", "upper_teeth", "tongue_tip", "tongue_middle", "tongue_back")]
    lists = [seen, lips.triangles, lips.upper_lip_indices, lips.lower_lip_indices]
    lists.append([[*e.sclera_side_indices, e.corneal_apex_index, e.limbus_point_index] for e in touch])
    lists += [[e.check_indices for e in touch], [e.check_indices for e in inside]]
    for t in hulls: lists += [t.hull_triangles, t.hull_vertex_indices, np.asarray(t.correspondences.indices)[:, 0]]
    lists = [np.asarray(x, np.int32) for x in lists]
    use = np.unique(np.concatenate([x.ravel() for x in lists])); new = np.full(h["skinning_weights"].shape[1], -1, np.int32); new[use] = np.arange(len(use))
    n = len(use)
    B = np.zeros((n, 3, WIDE), np.float32); B[:, :, :253] = h["vertex_identity_basis"][:, use].transpose(1, 2, 0); B[:, :, 256:639] = h["expression_basis"][:, use].transpose(1, 2, 0)
    C = h["pose_correctives_regressor"].reshape(36, -1, 3)[:, use].transpose(1, 2, 0)
    JB = np.zeros((4, 3, 256), np.float32); JB[:, :, :253] = h["joint_identity_basis"].transpose(1, 2, 0)
    size = [n, len(seen), len(lips.triangles), lists[5].shape[1], lists[6].shape[1]] + [k for t in hulls for k in (len(t.hull_triangles), len(t.hull_vertex_indices), len(t.correspondences.indices))]
    os.makedirs(HERE + "/found", exist_ok=True)
    with open(HERE + "/found/head.bin", "wb") as f:
        f.write(np.asarray(size, np.int32).tobytes())
        for a in (h["template_vertex_positions"][use], h["skinning_weights"][:, use].T, B, C, h["template_joint_positions"], JB): f.write(np.ascontiguousarray(a, np.float32).tobytes())
        for x in lists: f.write(new[x].tobytes())
    print(n, "points", os.path.getsize(HERE + "/found/head.bin") // 1000, "kB")


main()
