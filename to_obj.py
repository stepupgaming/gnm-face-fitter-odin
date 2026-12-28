"""Turns what `fit` wrote into a full head mesh of 17821 points, with texture coordinates.

    python to_obj.py <gnm_head.npz> <out.json> <head.obj>            the head at rest, without expression
    python to_obj.py <gnm_head.npz> <out.json> <head.obj> 0          as it is in photo 0: expression, pose and place

y is up and the head looks along +z when it is at rest. Units are metres.
"""
import json, sys
import numpy as np


def turned(a):
    w = np.sqrt(max(float(a @ a), 1e-8)); x, y, z = a / w
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(w) * K + (1 - np.cos(w)) * K @ K


def head(h, fit, photo=None):
    """The points. In a photo they are in the camera's room: x right, y down, z away."""
    who = np.asarray(fit["identity"])
    x = h["template_vertex_positions"] + np.tensordot(who, h["vertex_identity_basis"], 1)
    if photo is None: return x
    p = fit["photos"][photo]
    local = [turned(np.asarray(t)) for t in p["turns"]]
    x = x + np.tensordot(np.asarray(p["expression"]), h["expression_basis"], 1)
    x = x + (np.concatenate([(r - np.eye(3)).ravel() for r in local]) @ h["pose_correctives_regressor"]).reshape(-1, 3)
    bone = h["template_joint_positions"] + np.tensordot(who, h["joint_identity_basis"], 1)
    up, at, out = [None] * 4, [None] * 4, np.zeros_like(x)
    for j, over in enumerate(h["joint_parent_indices"]):
        if over < 0: up[j], at[j] = local[j], bone[j] + p["place"]
        else: up[j], at[j] = up[over] @ local[j], at[over] + up[over] @ (bone[j] - bone[over])
        out += h["skinning_weights"][j][:, None] * ((x - bone[j]) @ up[j].T + at[j])
    return out


def main():
    if len(sys.argv) not in (4, 5): sys.exit(__doc__)
    h, fit = np.load(sys.argv[1]), json.load(open(sys.argv[2], encoding="utf-8"))
    photo = int(sys.argv[4]) if len(sys.argv) == 5 else None
    x = head(h, fit, photo)
    if photo is not None: x = x * [1, -1, -1]
    uv = h["triangle_uvs"].reshape(-1, 2)
    with open(sys.argv[3], "w", encoding="utf-8") as f:
        f.writelines("v %.6f %.6f %.6f\n" % tuple(v) for v in x)
        f.writelines("vt %.6f %.6f\n" % tuple(v) for v in uv)
        f.writelines("f %d/%d %d/%d %d/%d\n" % (a + 1, 3 * i + 1, b + 1, 3 * i + 2, c + 1, 3 * i + 3) for i, (a, b, c) in enumerate(h["triangles"]))


if __name__ == "__main__": main()
