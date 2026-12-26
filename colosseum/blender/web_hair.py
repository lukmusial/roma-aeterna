"""Mesh hair for the browser version's figures, the Blender steps (tools/web_hair.sh runs all of them).

    blender -b -P blender/web_hair.py -- prepare <mesh> ...           work/<mesh>.fbx -> .npz: triangles, slots, uv, bones
    blender -b -P blender/web_hair.py -- move <figure> ...            how far the skin slips against the head bone in the animations
    blender -b -P blender/web_hair.py -- finish <figure> ...          the shell reduced for each level, joined with the ribbons,
                                                                      freed of the wreath or helmet: SM_Web<name>_Hair_LOD<k>.fbx
    blender -b -P blender/web_hair.py -- check <figure> ...           measures the result: crossings, points under the skin
    blender -b -P blender/web_hair.py -- preview <figure> <level> <out folder>    for finding faults, not for judging looks

Everything is in assets/emperor/web_hair (not in the repository; tools/web_hair.py says why and what the layers are).
Positions are Unreal's: centimetres, y mirrored against Blender's.
"""
import json
import math
import os
import sys

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EMP = os.path.join(ROOT, "assets", "emperor")
OUT = os.path.join(EMP, "web_hair")
WORK = os.path.join(OUT, "work")
FLIP = np.array([1.0, -1.0, 1.0])
BLOCK = {"Hadrian": ("Gold",), "GuardA": ("Iron", "Bronze"), "GuardB": ("Iron", "Bronze"), "Gladiator": ()}   # the wreath, the helmet
SRC = {"Hadrian": ("hadrian", ("Hadrian_Idle", "Hadrian_Salute")), "GuardA": ("guards", ("GuardA_Idle",)), "GuardB": ("guards", ("GuardB_Idle",))}
# the shell's triangles, level by level
SHELL = {"Hadrian": (12000, 5000, 2600, 1500), "GuardA": (5000, 2400, 1200, 700), "GuardB": (5000, 2400, 1200, 700), "Gladiator": (6000, 3000, 1500, 800)}
LODS = 4


def log(m):
    print("[web_hair] " + m, flush=True)


def norm(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def bvh(p, t):
    return BVHTree.FromPolygons(p.tolist(), t.tolist())


def figure(name):
    """the prepared mesh, its slots' names, the head bone and the triangles of the wreath or helmet (the armour's left out)"""
    d = np.load(os.path.join(WORK, "SK_%s.npz" % name))
    mats = [str(m) for m in d["mats"]]
    head = d["heads"][list(d["bones"]).index("head")]
    t = d["t"][np.isin(d["m"], [mats.index(b) for b in BLOCK[name]])]
    return d, mats, head, t[d["p"][t][:, :, 2].min(1) > head[2] - 15] if len(t) else t


# ---------------------------------------------------------------- the figure's mesh and the animations' reach

def prepare(n):
    reset()
    bpy.ops.import_scene.fbx(filepath=os.path.join(WORK, n + ".fbx"))
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    o = max((o for o in bpy.data.objects if o.type == "MESH"), key=lambda q: len(q.data.vertices))       # LOD0
    me = o.data
    me.calc_loop_triangles()
    mw = np.array(o.matrix_world)
    v = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", v)
    p = (v.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]) * 100 * FLIP
    k = len(me.loop_triangles)
    t, l, m = np.empty(k * 3, int), np.empty(k * 3, int), np.empty(k, int)
    me.loop_triangles.foreach_get("vertices", t)
    me.loop_triangles.foreach_get("loops", l)
    me.loop_triangles.foreach_get("material_index", m)
    u = np.empty(len(me.loops) * 2)
    me.uv_layers[0].data.foreach_get("uv", u)
    bones = [b.name for b in arm.data.bones]
    heads = np.array([np.array(arm.matrix_world @ b.head_local) * 100 * FLIP for b in arm.data.bones])
    # (mirrored, so the winding is turned back)
    np.savez(os.path.join(WORK, n + ".npz"), p=p, t=t.reshape(-1, 3)[:, ::-1], uv=u.reshape(-1, 2)[l.reshape(-1, 3)[:, ::-1]], m=m,
             mats=np.array([q.name.split(".")[0] for q in me.materials]), bones=np.array(bones), heads=heads)
    log("%s: %d vertices, %d triangles" % (n, len(p), k))


def move(name):
    """for every vertex of the skin, over each animation, its greatest distance from where the head bone alone would take it
    (mm; move_A_<animation>.npz), and the skin in its most turned poses, in the head's frame (pose_A_<animation>.npz)"""
    folder, anims = SRC[name]
    reset()
    bpy.ops.import_scene.fbx(filepath=os.path.join(EMP, folder, "SK_%s.fbx" % name))
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    f = next(o for o in bpy.data.objects if o.type == "MESH" and o.name.endswith("AFace"))
    ix = {b.name: i for i, b in enumerate(arm.data.bones)}
    rest = np.array([np.array(b.matrix_local) for b in arm.data.bones])
    v = np.array([tuple(q.co) + (1.0,) for q in f.data.vertices]) @ np.array(arm.matrix_world.inverted() @ f.matrix_world).T
    W = np.zeros((len(v), len(ix)), np.float32)
    for i, q in enumerate(f.data.vertices):
        for g in q.groups:
            b = ix.get(f.vertex_groups[g.group].name)
            if b is not None:
                W[i, b] = g.weight
    W /= W.sum(1, keepdims=True)
    used = np.where(W.max(0) > 0)[0]
    W = W[:, used]
    irest = np.linalg.inv(rest)
    polys = [p for p in f.data.polygons if p.material_index == 0]
    skin = np.zeros(len(v), bool)
    for p in polys:
        skin[list(p.vertices)] = True
    tri = np.array([[p.vertices[0], p.vertices[k], p.vertices[k + 1]] for p in polys for k in range(1, len(p.vertices) - 1)])
    uv = np.zeros((len(v), 2))
    for q in f.data.loops:
        uv[q.vertex_index] = f.data.uv_layers[0].data[q.index].uv
    sc = arm.matrix_world.to_scale()[0]
    h = ix["head"]
    for a in anims:
        old = set(bpy.data.objects)
        bpy.ops.import_scene.fbx(filepath=os.path.join(EMP, folder, "A_%s.fbx" % a))
        o2 = next(o for o in bpy.data.objects if o not in old and o.type == "ARMATURE")
        f0, f1 = [int(x) for x in o2.animation_data.action.frame_range]
        D, Q = [], []
        for fr in range(f0, f1 + 1, 10):
            bpy.context.scene.frame_set(fr)
            B = np.array([np.array(o2.pose.bones[b.name].matrix) if b.name in o2.pose.bones else np.eye(4) for b in arm.data.bones])
            M = np.einsum("ij,njk,nkl->nil", rest[h] @ np.linalg.inv(B[h]), B[used], irest[used])
            q = np.einsum("vb,bij,vj->vi", W, M, v)[:, :3]
            D.append(np.linalg.norm(q - v[:, :3], axis=1) * sc * 1000)
            Q.append(q * sc * 100 * FLIP)
        D = np.array(D)
        np.savez(os.path.join(WORK, "move_A_%s.npz" % a), mx=D.max(0), uv=uv, skin=skin)
        pick = [int(D[:, skin].mean(1).argmax()), int(D[:, skin].max(1).argmax())] + [i * len(D) // 5 for i in range(5)]
        np.savez(os.path.join(WORK, "pose_A_%s.npz" % a), q=np.array([Q[i] for i in pick]), t=tri, rest=v[:, :3] * sc * 100 * FLIP)
        log("%s: the head's skin slips by up to %.0f mm" % (a, D[:, skin].max()))


# ---------------------------------------------------------------- the levels of detail

def write_fbx(n, p, t, uv, nr, col):
    me = bpy.data.meshes.new(n)
    t = t[:, ::-1]
    me.from_pydata((p * FLIP / 100).tolist(), [], t.tolist())
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv[t].reshape(-1).tolist())
    me.color_attributes.new("Col", "BYTE_COLOR", "CORNER").data.foreach_set("color_srgb", col[t].reshape(-1).tolist())
    me.polygons.foreach_set("use_smooth", [True] * len(t))
    me.materials.append(bpy.data.materials.get("Hair") or bpy.data.materials.new("Hair"))
    me.update()
    me.normals_split_custom_set_from_vertices((nr * FLIP).tolist())
    o = bpy.data.objects.new(n, me)
    bpy.context.scene.collection.objects.link(o)
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    # (the colours' numbers as they are: written "SRGB", read back unchanged by Unreal's vertex colour node)
    bpy.ops.export_scene.fbx(filepath=os.path.join(OUT, n + ".fbx"), use_selection=True, object_types={"MESH"}, mesh_smooth_type="FACE",
                             colors_type="SRGB", add_leaf_bones=False, bake_anim=False)
    bpy.data.objects.remove(o)


def finish(name):
    z = np.load(os.path.join(WORK, name + ".npz"))
    d, _, _, block = figure(name)
    btree = bvh(d["p"], block) if len(block) else None

    def crossing(p, t):
        return np.unique([a for a, _ in bvh(p, t).overlap(btree)]).astype(int) if btree and len(t) else np.zeros(0, int)
    reset()
    used, inv = np.unique(z["st"], return_inverse=True)
    sp, sn, st, su = z["sp"][used], z["sn"][used], inv.reshape(-1, 3), z["su"]
    f = np.cross(sp[st[:, 1]] - sp[st[:, 0]], sp[st[:, 2]] - sp[st[:, 0]])
    g = np.zeros_like(sp)
    for k in range(3):
        np.add.at(g, st[:, k], f)
    dn = norm(norm(g) * 0.6 + sn * 0.4)            # the lumpy shell's normals, partly the head's own
    kd = KDTree(len(sp))
    for i, p in enumerate(sp):
        kd.insert(p, i)
    kd.balance()
    sc = z["sc"][used]
    out, rep = {}, {}
    for L in range(LODS):
        me = bpy.data.meshes.new("s")
        me.from_pydata(sp.tolist(), [], st.tolist())
        me.uv_layers.new().data.foreach_set("uv", su.reshape(-1).tolist())
        o = bpy.data.objects.new("s", me)
        bpy.context.scene.collection.objects.link(o)
        m = o.modifiers.new("d", "DECIMATE")
        m.ratio, m.use_collapse_triangulate = min(1, SHELL[name][L] / len(st)), True
        e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
        e.calc_loop_triangles()
        v, t = np.array([q.co for q in e.vertices]), np.array([q.vertices for q in e.loop_triangles])
        uu = np.empty(len(e.loops) * 2)
        e.uv_layers[0].data.foreach_get("uv", uu)
        uu = uu.reshape(-1, 2)[np.array([q.loops for q in e.loop_triangles])].reshape(-1, 2)
        bpy.data.objects.remove(o)
        n = np.array([dn[kd.find(q)[1]] for q in v])
        _, first, back = np.unique(np.c_[t.reshape(-1, 1).astype(float), np.round(uu, 5)], axis=0, return_index=True, return_inverse=True)
        vi = t.ravel()[first]
        P, N, U, T = [v[vi]], [n[vi]], [uu[first]], [back.ravel().reshape(-1, 3)]
        shade = np.array([sc[kd.find(q)[1]] for q in v])[vi]
        C = [np.c_[shade, np.zeros((len(vi), 2)), np.ones(len(vi))]]
        for _ in range(6):                          # where the shell touches the wreath or helmet it sinks a little
            x = crossing(P[0], T[0])
            if not len(x):
                break
            low = np.isin(vi, vi[np.unique(T[0][x])])
            P[0][low] -= N[0][low] * 0.08
        gone = 0
        pressed = 0
        if "p%d" % L in z:                          # ribbons that touch it take their pressed shape, and are left out if they still do
            t, r, rp = z["t%d" % L], z["r%d" % L], z["p%d" % L].copy()
            low = np.unique(t[np.isin(r, np.setdiff1d(r[crossing(rp, t)], [-1]))])
            pressed = len(np.setdiff1d(r[crossing(rp, t)], [-1]))
            rp[low] = z["w%d" % L][low]
            bad = np.setdiff1d(r[crossing(rp, t)], [-1])
            gone = len(bad)
            uq, iv = np.unique(t[~np.isin(r, bad)], return_inverse=True)
            P.append(rp[uq])
            for a, k in ((N, "n"), (U, "uv"), (C, "c")):
                a.append(z["%s%d" % (k, L)][uq])
            T.append(iv.reshape(-1, 3) + len(vi))
        P, N, U, C, T = [np.concatenate(q) for q in (P, N, U, C, T)]
        for k, q in dict(p=P, n=N, uv=U, c=C, t=T).items():
            out[k + str(L)] = q
        write_fbx("SM_Web%s_Hair_LOD%d" % (name, L), P, T, U, N, C)
        rep[L] = dict(triangles=len(T), vertices=len(P), shell=len(back.ravel()) // 3, ribbons_pressed=pressed, ribbons_left_out=gone)
        log("%s level %d: %s" % (name, L, rep[L]))
    np.savez(os.path.join(WORK, name + "_final.npz"), **out, bone=z["bone"])
    json.dump(rep, open(os.path.join(WORK, name + "_final.json"), "w"), indent=1)


# ---------------------------------------------------------------- measures and previews

def heights(p, t, q):
    """the points' heights over the surface, cm, by its winding"""
    tree, out = bvh(p, t), []
    for x in q:
        near, n, _, dist = tree.find_nearest(x)
        out.append(math.copysign(dist, (Vector(x) - near) @ n))
    return np.array(out)


def check(name):
    d, mats, _, block = figure(name)
    z = np.load(os.path.join(WORK, name + "_final.npz"))
    skin = d["t"][d["m"] == mats.index("Skin_Head")]
    btree = bvh(d["p"], block) if len(block) else None
    poses = [np.load(os.path.join(WORK, "pose_A_%s.npz" % a)) for a in SRC.get(name, ("", ()))[1]]
    bad = 0

    def crossing(p, t):
        return len({a for a, _ in bvh(p, t).overlap(btree)}) if btree else 0
    for L in range(LODS):
        p, t, c = z["p%d" % L], z["t%d" % L], z["c%d" % L]
        hair = t[c[t][:, :, 3].min(1) > 0.5]
        cross = crossing(p, hair)
        line = "%s level %d: %d triangles; crossing the wreath or helmet %d" % (name, L, len(t), cross)
        if btree and L == 0:                        # the test must be able to fail: the same hair 1.5 cm larger all round
            mid = p.mean(0)
            line += " (the same hair grown by 1.5 cm: %d)" % crossing(p + norm(p - mid) * 1.5, hair)
        rib = np.unique(hair[c[hair][:, :, 2].min(1) > 0.5])
        rib = p[rib[::max(1, len(rib) // 8000)]] if len(rib) else np.zeros((0, 3))
        if len(rib):
            h = heights(d["p"], skin, rib)
            s = 1 if np.median(h) > 0 else -1
            line += "; ribbon points more than 0.5 mm under the skin at rest %.2f %%" % ((h * s < -0.05).mean() * 100)
            worst = 0.0
            for x in poses:
                s = 1 if np.median(heights(x["rest"], x["t"], rib[::20])) > 0 else -1
                worst = max([worst] + [(heights(q, x["t"], rib) * s < -0.1).mean() * 100 for q in x["q"]])
            if poses:
                line += ", more than 1 mm in the most turned pose %.2f %%" % worst
        log(line)
        bad += cross
    if bad:
        raise SystemExit("%s: %d triangles cross the wreath or helmet" % (name, bad))


def preview(name, level, out):
    reset()
    S = bpy.context.scene

    def mat(n, col=(0.5, 0.5, 0.5), rough=0.5, metal=0.0, tex=None):
        m = bpy.data.materials.new(n)
        m.use_nodes = True
        b = next(q for q in m.node_tree.nodes if q.type == "BSDF_PRINCIPLED")
        b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = rough, metal
        b.inputs["Base Color"].default_value = (*col, 1)
        if tex:
            q = m.node_tree.nodes.new("ShaderNodeTexImage")
            q.image = bpy.data.images.load(tex)
            m.node_tree.links.new(q.outputs[0], b.inputs["Base Color"])
        return m

    def mesh(n, p, t, uv, mats, mi=None, nr=None, col=None):
        me = bpy.data.meshes.new(n)
        me.from_pydata((p * FLIP / 100).tolist(), [], t[:, ::-1].tolist())
        me.uv_layers.new().data.foreach_set("uv", uv[:, ::-1].reshape(-1).tolist())
        for m in mats:
            me.materials.append(m)
        if mi is not None:
            me.polygons.foreach_set("material_index", mi.tolist())
        me.polygons.foreach_set("use_smooth", [True] * len(t))
        if col is not None:
            me.color_attributes.new("C", "FLOAT_COLOR", "POINT").data.foreach_set("color", col.ravel().tolist())
        if nr is not None:
            me.normals_split_custom_set_from_vertices((nr * FLIP).tolist())
        S.collection.objects.link(bpy.data.objects.new(n, me))
    d, names, head, _ = figure(name)
    z = np.load(os.path.join(WORK, name + "_final.npz"))
    painted = os.path.join(OUT, "T_Web%s_Head_BC.png" % name)
    look = {"Gold": ((0.9, 0.65, 0.25), 0.3, 1.0), "Bronze": ((0.9, 0.65, 0.25), 0.3, 1.0), "Iron": ((0.35, 0.35, 0.36), 0.35, 1.0)}
    mats = [mat(n, tex=painted) if n == "Skin_Head" and os.path.exists(painted) else mat(n, *look.get(n, ((0.45, 0.33, 0.27),))) for n in names]
    keep = ~np.isin(d["m"], [i for i, n in enumerate(names) if n.split("_")[0] in ("EyeShell", "EyeEdge", "Eyelashes", "Saliva")])
    mesh("figure", d["p"], d["t"][keep], d["uv"][keep], mats, d["m"][keep])
    c = z["c%s" % level]
    tint = np.where(c[:, 3:] > 0.5, np.array([0.058, 0.023, 0.012]), np.array([0.42, 0.02, 0.016])) * c[:, :1]
    hair = mat("hair")
    vc = hair.node_tree.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "C"
    hair.node_tree.links.new(vc.outputs[0], next(q for q in hair.node_tree.nodes if q.type == "BSDF_PRINCIPLED").inputs["Base Color"])
    t = z["t%s" % level]
    mesh("hair", z["p%s" % level], t, z["uv%s" % level][t], [hair], nr=z["n%s" % level], col=np.c_[tint, np.ones(len(c))])
    S.render.engine = "CYCLES"
    S.cycles.samples, S.cycles.device = 24, "CPU"
    S.render.resolution_x, S.render.resolution_y = 900, 960
    S.view_settings.view_transform = "Standard"
    S.world = bpy.data.worlds.new("w")
    S.world.color = (0.5, 0.55, 0.6)
    sun = bpy.data.objects.new("s", bpy.data.lights.new("s", "SUN"))
    sun.data.energy = 4
    sun.rotation_euler = (math.radians(50), 0, math.radians(-40))
    S.collection.objects.link(sun)
    cam = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    cam.data.angle = math.radians(24)
    S.collection.objects.link(cam)
    S.camera = cam
    at = Vector(head * FLIP / 100) + Vector((0, 0, 0.07))
    for v, q in dict(front=(0, -1, 0.02), three_quarter=(0.72, -0.72, 0.05), side=(1, 0, 0), back=(0, 1, 0.05)).items():
        q = Vector(q).normalized()
        cam.location, cam.rotation_euler = at + q, (-q).to_track_quat("-Z", "Y").to_euler()
        S.render.filepath = os.path.join(out, "preview_%s_level%s_%s.png" % (name, level, v))
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:]
    if a[0] == "preview":
        preview(*a[1:])
    else:
        for what in a[1:]:
            {"prepare": prepare, "move": move, "finish": finish, "check": check}[a[0]](what)
