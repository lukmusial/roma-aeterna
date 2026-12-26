"""Mesh hair for the browser version's figures (web only): the mobile renderer draws no strand grooms.

    tools/web_hair.sh                           runs every step (export, ribbons, levels of detail, checks, import)
    COLOSSEUM_WEB_HAIR=export|import|dress UnrealEditor-Cmd ... -run=pythonscript -script=ue/scripts/web_hair.py
    dress(actor subsystem)                      called by web_arch.py once the web map has its figures' web copies

tools/web_hair.py and blender/web_hair.py write assets/emperor/web_hair (not in the repository: made from the MetaHuman library's strands, usable
in Unreal projects only): per figure four levels of detail (SM_Web<name>_Hair_LOD<k>.fbx), the head's skin with the hair
painted in (T_Web<name>_Head_BC.png) and the shell's hair texture (T_Web<name>_Hair.png: red the shade, green the grey).
Everything goes to /Game/Web/Hair; no Mac map or asset refers to it.
"""

import os
import sys

import unreal

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
SRC = os.path.join(HERE, "..", "..", "assets", "emperor", "web_hair")
DEST = "/Game/Web/Hair"
EAL = unreal.EditorAssetLibrary
# figure -> its folder's skin (normal, roughness) and its hair: dark colour, grey colour (linear), from LIB_HAIR's
# melanin, redness and grey, set against the Mac's picture
FIGURES = {
    "Hadrian": dict(n="/Game/Emperor/Textures/T_Hadrian_Head_N", colour=(0.058, 0.023, 0.012), grey=(0.20, 0.16, 0.13)),
    "GuardA": dict(n="/Game/Guards/Textures/T_Head_N", colour=(0.055, 0.027, 0.015), grey=(0.20, 0.16, 0.13)),
    "GuardB": dict(n="/Game/Guards/Textures/T_Head_N", colour=(0.075, 0.034, 0.017), grey=(0.20, 0.16, 0.13)),
    # (the net fighter's: his skin has its scalp painted already; put on by GhostGladiator.cpp when the game runs)
    "Gladiator": dict(n=None, colour=(0.060, 0.030, 0.017), grey=(0.20, 0.16, 0.13)),
}
ROUGH = "/Game/Figures/Textures/T_Head_R"
CREST = (0.30, 0.012, 0.010)
# levels of detail: the part of the screen's height the hair's sphere fills when the next one takes over
SCREEN = (1.0, 0.21, 0.08, 0.035)


def log(m):
    unreal.log_warning("[colosseum] web hair: " + m)


def _texture(name, linear):
    import emperor as E

    t = E.run_import(os.path.join(SRC, name + ".png"), DEST, name)[0]
    t.set_editor_property("lod_group", unreal.TextureGroup.TEXTUREGROUP_CHARACTER)
    if linear:
        t.set_editor_property("compression_settings", unreal.TextureCompressionSettings.TC_MASKS)
        t.set_editor_property("srgb", False)
    EAL.save_loaded_asset(t)
    return t


def _material():
    """Opaque, two-sided, one texture: colour = lerp(dark, grey, green) x red, of the texture times the vertex colour. The
    normals point away from the head on both faces of a ribbon (the two-sided flip undone)."""
    import emperor as E

    g = E.Graph(DEST + "/M_WebHair")
    U, mul = unreal, unreal.MaterialExpressionMultiply
    g.m.set_editor_property("two_sided", True)
    t = g.tex("Hair", unreal.load_asset(DEST + "/T_WebHadrian_Hair"), -900, 0)
    v = g.node(U.MaterialExpressionVertexColor, -900, 300)
    shade = g.op(mul, g.op(mul, t, v, -650, 0, ao="R", bo="R"), g.scalar("Gain", 1.0, -650, 120), -500, 0)
    grey = g.node(U.MaterialExpressionSaturate, -500, 200)
    g.link(g.op(U.MaterialExpressionAdd, t, v, -650, 200, ao="G", bo="G"), "", grey, "")
    c = g.lerp(g.vector("Dark", (0.058, 0.026, 0.014, 1), -650, -400), g.vector("Grey", (0.20, 0.16, 0.13, 1), -650, -200), grey, -350, -200)
    # (alpha: 0 on a helmet's crest)
    crest = g.lerp(g.vector("Crest", CREST + (1,), -500, -600), c, v, -250, -350)
    g.link(v, "A", crest, "Alpha")
    g.out(g.op(mul, crest, shade, -150, -100), "", "BASE_COLOR")
    g.out(g.scalar("Roughness", 0.42, -150, 100), "", "ROUGHNESS")
    # (blue: 1 on the ribbons, 0 on the shell under them, which takes no highlight)
    g.out(g.op(mul, g.op(mul, g.scalar("Specular", 0.5, -500, 250), v, -350, 250, bo="B"), shade, -150, 250), "", "SPECULAR")
    up = g.node(U.MaterialExpressionConstant3Vector, -350, 400, constant=U.LinearColor(0, 0, 1, 0))
    g.out(g.op(mul, up, g.node(U.MaterialExpressionTwoSidedSign, -350, 500), -150, 400), "", "NORMAL")
    m = g.done()
    m.set_editor_property("used_with_skeletal_mesh", False)
    EAL.save_loaded_asset(m)
    return m


def _instance(name, parent, tex, dark, grey):
    mel, at = unreal.MaterialEditingLibrary, unreal.AssetToolsHelpers.get_asset_tools()
    path = "%s/%s" % (DEST, name)
    if EAL.does_asset_exist(path):
        EAL.delete_asset(path)
    mi = at.create_asset(name, DEST, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    mel.set_material_instance_parent(mi, parent)
    mel.set_material_instance_texture_parameter_value(mi, "Hair", tex)
    mel.set_material_instance_vector_parameter_value(mi, "Dark", unreal.LinearColor(*dark, 1))
    mel.set_material_instance_vector_parameter_value(mi, "Grey", unreal.LinearColor(*grey, 1))
    EAL.save_loaded_asset(mi)
    return mi


def _mesh(name, mat):
    import emperor as E

    o = E.fbx_options("static")
    s = o.get_editor_property("static_mesh_import_data")
    s.set_editor_property("vertex_color_import_option", unreal.VertexColorImportOption.REPLACE)
    s.set_editor_property("normal_import_method", unreal.FBXNormalImportMethod.FBXNIM_IMPORT_NORMALS)
    s.set_editor_property("generate_lightmap_u_vs", False)
    s.set_editor_property("auto_generate_collision", False)
    s.set_editor_property("remove_degenerates", False)
    base = os.path.join(SRC, "SM_Web%s_Hair_LOD%%d.fbx" % name)
    sm = [a for a in E.run_import(base % 0, DEST, "SM_Web%s_Hair" % name, o) if isinstance(a, unreal.StaticMesh)][0]
    # (a commandlet has no editor subsystem to give: one made on the spot works)
    sub = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem) or unreal.StaticMeshEditorSubsystem()
    for k in range(1, len(SCREEN)):
        lod = [a for a in E.run_import(base % k, DEST + "/Tmp", "SM_Lod%d" % k, o) if isinstance(a, unreal.StaticMesh)][0]
        if sub.set_lod_from_static_mesh(sm, k, lod, 0, True) != k:
            raise RuntimeError("no level %d for %s" % (k, name))
    for k in range(len(SCREEN)):
        b = sub.get_lod_build_settings(sm, k)
        for prop, val in (
            ("recompute_normals", False),
            ("recompute_tangents", True),
            ("generate_lightmap_u_vs", False),
            ("remove_degenerates", False),
            ("use_full_precision_u_vs", False),
        ):
            b.set_editor_property(prop, val)
        sub.set_lod_build_settings(sm, k, b)
    sm.set_editor_property("light_map_resolution", 4)
    sub.set_lod_screen_sizes(sm, list(SCREEN))
    slots = []
    for st in sm.get_editor_property("static_materials"):
        st.set_editor_property("material_interface", mat)
        slots.append(st)
    sm.set_editor_property("static_materials", slots)
    EAL.save_loaded_asset(sm)
    log("%s: triangles %s" % (sm.get_name(), [sm.get_num_triangles(k) for k in range(sub.get_lod_count(sm))]))
    return sm


def assets(names):
    """imports the figures' hair to /Game/Web/Hair"""
    import emperor as E

    if EAL.does_directory_exist(DEST):
        EAL.delete_directory(DEST)
    unreal.SystemLibrary.execute_console_command(None, "Interchange.FeatureFlags.Import.FBX 0")
    try:
        tex = {n: (_texture("T_Web%s_Hair" % n, True), _texture("T_Web%s_Head_BC" % n, False) if FIGURES[n]["n"] else None) for n in names}
        m = _material()
        for n in names:
            f = FIGURES[n]
            if f["n"]:
                E.skin("%s/M_Web%s_SkinHead" % (DEST, n), tex[n][1], unreal.load_asset(f["n"]), unreal.load_asset(ROUGH))
            _mesh(n, _instance("MI_Web%s_Hair" % n, m, tex[n][0], f["colour"], f["grey"]))
    finally:
        unreal.SystemLibrary.execute_console_command(None, "Interchange.FeatureFlags.Import.FBX 1")
    EAL.delete_directory(DEST + "/Tmp")


def has(name):
    return EAL.does_asset_exist("%s/SM_Web%s_Hair" % (DEST, name))


def skin_material(name):
    """the web's head skin, with the hair painted in, or None"""
    return unreal.load_asset("%s/M_Web%s_SkinHead" % (DEST, name)) if has(name) else None


def place(actors, figure, name):
    """the figure's mesh hair on its head bone, as an actor attached to it (AColosseumFigure hides it with the figure)"""
    body = figure.get_component_by_class(unreal.SkeletalMeshComponent)
    sk = body.get_editor_property("skeletal_mesh_asset")
    pose = unreal.AnimPoseExtensions.get_reference_pose(sk.get_editor_property("skeleton"))
    rest = unreal.AnimPoseExtensions.get_ref_bone_pose(pose, "head", unreal.AnimPoseSpaces.WORLD)
    a = actors.spawn_actor_from_class(unreal.StaticMeshActor, figure.get_actor_location(), figure.get_actor_rotation())
    a.set_actor_label("Figure_%s_WebHair" % name)
    c = a.get_component_by_class(unreal.StaticMeshComponent)
    c.set_editor_property("mobility", unreal.ComponentMobility.MOVABLE)
    c.set_static_mesh(unreal.load_asset("%s/SM_Web%s_Hair" % (DEST, name)))
    c.set_editor_property("use_default_collision", False)
    c.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
    if not a.attach_to_actor(
        figure, "head", unreal.AttachmentRule.SNAP_TO_TARGET, unreal.AttachmentRule.SNAP_TO_TARGET, unreal.AttachmentRule.SNAP_TO_TARGET, False
    ):
        raise RuntimeError("web hair not attached: " + name)
    c.set_relative_transform(rest.inverse(), False, False)  # the mesh is modelled in the body's space at rest
    log("%s: mesh hair on the head bone, rest %s" % (name, rest.translation))
    return a


def dress(actors):
    """The loaded web map's figures (those on web copies, /Game/Web) get their hair, and their web copies the head skin with the
    hair painted in; an earlier run's is taken away first. A figure without mesh hair stays bald, and the log says so."""
    n = 0
    all_actors = list(actors.get_all_level_actors())
    for a in all_actors:
        if a.get_actor_label().endswith("_WebHair"):
            actors.destroy_actor(a)
    for a in all_actors:
        body = a.get_component_by_class(unreal.SkeletalMeshComponent) if a and a.get_class().get_name() == "ColosseumFigure" else None
        sk = body.get_editor_property("skeletal_mesh_asset") if body else None
        if sk is None or not sk.get_path_name().startswith("/Game/Web/"):
            continue
        name = sk.get_name()[len("SK_") :]
        if not has(name):
            log("no mesh hair for %s: run colosseum/tools/web_hair.sh" % name)
            continue
        slots = []
        for sm in sk.get_editor_property("materials"):
            if str(sm.get_editor_property("material_slot_name")) == "Skin_Head":
                sm.set_editor_property("material_interface", skin_material(name))
            slots.append(sm)
        sk.set_editor_property("materials", slots)
        EAL.save_loaded_asset(sk, False)
        place(actors, a, name)
        n += 1
    return n


def dress_map():
    """dress() on the web map as it stands, without the rest of web_arch.py"""
    web_map = "/Game/Web/Maps/Past"
    world = unreal.EditorLoadingAndSavingUtils.load_map(web_map)
    n = dress(unreal.get_editor_subsystem(unreal.EditorActorSubsystem))
    if not n or not unreal.EditorLoadingAndSavingUtils.save_map(world, web_map):
        raise RuntimeError("%d figures dressed, %s not saved" % (n, web_map))
    log("%s: %d figures with mesh hair" % (web_map, n))


def export():
    """the strands, the heads they were made on and the figures' own meshes, to assets/emperor/web_hair/work"""
    import crowd_grooms as cg
    import emperor as E

    out = os.path.abspath(os.path.join(SRC, "work"))
    os.makedirs(out, exist_ok=True)
    want = []
    for figure, grooms in E.LIB_GROOMS.items():
        for kind, name, style in grooms:
            if style != "fuzz" and (kind, name) not in want:
                want.append((kind, name))
    cg.GROOMS = tuple(want)
    cg.export_lib(out)
    for path in ("/Game/Emperor/SK_Hadrian", "/Game/Guards/SK_GuardA", "/Game/Guards/SK_GuardB", "/Game/Runtime/Gladiators/SK_Gladiator"):
        m = unreal.load_asset(path)
        t = unreal.AssetExportTask()
        t.set_editor_properties(
            dict(object=m, filename=os.path.join(out, m.get_name() + ".fbx"), automated=True, prompt=False, replace_identical=True,
                 exporter=unreal.SkeletalMeshExporterFBX())
        )
        if not unreal.Exporter.run_asset_export_task(t):
            raise RuntimeError("not exported: " + path)
    own = [("/Game/Guards/Grooms/GR_Guard%s_%s" % (f, g), "Guard%s_%s" % (f, g)) for f in "AB" for g in ("Hair", "Crest")]
    own += [("/Game/Runtime/Gladiators/Look/GR_Glad_" + g, "Glad_" + g) for g in ("Hair", "Brows")]
    for path, name in own:
        log("%s: %s strands" % (name, unreal.ColosseumGroomExport.export_groom_strands(unreal.load_asset(path), os.path.join(out, name + ".cgs"))))


STEP = os.environ.get("COLOSSEUM_WEB_HAIR", "")
if STEP == "export":
    export()
elif STEP == "import":
    assets([n for n in FIGURES if os.path.exists(os.path.join(SRC, "SM_Web%s_Hair_LOD0.fbx" % n))])
elif STEP == "dress":
    dress_map()
if STEP:
    log("done: " + STEP)
