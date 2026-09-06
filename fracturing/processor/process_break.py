import argparse, os
import logging

import trimesh
import numpy as np
import pymeshfix
from trimesh import boolean
from scipy.spatial import cKDTree as KDTree

import processor.errors as errors
import processor.logger as logger


def repair_self_intersection(m):
    """Repair a fractured output without relying on the obsolete PyMesh API."""
    m = m.copy()
    faces = np.asarray(m.faces)
    if len(faces):
        edge_a = m.vertices[faces[:, 1]] - m.vertices[faces[:, 0]]
        edge_b = m.vertices[faces[:, 2]] - m.vertices[faces[:, 0]]
        nondegenerate = np.linalg.norm(np.cross(edge_a, edge_b), axis=1) > 1e-12
        _, unique_indices = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
        unique = np.zeros(len(faces), dtype=bool)
        unique[unique_indices] = True
        m.update_faces(nondegenerate & unique)
    m.remove_unreferenced_vertices()
    m.fill_holes()
    m.fix_normals()
    if m.is_watertight:
        return m

    fixer = pymeshfix.MeshFix(m.vertices, m.faces)
    fixer.repair(joincomp=True, remove_smallest_components=False)
    if hasattr(fixer, "return_arrays"):
        vertices, faces = fixer.return_arrays()
    else:
        vertices = next(
            getattr(fixer, name, None)
            for name in ("v", "points", "vertices")
            if getattr(fixer, name, None) is not None
        )
        faces = next(
            getattr(fixer, name, None)
            for name in ("f", "faces", "triangles")
            if getattr(fixer, name, None) is not None
        )
    repaired = trimesh.Trimesh(vertices, faces, process=True)
    repaired.remove_unreferenced_vertices()
    repaired.fix_normals()
    return repaired


def paint_mesh(mesh_from, mesh_to, vertex_inds):
    """Transfer vertex colors from one mesh to another"""
    # Vertices to transfer color to
    vertices = mesh_to.vertices[vertex_inds, :]

    # Find their nearest neighbor on source mesh
    _, v_idx = KDTree(mesh_from.vertices).query(vertices)

    # Standin color is white, opaque
    mesh_to.visual.vertex_colors = (
        np.ones((mesh_to.vertices.shape[0], 4)).astype(np.uint8) * 255
    )

    # Transfer the colors
    mesh_to.visual.vertex_colors[vertex_inds, :] = mesh_from.visual.vertex_colors[
        v_idx, :
    ]


def intersect_mesh(a, b, sig=5):
    """mask of vertices that a shares with b"""
    av = [frozenset(np.round(v, sig)) for v in a]
    bv = set([frozenset(np.round(v, sig)) for v in b])
    return np.asarray(list(map(lambda v: v in bv, av)))


def compute_break_percent(gt_restoration, gt_complete, method="volume"):
    """Compute the percent of an object removed by a break"""

    if method == "volume":
        return gt_restoration.volume / gt_complete.volume
    elif method == "surface_area":
        return (
            intersect_mesh(gt_complete.vertices, gt_restoration.vertices).sum()
            / gt_complete.vertices.shape[0]
        )
    else:
        raise RuntimeError("Unknown method {}".format(method))


def compute_tool_surface_percent(complete_mesh, replicator):
    """Estimate original surface area covered by a shallow projected patch."""
    face_centers = complete_mesh.triangles_center
    surface_point = np.asarray(replicator["surface_point"])
    frame = np.asarray(replicator["defect_frame"])
    scale = float(replicator["defect_scale"])
    tangent_scale = np.asarray(replicator["tangent_scale"])
    local = (face_centers - surface_point) @ frame
    radius = np.array([scale * tangent_scale[0], scale * tangent_scale[1]])
    radial_distance = (local[:, :2] / radius) ** 2
    # Project onto the local tangent plane; curvature should not make a visible
    # patch fail the area target merely because its face centers are offset in Z.
    covered = radial_distance.sum(axis=1) <= 1.0
    if not np.any(covered):
        return 0.0
    return float(complete_mesh.area_faces[covered].sum() / complete_mesh.area)


def _smooth_vertex_displacement(mesh, displacement, iterations=4):
    """Turn per-vertex random displacement into a continuous deformation field."""
    smoothed = np.asarray(displacement, dtype=float).copy()
    neighbors = mesh.vertex_neighbors
    for _ in range(iterations):
        next_values = smoothed.copy()
        for index, adjacent in enumerate(neighbors):
            if adjacent:
                next_values[index] = 0.5 * smoothed[index] + 0.5 * smoothed[list(adjacent)].mean(axis=0)
        smoothed = next_values
    return smoothed


def break_mesh(
    mesh,
    offset=0.0,
    rand_translation=0.02,
    noise=0.001,
    defect_min_scale=0.10,
    defect_max_scale=0.40,
    defect_min_depth=0.004,
    defect_max_depth=0.018,
    defect_penetration=0.10,
    surface_region="cranial_vault",
    region_height_min=0.58,
    region_front_axis="y",
    region_front_side="min",
    region_front_margin=0.45,
    region_front_normal_limit=0.10,
    region_hull_clearance=0.035,
    region_downward_normal_limit=0.10,
    defect_subdivisions=5,
    defect_aspect_min=0.30,
    defect_aspect_max=0.80,
    replicator=None,
    return_tool=False,
):
    """
    Break an object and return the broken and restoration objects.
    Returns a dictionary that can be used to replicate the break exactly.
    """

    if replicator is None:
        replicator = {}

    # Use a shallow, irregular patch aligned to a sampled surface normal.
    tool_type = replicator.setdefault("tool_type", int(np.random.randint(0, 3)))
    tool = trimesh.creation.icosphere(
        subdivisions=defect_subdivisions + tool_type // 2, radius=1.0
    )
    random_disjoint = replicator.setdefault(
        "random_disjoint", np.random.random(tool.vertices.shape)
    )
    tool.vertices += _smooth_vertex_displacement(tool, random_disjoint - 0.5) * 0.04

    scale = replicator.setdefault(
        "defect_scale", float(np.random.uniform(defect_min_scale, defect_max_scale))
    )
    tangent_scale = replicator.setdefault(
        "tangent_scale",
        np.asarray([1.0, np.random.uniform(defect_aspect_min, defect_aspect_max)]),
    )
    depth = replicator.setdefault(
        "defect_depth", float(np.random.uniform(defect_min_depth, defect_max_depth))
    )
    face_candidates = np.arange(len(mesh.faces))
    if surface_region in ("top_sides", "cranial_vault"):
        centroids = mesh.triangles_center
        bounds_min, bounds_max = mesh.bounds
        normalized_height = (centroids[:, 2] - bounds_min[2]) / max(
            bounds_max[2] - bounds_min[2], 1e-12
        )
        face_candidates = face_candidates[
            (normalized_height >= region_height_min)
            & (mesh.face_normals[:, 2] >= region_downward_normal_limit)
        ]
    if surface_region == "cranial_vault":
        axis_index = {"x": 0, "y": 1}[region_front_axis]
        normalized_front = (centroids[:, axis_index] - bounds_min[axis_index]) / max(
            bounds_max[axis_index] - bounds_min[axis_index], 1e-12
        )
        if region_front_side == "max":
            face_candidates = face_candidates[normalized_front[face_candidates] <= 1.0 - region_front_margin]
            # Facial bones are often high enough to pass the height test, but
            # their outward normals still point toward the front of the skull.
            face_candidates = face_candidates[
                mesh.face_normals[face_candidates, axis_index]
                <= region_front_normal_limit
            ]
        else:
            face_candidates = face_candidates[normalized_front[face_candidates] >= region_front_margin]
            face_candidates = face_candidates[
                mesh.face_normals[face_candidates, axis_index]
                >= -region_front_normal_limit
            ]

        try:
            hull = mesh.convex_hull
            _, distances, _ = trimesh.proximity.closest_point(hull, centroids[face_candidates])
            face_candidates = face_candidates[distances <= region_hull_clearance]
        except (ImportError, RuntimeError, ValueError):
            logging.warning("Unable to compute convex-hull region mask; using coordinate mask only")
        if len(face_candidates) == 0:
            raise errors.MeshBreakMaxRetriesError
    face_index = replicator.setdefault(
        "face_index", int(np.random.choice(face_candidates))
    )
    face = mesh.faces[face_index]
    barycentric = replicator.setdefault("barycentric", np.random.dirichlet([1.5, 1.5, 1.5]))
    surface_point = np.sum(mesh.vertices[face] * barycentric[:, None], axis=0)
    normal = np.array(mesh.face_normals[face_index], dtype=float, copy=True)
    normal /= max(np.linalg.norm(normal), 1e-12)

    # Repaired meshes can contain locally reversed face winding. Ensure the
    # tool is placed on the interior side of the selected surface.
    probe_distance = max(depth * 0.5, 0.002)
    try:
        inside_probe = bool(mesh.contains([surface_point - normal * probe_distance])[0])
        outside_probe = bool(mesh.contains([surface_point + normal * probe_distance])[0])
        if not inside_probe and outside_probe:
            normal *= -1.0
    except (ImportError, RuntimeError, ValueError):
        if np.dot(surface_point - mesh.centroid, normal) < 0:
            normal *= -1.0
    replicator.setdefault("surface_point", surface_point)
    replicator.setdefault("surface_normal", normal)

    reference = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(reference, normal)) > 0.85:
        reference = np.array([0.0, 1.0, 0.0])
    tangent_a = reference - normal * np.dot(reference, normal)
    tangent_a /= max(np.linalg.norm(tangent_a), 1e-12)
    tangent_b = np.cross(normal, tangent_a)
    frame = np.column_stack((tangent_a, tangent_b, normal))
    angle = float(replicator.setdefault("tangent_rotation", np.random.uniform(-np.pi, np.pi)))
    cos_angle, sin_angle = np.cos(angle), np.sin(angle)
    rotated_a = tangent_a * cos_angle + tangent_b * sin_angle
    rotated_b = -tangent_a * sin_angle + tangent_b * cos_angle
    frame = np.column_stack((rotated_a, rotated_b, normal))
    replicator.setdefault("defect_frame", frame)

    vertices = tool.vertices * np.array([scale * tangent_scale[0], scale * tangent_scale[1], depth])
    vertices = vertices @ frame.T
    vertices += surface_point - normal * depth * defect_penetration - normal * offset
    if noise:
        vertices += _smooth_vertex_displacement(
            tool, np.random.random(vertices.shape) - 0.5
        ) * noise * scale / 0.05

    tool = trimesh.Trimesh(vertices=vertices, faces=tool.faces, process=True)
    broken = boolean.difference([mesh, tool], engine="manifold")
    restoration = boolean.intersection([mesh, tool], engine="manifold")
    if return_tool:
        return broken, restoration, replicator, tool
    return broken, restoration, replicator


def breaker(
    f_in,
    f_out,
    f_restoration=False,
    f_tool=False,
    export_color=False,
    export_normals=False,
    validate=True,
    save_meta=False,
    max_break=0.5,
    min_break=0.3,
    num_components=1,
    max_overall_retries=20,
    max_single_retries=8,
    break_method="surface-area",
    defect_min_scale=0.10,
    defect_max_scale=0.40,
    defect_min_depth=0.004,
    defect_max_depth=0.018,
    defect_penetration=0.10,
    surface_region="cranial_vault",
    region_height_min=0.58,
    region_front_axis="y",
    region_front_side="min",
    region_front_margin=0.45,
    region_front_normal_limit=0.10,
    region_hull_clearance=0.035,
    region_downward_normal_limit=0.10,
    defect_subdivisions=5,
    defect_aspect_min=0.30,
    defect_aspect_max=0.80,
    overwrite=False,
):

    assert max_break > min_break
    assert break_method in ["surface-area", "volume", "combined"]

    # Break parameters
    offset = 0.0
    refinement_offset = 0.01
    refinement_decay = 0.90

    # Load the mesh
    tri_mesh_in = trimesh.load(f_in)
    mesh_in = tri_mesh_in

    # Make sure mesh is closed
    if not mesh_in.is_watertight:
        raise errors.MeshNotClosedError

    num_test_components = num_components
    if num_components is None:
        num_test_components = 0

    cur_retry = 0
    while cur_retry < max_overall_retries:
        logging.debug("== Restarting fracture ... ==")

        # Break for the first time
        mesh_out, rmesh_out, replicator, mesh_tool = break_mesh(
            mesh_in,
            replicator=None,
            offset=0.0 if break_method == "surface-area" else offset,
            defect_min_scale=defect_min_scale,
            defect_max_scale=defect_max_scale,
            defect_min_depth=defect_min_depth,
            defect_max_depth=defect_max_depth,
            defect_penetration=defect_penetration,
            surface_region=surface_region,
            region_height_min=region_height_min,
            region_front_axis=region_front_axis,
            region_front_side=region_front_side,
            region_front_margin=region_front_margin,
            region_front_normal_limit=region_front_normal_limit,
            region_hull_clearance=region_hull_clearance,
            region_downward_normal_limit=region_downward_normal_limit,
            defect_subdivisions=defect_subdivisions,
            defect_aspect_min=defect_aspect_min,
            defect_aspect_max=defect_aspect_max,
            return_tool=True,
        )

        # Check to make sure enough of the object was removed
        for itr in range(max_single_retries):
            if break_method == "surface-area":
                amount_removed_vol = min_break
                amount_removed_sa = compute_tool_surface_percent(mesh_in, replicator)
            else:
                amount_removed_vol = compute_break_percent(
                    rmesh_out, mesh_in, method="volume"
                )
                amount_removed_sa = compute_break_percent(
                    rmesh_out, mesh_in, method="surface_area"
                )
            mesh_num_components = len(mesh_out.split(only_watertight=False))
            rmesh_num_components = len(rmesh_out.split(only_watertight=False))

            # trimesh.Trimesh(mesh_tool.vertices, mesh_tool.faces).export("tool_{}.obj".format(itr))

            # Print debug information
            logging.debug("Removed {}%% volume".format(round(amount_removed_vol, 3)))
            logging.debug(
                "Removed {}%% surface_area".format(round(amount_removed_sa, 3))
            )
            logging.debug("Broken has {} components".format(mesh_num_components))
            logging.debug("Restoration has {} components".format(rmesh_num_components))
            logging.debug("Replicator tool_type: {}".format(replicator["tool_type"]))
            logging.debug(
                "Defect scale: {}".format(replicator["defect_scale"])
            )
            logging.debug("Defect depth: {}".format(replicator["defect_depth"]))

            # Force the surface area condition to be satisfied
            if break_method == "volume":
                amount_removed_sa = min_break

            # Force the components condition to be satisfied
            if num_components is None:
                rmesh_num_components = num_test_components

            # Adjust the location of the tool
            if (
                (amount_removed_vol < min_break)
                or (amount_removed_sa < min_break)
                or (rmesh_num_components < num_test_components)
            ):
                if break_method == "surface-area":
                    logging.debug("Increasing tangent defect footprint")
                    replicator["defect_scale"] = min(
                        replicator["defect_scale"] * 1.20,
                        defect_max_scale,
                    )
                else:
                    logging.debug("Moving defect deeper into the surface")
                    offset += refinement_offset * (refinement_decay**itr)
            elif (
                (amount_removed_vol > max_break)
                or (amount_removed_sa > max_break)
                or (rmesh_num_components > num_test_components)
            ):
                if break_method == "surface-area":
                    logging.debug("Decreasing tangent defect footprint")
                    replicator["defect_scale"] = max(
                        replicator["defect_scale"] * 0.85,
                        defect_min_scale,
                    )
                else:
                    logging.debug("Moving defect outward from the surface")
                    offset -= refinement_offset * (refinement_decay**itr)
            else:
                break

            # Retry the break
            mesh_out, rmesh_out, replicator, mesh_tool = break_mesh(
                mesh_in,
                replicator=replicator,
                offset=0.0 if break_method == "surface-area" else offset,
                defect_min_scale=defect_min_scale,
                defect_max_scale=defect_max_scale,
                defect_min_depth=defect_min_depth,
                defect_max_depth=defect_max_depth,
                defect_penetration=defect_penetration,
                surface_region=surface_region,
                region_height_min=region_height_min,
                region_front_axis=region_front_axis,
                region_front_side=region_front_side,
                region_front_margin=region_front_margin,
                region_front_normal_limit=region_front_normal_limit,
                region_hull_clearance=region_hull_clearance,
                region_downward_normal_limit=region_downward_normal_limit,
                defect_subdivisions=defect_subdivisions,
                defect_aspect_min=defect_aspect_min,
                defect_aspect_max=defect_aspect_max,
                return_tool=True,
            )
        else:
            logging.debug(
                "Failed {} times, re-randomizing tool".format(max_single_retries)
            )
            cur_retry += 1
            continue

        # Perform output validation
        if validate:
            # We removed all of the vertices, or no vertices
            if (len(mesh_out.vertices) == 0) or (
                len(mesh_out.vertices) == len(mesh_in.vertices)
            ):
                cur_retry += 1
                logging.debug("Mesh validation failed, all or no vertices removed")
                continue

            # Reject a fully internal tool that creates no observable exterior cut.
            elif (
                len(mesh_out.faces) == len(mesh_in.faces)
                or np.isclose(mesh_out.area, mesh_in.area, rtol=1e-5, atol=1e-8)
            ):
                cur_retry += 1
                logging.debug("Mesh validation failed, no visible exterior change")
                continue

            # This shouldn't happen
            elif (
                (not mesh_out.is_watertight)
                or (not rmesh_out.is_watertight)
            ):
                cur_retry += 1
                logging.debug("Mesh validation failed, result is not waterproof")
                continue

        break

    # If we've completed the while loop then this mesh cant be broken
    else:
        raise errors.MeshBreakMaxRetriesError

    logging.debug(
        "Successfully removed {}%% volume".format(round(amount_removed_vol, 3))
    )
    logging.debug(
        "Successfully removed {}%% surface_area".format(round(amount_removed_sa, 3))
    )
    logging.debug("Broken has {} components".format(mesh_num_components))
    logging.debug("Restoration has {} components".format(rmesh_num_components))
    logging.debug("Broken has {} vertices".format(mesh_out.vertices.shape[0]))
    logging.debug("Restoration has {} vertices".format(rmesh_out.vertices.shape[0]))

    # Save metadata
    if save_meta:
        fracture_inds = np.logical_not(
            intersect_mesh(mesh_out.vertices, mesh_in.vertices)
        )
        f_meta = os.path.splitext(f_out)[0] + ".npz"
        if overwrite or not os.path.exists(f_meta):
            logging.debug("Saving metadata to: {}".format(f_meta))
            np.savez_compressed(
                f_meta,
                fracture_vertices=mesh_out.vertices[fracture_inds, :],
                **replicator,
            )
        else:
            return

    # Save the broken object
    tri_mesh_out_b = trimesh.Trimesh(vertices=mesh_out.vertices, faces=mesh_out.faces)
    if not tri_mesh_out_b.is_watertight:
        tri_mesh_out_b = repair_self_intersection(tri_mesh_out_b)
    if export_color:
        paint_mesh(
            tri_mesh_in,
            tri_mesh_out_b,
            intersect_mesh(tri_mesh_out_b.vertices, tri_mesh_in.vertices),
        )
    if export_normals:
        tri_mesh_out_b.vertex_normals
    if overwrite or not os.path.exists(f_out):
        logging.debug("Saving broken to: {}".format(f_out))
        tri_mesh_out_b.export(f_out)
    else:
        return

    # Save the restoration object
    if f_restoration:
        tri_mesh_out_r = trimesh.Trimesh(
            vertices=rmesh_out.vertices, faces=rmesh_out.faces
        )
        if not tri_mesh_out_r.is_watertight:
            tri_mesh_out_r = repair_self_intersection(tri_mesh_out_r)
        if export_color:
            paint_mesh(
                tri_mesh_in,
                tri_mesh_out_r,
                intersect_mesh(tri_mesh_out_r.vertices, tri_mesh_in.vertices),
            )
        if export_normals:
            tri_mesh_out_r.vertex_normals

        if overwrite or not os.path.exists(f_restoration):
            logging.debug("Saving restoration to: {}".format(f_restoration))
            tri_mesh_out_r.export(f_restoration)
        else:
            return

    # Save the restoration object
    if f_tool:
        tri_mesh_out_tool = trimesh.Trimesh(
            vertices=mesh_tool.vertices, faces=mesh_tool.faces
        )
        if not tri_mesh_out_tool.is_watertight:
            tri_mesh_out_tool = repair_self_intersection(tri_mesh_out_tool)
        if export_normals:
            tri_mesh_out_tool.vertex_normals

        if overwrite or not os.path.exists(f_tool):
            logging.debug("Saving tool to: {}".format(f_tool))
            tri_mesh_out_tool.export(f_tool)
        else:
            return


def process(
    obj,
    num_results,
    overwrite,
    executor,
    args,
):

    handler_breaker = None
    break_func = breaker
    num_components = None

    for idx in range(num_results):
        f_in = obj.path_c()
        f_out = obj.path_b(idx)
        f_res = obj.path_r(idx)

        f_tool = False
        if args.use_tool:
            f_tool = obj.path_tool(idx)

        if args.break_handle:
            if handler_breaker is None:
                from processor.process_break_handle import breaker as handler_breaker
            if np.random.random(1) > 0.8:
                num_components = 1
                break_func = handler_breaker
            else:
                num_components = None
                break_func = breaker

        required_outputs = [f_out, f_res]
        if f_tool:
            required_outputs.append(f_tool)
        if os.path.exists(f_in) and (
            overwrite or not all(os.path.exists(path) for path in required_outputs)
        ):
            executor.graceful_submit(
                break_func,
                f_in=f_in,
                f_out=f_out,
                f_restoration=f_res,
                f_tool=f_tool,
                break_method=args.break_method,
                validate=True,
                max_break=args.max_break,
                min_break=args.min_break,
                num_components=num_components,
                max_overall_retries=20,
                max_single_retries=8,
                overwrite=overwrite,
                defect_min_scale=args.defect_min_scale,
                defect_max_scale=args.defect_max_scale,
                defect_min_depth=args.defect_min_depth,
                defect_max_depth=args.defect_max_depth,
                defect_penetration=args.defect_penetration,
                surface_region=args.surface_region,
                region_height_min=args.region_height_min,
                region_front_axis=args.region_front_axis,
                region_front_side=args.region_front_side,
                region_front_margin=args.region_front_margin,
                region_front_normal_limit=args.region_front_normal_limit,
                region_hull_clearance=args.region_hull_clearance,
                region_downward_normal_limit=args.region_downward_normal_limit,
                defect_subdivisions=args.defect_subdivisions,
                defect_aspect_min=args.defect_aspect_min,
                defect_aspect_max=args.defect_aspect_max,
            )


def validate_outputs(
    obj,
    num_results,
    args,
):
    outputs = []
    for idx in range(num_results):
        if not os.path.exists(obj.path_b(idx)):
            outputs.append(False)
            continue
        if not os.path.exists(obj.path_r(idx)):
            outputs.append(False)
            continue
        if args.use_tool:
            if not os.path.exists(obj.path_tool(idx)):
                outputs.append(False)
                continue
        outputs.append(True)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Breaks an object")
    parser.add_argument(dest="input", type=str, help="Path to the input file.")
    parser.add_argument(dest="output", type=str, help="Path to the output file.")
    parser.add_argument(
        "--restoration",
        "-r",
        type=str,
        default=False,
        help="Optionally output restoration shape.",
    )
    parser.add_argument(
        "--tool",
        type=str,
        default=False,
        help="Optionally output tool shape.",
    )
    parser.add_argument(
        "--export_color",
        default=False,
        action="store_true",
        help="Optionally remap the vertex texture attributes of the input mesh "
        + "to the broken and restoration shapes.",
    )
    parser.add_argument(
        "--export_normals",
        default=False,
        action="store_true",
        help="Force the normals to be genrated for the output shapes.",
    )
    parser.add_argument(
        "--skip_validate",
        "-v",
        action="store_false",
        help="If passed will skip checking if object is watertight.",
    )
    parser.add_argument(
        "--meta",
        "-m",
        action="store_true",
        help="If passed will store the fracture metadata in an npz file.",
    )
    parser.add_argument(
        "--max_break",
        type=float,
        default=1.0,
        help="Max amount of the object to remove (by volume).",
    )
    parser.add_argument(
        "--min_break",
        type=float,
        default=0.0,
        help="Min amount of the object to remove (by volume).",
    )
    parser.add_argument(
        "--num_components",
        type=int,
        default=1,
        help="Number of desired restoration components.",
    )
    parser.add_argument(
        "--max_single_retries",
        type=int,
        default=5,
        help="Number of times to adjust a tool when breaking.",
    )
    parser.add_argument(
        "--max_overall_retries",
        type=int,
        default=5,
        help="Number of times to retry a break from scratch.",
    )
    parser.add_argument(
        "--break_method",
        type=str,
        default="combined",
        help="Method to evaluate break by: [surface-area, volume, combined].",
    )
    parser.add_argument("--defect_min_scale", type=float, default=0.10)
    parser.add_argument("--defect_max_scale", type=float, default=0.40)
    parser.add_argument("--defect_min_depth", type=float, default=0.004)
    parser.add_argument("--defect_max_depth", type=float, default=0.018)
    parser.add_argument(
        "--surface_region",
        choices=["cranial_vault", "top_sides", "all"],
        default="cranial_vault",
    )
    parser.add_argument("--region_height_min", type=float, default=0.58)
    parser.add_argument("--region_front_axis", choices=["x", "y"], default="y")
    parser.add_argument("--region_front_side", choices=["min", "max"], default="min")
    parser.add_argument("--region_front_margin", type=float, default=0.45)
    parser.add_argument("--region_front_normal_limit", type=float, default=0.10)
    parser.add_argument("--region_hull_clearance", type=float, default=0.035)
    parser.add_argument("--region_downward_normal_limit", type=float, default=0.10)
    parser.add_argument(
        "--defect_subdivisions",
        type=int,
        default=5,
        help="Icosphere subdivisions for the defect tool; higher values are smoother but slower.",
    )
    parser.add_argument("--defect_penetration", type=float, default=0.10)
    parser.add_argument("--defect_aspect_min", type=float, default=0.40)
    parser.add_argument("--defect_aspect_max", type=float, default=1.00)
    parser.add_argument(
        "--no_overwrite",
        action="store_true",
        default=False,
        help="If passed, will not overwrite output files on disk.",
    )
    logger.add_logger_args(parser)
    args = parser.parse_args()
    logger.configure_logging(args)

    breaker(
        f_in=args.input,
        f_out=args.output,
        f_restoration=args.restoration,
        f_tool=args.tool,
        export_color=args.export_color,
        export_normals=args.export_normals,
        validate=args.skip_validate,
        save_meta=args.meta,
        max_break=args.max_break,
        min_break=args.min_break,
        num_components=args.num_components,
        max_overall_retries=args.max_overall_retries,
        max_single_retries=args.max_single_retries,
        break_method=args.break_method,
        defect_min_scale=args.defect_min_scale,
        defect_max_scale=args.defect_max_scale,
        defect_min_depth=args.defect_min_depth,
        defect_max_depth=args.defect_max_depth,
        defect_penetration=args.defect_penetration,
        surface_region=args.surface_region,
        region_height_min=args.region_height_min,
        region_front_axis=args.region_front_axis,
        region_front_side=args.region_front_side,
        region_front_margin=args.region_front_margin,
        region_front_normal_limit=args.region_front_normal_limit,
        region_hull_clearance=args.region_hull_clearance,
        region_downward_normal_limit=args.region_downward_normal_limit,
        defect_subdivisions=args.defect_subdivisions,
        defect_aspect_min=args.defect_aspect_min,
        defect_aspect_max=args.defect_aspect_max,
        overwrite=not args.no_overwrite,
    )
