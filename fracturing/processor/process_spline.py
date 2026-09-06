import os
import logging
import time

import trimesh
import numpy as np
import scipy.interpolate as interpolator
from sklearn.decomposition import PCA

from processor.process_sdf2 import compute_sdf
import processor.errors as errors


def points_maximal_orient(points):
    """Return the transformation matrix that orients a point set by its maximal dimensions"""
    pca = PCA(n_components=3)
    pca.fit(points)
    matrix = pca.components_
    return np.vstack(
        (
            np.hstack(
                (
                    np.expand_dims(
                        matrix[0, :], axis=1
                    ),  # X corresponds to largest component
                    np.expand_dims(matrix[1, :], axis=1),  #
                    np.expand_dims(
                        matrix[2, :], axis=1
                    ),  # Z corresponds to smallest component
                    np.zeros((3, 1)),
                )
            ),
            np.array([0, 0, 0, 1]),
        )
    ).T


def normalize_transform(v):
    """Return matrix that centers vertices"""
    return trimesh.transformations.translation_matrix(-v.mean(axis=0))


def points_transform_matrix(vs, mat):
    """Apply a transformation matrix to a set of points"""
    return np.dot(mat, np.hstack((vs, np.ones((vs.shape[0], 1)))).T).T[:, :3]


def intersect_mesh(a, b, sig=5):
    """mask of vertices that a shares with b"""
    av = [frozenset(np.round(v, sig)) for v in a]
    bv = set([frozenset(np.round(v, sig)) for v in b])
    return np.asarray(list(map(lambda v: v in bv, av)))


def get_faces_from_vertices(vertex_mask, faces, inclusive=False):
    """Get faces containting vertices"""
    vertex_index = set(np.nonzero(vertex_mask)[0])
    face_mask = np.zeros((faces.shape[0],))
    for idx, f in enumerate(faces):
        if inclusive:
            if f[0] in vertex_index and f[1] in vertex_index and f[2] in vertex_index:
                face_mask[idx] = 1
        else:
            if f[0] in vertex_index or f[1] in vertex_index or f[2] in vertex_index:
                face_mask[idx] = 1
    return face_mask.astype(bool)


def get_fracture_points(b, r):
    """Get points on the fracture"""
    vb, vr = b.vertices, r.vertices
    logging.debug(
        "Computing fracture points for meshes with size {} and {} ...".format(
            vb.shape[0], vr.shape[0]
        )
    )
    return intersect_mesh(vb, vr)


def plot_3d(f, inv_orienter, density=128, limit=0.5):
    x, y = np.meshgrid(
        np.linspace(-limit, limit, density),
        np.linspace(-limit, limit, density),
        indexing="xy",
    )
    x = x.flatten()
    y = y.flatten()

    z = f(x, y)

    pts = np.hstack(
        (
            np.expand_dims(x.flatten(), axis=1),
            np.expand_dims(y.flatten(), axis=1),
            np.expand_dims(z.flatten(), axis=1),
        )
    )

    return inv_orienter(pts)


def fit_3d(b, r, method="thin_plate", smoothing=0):
    # Get the fracture region
    frac_points = b.vertices[get_fracture_points(b, r), :]
    # assert frac_points.shape[0] > 200, "Too few fracture points"

    # Orient the fracture region and extract the corresponding matrix
    mat1 = normalize_transform(frac_points)
    norm_frac_points = points_transform_matrix(
        frac_points,
        mat1,
    )
    mat2 = points_maximal_orient(norm_frac_points)
    oriented_norm_frac_points = points_transform_matrix(
        norm_frac_points,
        mat2,
    )
    mat = mat2 @ mat1
    mat_inv = np.linalg.inv(mat)

    logging.debug(
        "Fitting {} spline RBF on {} fracture points ...".format(
            method, oriented_norm_frac_points.shape[0]
        )
    )

    fit_function = interpolator.Rbf(
        oriented_norm_frac_points[:, 0],
        oriented_norm_frac_points[:, 1],
        oriented_norm_frac_points[:, 2],
        function=method,
        smoothing=smoothing,
    )

    def orienter(pts):
        return points_transform_matrix(pts, mat)

    def inv_orienter(pts):
        return points_transform_matrix(pts, mat_inv)

    return fit_function, orienter, inv_orienter


def fit_quality(function, orienter, b, r):
    ptsb = orienter(b.vertices)
    zb = function(ptsb[:, 0], ptsb[:, 1])
    ptsr = orienter(r.vertices)
    zr = function(ptsr[:, 0], ptsr[:, 1])
    occupancy = np.hstack(
        (
            zb >= ptsb[:, 2],
            zr <= ptsr[:, 2],
        )
    ).astype(bool)
    if 1 - occupancy.mean() > occupancy.mean():
        occupancy = ~occupancy
    return occupancy.astype(int)


def batch_eval(function, pts, batch_size=50000):
    accumulator = []
    for start in range(0, pts.shape[0], batch_size):
        end = min(start + batch_size, pts.shape[0])
        accumulator.append(function(pts[start:end, 0], pts[start:end, 1]))
    return np.hstack(accumulator).flatten()


def compute_fitted_occupancy(
    input_pts, function, orienter, b, r, return_accuracy=False
):
    logging.debug(
        "Computing spline occupancy for {} sample points, {} broken vertices, "
        "and {} restoration vertices ...".format(
            input_pts.shape[0], b.vertices.shape[0], r.vertices.shape[0]
        )
    )
    # Evaluate broken
    oriented_b_pts = orienter(b.vertices)
    zb = batch_eval(function, oriented_b_pts)

    # Evaluate restoration
    oriented_r_pts = orienter(r.vertices)
    zr = batch_eval(function, oriented_r_pts)

    # Evaluate sample points
    oriented_input_pts = orienter(input_pts)
    zpts = batch_eval(function, oriented_input_pts)

    # Compute if the point is above or below the plane
    occupancy = np.hstack(
        (
            zb >= oriented_b_pts[:, 2],
            zr <= oriented_r_pts[:, 2],
        )
    ).astype(bool)
    pt_occupancy = (zpts < oriented_input_pts[:, 2]).astype(bool)

    # We don't know which way the plane is oriented, so we may need to flip it
    if (1 - occupancy.mean()) > occupancy.mean():
        occupancy = ~occupancy

    if return_accuracy:
        return pt_occupancy, occupancy.mean()
    return pt_occupancy


def triangulate_plane(plane):
    try:
        vertices = plane.vertices
    except AttributeError:
        vertices = plane
    grid_size = int(np.sqrt(vertices.shape[0]))
    if grid_size * grid_size != vertices.shape[0]:
        raise ValueError("Plane must contain a square grid of points")

    # The points come from plot_3d's regular meshgrid, so construct the two
    # triangles in each grid cell directly. This avoids importing Matplotlib
    # just for Triangulation (which can block while building its font cache).
    grid = np.arange(vertices.shape[0]).reshape(grid_size, grid_size)
    top_left = grid[:-1, :-1].ravel()
    top_right = grid[:-1, 1:].ravel()
    bottom_left = grid[1:, :-1].ravel()
    bottom_right = grid[1:, 1:].ravel()
    faces = np.vstack(
        (
            np.column_stack((top_left, bottom_left, top_right)),
            np.column_stack((top_right, bottom_left, bottom_right)),
        )
    )
    return trimesh.Trimesh(vertices, faces)


def get_boundary_inds(mesh):
    index = trimesh.grouping.group_rows(mesh.edges_sorted, require_count=1)
    return np.unique(mesh.edges[index].flatten())


def cube_cut(mesh, side_length=1.2):
    vertex_mask = np.vstack(
        (
            mesh.vertices[:, 0] < (side_length / 2),
            mesh.vertices[:, 0] > -(side_length / 2),
            mesh.vertices[:, 1] < (side_length / 2),
            mesh.vertices[:, 1] > -(side_length / 2),
            mesh.vertices[:, 2] < (side_length / 2),
            mesh.vertices[:, 2] > -(side_length / 2),
        )
    ).all(axis=0)

    # Make sure all boundary points are removed
    vertex_inds = np.where(vertex_mask)[0]
    boundary_indx = get_boundary_inds(mesh)
    assert len(set(vertex_inds).intersection(set(boundary_indx))) == 0

    # Remove faces outside of the cube
    face_mask = get_faces_from_vertices(vertex_mask, mesh.faces, inclusive=False)
    mesh.update_faces(face_mask)

    return mesh


def spliner(
    f_in,
    f_sdf,
    f_rest,
    f_rest_sdf,
    f_samp,
    f_out,
    f_plane,
    f_spline_mesh,
    accuracy_threshold=0.66,
    overwrite=False,
    full_spline=False,
    failure_log=None,
):
    started = time.monotonic()
    logging.info("Spline start: %s", f_out)
    # Load meshes
    load_started = time.monotonic()
    broken_mesh = trimesh.load(f_in)
    if not broken_mesh.is_watertight:
        raise errors.MeshNotClosedError
    restoration_mesh = trimesh.load(f_rest)
    if not restoration_mesh.is_watertight:
        raise errors.MeshNotClosedError
    pts = np.load(f_samp)["xyz"]
    logging.debug(
        "Loaded spline inputs in %.1fs: broken=%d vertices/%d faces, "
        "restoration=%d vertices/%d faces, samples=%d",
        time.monotonic() - load_started,
        len(broken_mesh.vertices), len(broken_mesh.faces),
        len(restoration_mesh.vertices), len(restoration_mesh.faces),
        len(pts),
    )

    methods = [
        "thin_plate",
        "linear",
        "inverse",
    ]

    best_accuracy = -np.inf
    best_method = None
    for m in methods:
        for _ in range(1):
            # Fit
            fit_started = time.monotonic()
            f, orienter, inv_orienter = fit_3d(broken_mesh, restoration_mesh, m)
            logging.debug("{} RBF fit completed in {:.1f}s".format(m, time.monotonic() - fit_started))

            # This gives you the points corresponding to the fit spline
            plane_started = time.monotonic()
            plane_points = plot_3d(f, inv_orienter)
            logging.debug("{} plane sampling completed in {:.1f}s ({:,} points)".format(
                m, time.monotonic() - plane_started, len(plane_points)
            ))

            # Compute point occupancy
            mask, accuracy = compute_fitted_occupancy(
                pts, f, orienter, broken_mesh, restoration_mesh, return_accuracy=True
            )
            logging.debug(
                "Computed {} spline fit with accuracy: {}".format(m, accuracy)
            )
            if accuracy > best_accuracy:
                best_accuracy = accuracy
                best_method = m

            if accuracy > accuracy_threshold:
                break

        if accuracy > accuracy_threshold:
            break

    if accuracy <= accuracy_threshold:
        logging.warning(
            "Spline fit rejected for %s: best accuracy %.4f from %s; "
            "required > %.4f",
            f_out,
            best_accuracy,
            best_method,
            accuracy_threshold,
        )
        raise errors.SplineFitError(
            "best accuracy {:.4f} ({}) did not exceed threshold {:.4f}".format(
                best_accuracy, best_method, accuracy_threshold
            )
        )

    b_sdf = np.load(f_sdf)["sdf"]
    r_sdf = np.load(f_rest_sdf)["sdf"]

    inside_b = b_sdf.squeeze() <= 0.0
    inside_r = r_sdf.squeeze() < 0.0

    # The mask is 1 where it intersects with the restoration
    correct = (mask[inside_b] == False).sum() + (mask[inside_r] == True).sum()
    correct_flipped = (~mask[inside_b] == False).sum() + (~mask[inside_r] == True).sum()
    if correct_flipped > correct:
        mask = ~mask

    # Get break surface
    if full_spline:
        # Get the plane that bisects the unit cube
        plane_points = plot_3d(f, inv_orienter, density=256, limit=1.2)
        spline_mesh = triangulate_plane(plane_points)
        spline_mesh = cube_cut(spline_mesh, side_length=1.2)
    else:
        fracture_vertex_mask = intersect_mesh(
            broken_mesh.vertices, restoration_mesh.vertices
        )
        fracture_face_mask = get_faces_from_vertices(
            fracture_vertex_mask, broken_mesh.faces, inclusive=True
        )
        spline_mesh = broken_mesh.copy()
        spline_mesh.update_faces(fracture_face_mask)

    # Get break surface sdf
    sdf_started = time.monotonic()
    logging.debug(
        "Computing spline surface SDF for {} mesh vertices, {} faces, and {} "
        "sample points ...".format(
            len(spline_mesh.vertices), len(spline_mesh.faces), len(pts)
        )
    )
    sdf, normals = compute_sdf(
        mesh=spline_mesh,
        points=pts,
        return_normals=True,
        compute_sign=False,
        fix_normals=False,
    )
    logging.debug("Spline surface SDF completed in {:.1f}s".format(time.monotonic() - sdf_started))

    # Mask should include no points in the fracture
    mask[inside_b] = False
    # Mask should include all points in the restoration
    mask[inside_r] = True

    # Apply the sign based on the mask
    sdf[mask] = -np.abs(sdf[mask])
    sdf[np.logical_not(mask)] = np.abs(sdf[np.logical_not(mask)])

    # Export
    if overwrite or not os.path.exists(f_out):
        logging.debug("Saving to: {}".format(f_out))
        np.savez(
            f_out,
            sdf=sdf.astype(np.float16),
            n=normals.astype(np.float16),
            method=m,
        )

    if overwrite or not os.path.exists(f_plane):
        logging.debug("Saving to: {}".format(f_plane))
        trimesh.PointCloud(plane_points).export(f_plane)

    if overwrite or not os.path.exists(f_spline_mesh):
        logging.debug("Saving to: {}".format(f_spline_mesh))
        spline_mesh.export(f_spline_mesh)

    logging.info("Spline complete: %s (%.1fs)", f_out, time.monotonic() - started)


def process(
    obj,
    num_results,
    overwrite,
    executor,
    args,
):

    for idx in range(num_results):
        if args.full_spline:
            f_out = obj.path_full_spline_sdf(idx)
        else:
            f_out = obj.path_spline_sdf(idx)

        f_in = [
            obj.path_b(idx),
            obj.path_b_sdf(idx),
            obj.path_r(idx),
            obj.path_r_sdf(idx),
            obj.path_sampled(idx),
        ]

        if all([os.path.exists(f) for f in f_in]) and (
            not os.path.exists(f_out) or overwrite
        ):
            logging.debug("Queueing spline job: %s break %d", obj.instance_id, idx)
            executor.graceful_submit(
                spliner,
                f_in=obj.path_b(idx),
                f_sdf=obj.path_b_sdf(idx),
                f_rest=obj.path_r(idx),
                f_rest_sdf=obj.path_r_sdf(idx),
                f_samp=obj.path_sampled(idx),
                f_out=f_out,
                f_plane=obj.path_spline_plane(idx),
                f_spline_mesh=obj.path_spline_mesh(idx),
                full_spline=args.full_spline,
                failure_log=getattr(args, "failure_log", None),
            )
        else:
            missing = [f for f in f_in if not os.path.exists(f)]
            if missing:
                logging.warning(
                    "Skipping spline job for %s break %d; missing inputs: %s",
                    obj.instance_id, idx, ", ".join(missing),
                )
            elif os.path.exists(f_out) and not overwrite:
                logging.debug("Skipping existing spline output: %s", f_out)


def validate_outputs(
    obj,
    num_results,
    args,
):
    outputs = []
    for idx in range(num_results):

        if args.full_spline:
            f_out = obj.path_full_spline_sdf(idx)
        else:
            f_out = obj.path_spline_sdf(idx)

        if not os.path.exists(f_out):
            outputs.append(False)
            continue
        outputs.append(True)
    return outputs
