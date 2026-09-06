#!/usr/bin/env python3
"""Render a comparison GIF from an existing single-mesh reconstruction."""

import argparse
import os
from pathlib import Path

# Select headless EGL before pyrender/PyOpenGL is imported through core.
if os.name == "posix":
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

try:
    import pyrender  # noqa: F401 - verifies the optional rendering dependency
    import core
except ImportError as exc:
    if exc.name == "pyrender":
        raise SystemExit(
            "Rendering requires pyrender. Install it with: "
            "python -m pip install pyrender==0.1.45 PyOpenGL PyOpenGL-accelerate"
        ) from exc
    raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_mesh", required=True)
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--frames", type=int, default=75)
    parser.add_argument("--resolution", type=int, default=400)
    args = parser.parse_args()

    input_mesh = Path(args.input_mesh)
    result_dir = Path(args.result_dir)
    fixed_mesh = result_dir / "fixed" / "fix.obj"
    output = Path(args.output) if args.output else result_dir / "comparison.gif"

    for path in (input_mesh, fixed_mesh):
        if not path.is_file():
            raise SystemExit(f"Required mesh not found: {path}")
    if args.frames < 1 or args.frames > 360:
        raise SystemExit("--frames must be between 1 and 360")

    fractured = core.loader(str(input_mesh))
    repaired = core.loader(str(fixed_mesh))
    frames = core.create_gif_rot(
        [
            core.colorize_mesh_from_index_auto(fractured, 1),
            core.colorize_mesh_from_index_auto(repaired, 2),
        ],
        num_renders=args.frames,
        resolution=(args.resolution, args.resolution),
        zoom=2.0,
        bg_color=255,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    core.saver(
        f_out=str(output),
        data=frames,
        loop=0,
        duration=5000 / args.frames,
    )
    print(f"Comparison GIF: {output}")


if __name__ == "__main__":
    main()
