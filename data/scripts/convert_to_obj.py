import os
import argparse
from pathlib import Path
import trimesh

# Extensions supported by default via trimesh
SUPPORTED_EXTENSIONS = {'.stl', '.3mf', '.ply', '.off', '.gltf', '.glb', '.dae'}

def convert_3d_files(input_dir: str, output_dir: str = None):
    """
    Converts all supported 3D mesh files in input_dir to .obj format.
    """
    input_path = Path(input_dir)
    if not input_path.exists() or not input_path.is_dir():
        print(f"Error: Input directory '{input_dir}' does not exist.")
        return

    # Default output directory to a subfolder named 'converted_obj'
    if output_dir is None:
        output_path = input_path / "converted_obj"
    else:
        output_path = Path(output_dir)

    output_path.mkdir(parents=True, exist_ok=True)

    files_found = 0
    converted_count = 0

    for file_path in input_path.iterdir():
        # Skip directories and unsupported extensions (ignore .obj to avoid re-converting)
        if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
            files_found += 1
            output_file = output_path / f"{file_path.stem}.obj"
            # skip if already converted to obj
            stem_name = file_path.stem
            matching_files = list(output_path.glob(f"{stem_name}.*"))
            if matching_files:
                print("File already converted to .obj")
                continue

            print(f"Converting [{file_path.suffix.upper()}] {file_path.name} -> {output_file.name}...")

            try:
                # Load the mesh scene or geometry
                loaded = trimesh.load(str(file_path), force='mesh')

                # Handle multi-body assemblies/scenes (common with 3MF files)
                if isinstance(loaded, trimesh.Scene):
                    # Dump all geometries in the scene into a single combined mesh
                    mesh = loaded.dump(concatenate=True)
                else:
                    mesh = loaded

                # Export to OBJ format
                mesh.export(str(output_file), file_type='obj')
                converted_count += 1

            except Exception as e:
                print(f"Failed to convert {file_path.name}: {e}")

    print(f"\nDone! Processed {converted_count}/{files_found} files saved to '{output_path}'.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch convert 3D mesh files (STL, 3MF, PLY, etc.) to OBJ.")
    parser.add_argument("-i","--input_dir", type=str, help="Path to directory containing 3D files")
    parser.add_argument("-o", "--output_dir", type=str, default=None, help="Directory to save OBJ files (optional)")

    args = parser.parse_args()
    convert_3d_files(args.input_dir, args.output_dir)