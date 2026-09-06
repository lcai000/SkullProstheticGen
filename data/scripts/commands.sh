# Run these data processing commands from the repository root.

python data/scripts/convert_to_obj.py \
  -i data/files/skulls/raw \
  -o data/files/skulls/obj

python data/scripts/normalize_obj.py \
  -i data/files/skulls/obj \
  -o data/files/skulls/normalized \
  --overwrite

python data/scripts/prepare_dataset.py \
  -i data/files/skulls/normalized \
  -o data/files/objects/skull_dataset \
  --category objects \
  --overwrite

python data/scripts/simplify_dataset.py \
  -i data/files/objects/skull_dataset \
  --category objects \
  --target_faces 50000 \
  --in-place \
  --overwrite

python data/scripts/watertight.py \
  -i data/files/objects/skull_dataset \
  --category objects \
  --overwrite

python data/scripts/run_pipeline.py normalize \
  --dataset_dir data/files/objects/skull_dataset \
  --category objects \
  --threads 1 \
  --breaks 5 \
  --overwrite

python data/scripts/run_pipeline.py fracture \
  --dataset_dir data/files/objects/skull_dataset \
  --category objects \
  --threads 1 \
  --breaks 5 \
  --overwrite

python data/scripts/run_pipeline.py sample \
  --dataset_dir data/files/objects/skull_dataset \
  --category objects \
  --threads 1 \
  --breaks 5 \
  --overwrite

python data/scripts/run_pipeline.py sdf \
  --dataset_dir data/files/objects/skull_dataset \
  --category objects \
  --threads 1 \
  --breaks 5 \
  --sdf_surface_points 50000 \
  --overwrite

python data/scripts/run_pipeline.py spline \
  --dataset_dir data/files/objects/skull_dataset \
  --category objects \
  --threads 1 \
  --breaks 5 \
  --debug \
  --overwrite

python data/scripts/run_pipeline.py package \
  --dataset_dir data/files/objects/skull_dataset \
  --category objects \
  --breaks 5 \
  --overwrite

python data/scripts/run_pipeline.py specs \
  --dataset_dir data/files/objects/skull_dataset \
  --category objects \
  --experiment_dir deepjoin/experiments/objects

# Test directly from the already-normalized waterproofed simplified meshes.
python data/scripts/test_fracture.py \
  --dataset_dir data/files/objects/skull_dataset \
  --category objects \
  --index 0 \
  --output_dir output/test_fracture

python data/scripts/prepare_fracture_dataset.py \
  --dataset_dir data/files/objects/skull_dataset \
  --fractures 10 \
  --threads 1