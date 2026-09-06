# Skull Prosthetic Generator

This repository adapts [DeepJoin](https://github.com/Terascale-All-sensing-Research-Studio/DeepJoin) for research on repairing fractured 3D skull meshes. DeepJoin learns a joint complete-shape, break-shape, signed-distance, normal-field, and spline representation. A trained category-specific model can predict a complete shape and a restoration/prosthesis for a fractured input mesh.

This is research software. Generated geometry must be inspected by a qualified person before fabrication. This repository does not provide a clinically validated or regulatory-approved medical-device workflow.

## Documentation

- [Data preparation and packaging guide](data/README.md)
- [Legacy fracturing workflow](fracturing/README.md)
- [Short demo setup](docs/SETUP.md)

The data guide contains the complete workflow for converting, normalizing, staging, simplifying, repairing, fracturing, sampling, and packaging skull meshes. Run its commands from the repository root unless stated otherwise.

## Requirements and installation

Use Linux or macOS, Python 3.10, a working C/C++ toolchain, matching Python development headers, and enough disk/RAM for dense meshes and SDF arrays. CUDA is not required for data preparation. The current trainer calls `.cuda()` and therefore expects a CUDA-capable PyTorch installation for training.

The pinned legacy environment is most reliable on Python 3.10. The lighter `requirements-demo-linux.txt` and `requirements-demo-macos.txt` files are for cup inference; use `requirements.txt` for skull preprocessing/training.

Linux system packages:

```bash
sudo apt update
sudo apt install build-essential python3.10-dev
```

Linux or macOS `venv` setup from the repository root:

```bash
python3.10 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
export PYTHON="$(command -v python)"
source setup.sh
```

`setup.sh` adds `fracturing/` and `deepjoin/python/` to `PYTHONPATH`; it does not install packages. Export `PYTHON` because `deepjoin/scripts/build.sh` otherwise defaults to `venv/bin/python`.

## Training and inference

After packaging the data, follow the training and skull-inference instructions in the [data guide](data/README.md#optional-training). The repository also includes a cup demo using a mug checkpoint:

```bash
./run_linux.sh -i example_files/fractured_mug.obj
# macOS:
./run_macos.sh -i example_files/fractured_mug.obj
```

The cup checkpoint is only for checking inference setup; it is not a skull model.

## Citation

```bibtex
@article{lamb2022deepjoin,
  title={DeepJoin: Learning a Joint Occupancy, Signed Distance, and Normal Field Function for Shape Repair},
  author={Lamb, Nikolas and Banerjee, Sean and Banerjee, Natasha Kholgade},
  journal={ACM Transactions on Graphics (TOG)},
  volume={41},
  number={6},
  pages={1--10},
  year={2022},
  publisher={ACM New York, NY, USA}
}
```
