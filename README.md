# GI-GS on a Blackwell GPU (fork notes)

GI-GS is a research tool that splits a Gaussian Splat scene into shape, material and light, so the lighting can be swapped afterwards. This fork has the changes I needed to get it running on a new NVIDIA Blackwell GPU (RTX PRO 5000, sm_120) with CUDA 12.8 and PyTorch 2.11.

I started this to explore relighting in Gaussian Splats. The tool didn't run on ALA's GPU, so much of the work became learning how the GPU, CUDA, PyTorch and compiled plugins depend on each other, and fixing what broke between them.

> **Status:** I made these changes on a studio machine that I no longer have access to. The edits below are rebuilt from my working notes, treat it as a record of what I changed and why.

I used Claude as a tutor while working on this: asking why each error happened, testing each fix, and checking its answers.

## The problem

GI-GS was written for older GPUs and older CUDA. Every layer has to agree, or nothing builds.

<img src="docs/layers_must_agree.svg" alt="Every layer has to agree" width="50%">

## What I changed

| File                                                 | Problem                                                                                            | Fix                                                                          |
| ---------------------------------------------------- | -------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------- |
| [`scene/gaussian_model.py`](scene/gaussian_model.py) | The code imports `pytorch3d`, which is not available for the new PyTorch                           | Wrote the one function it needs (`quaternion_to_matrix`) directly in PyTorch |
| [`pbr/renderutils/ops.py`](pbr/renderutils/ops.py)   | GI-GS compiles a plugin on first run. The build worked, but Python searched in a different folder  | Added the build folder to Python's search path                               |
| [`relight.py`](relight.py)                           | New PyTorch blocks loading the older checkpoint format by default, and `kornia` was never imported | Turned off the new safe-loading mode for this file and added the import      |

## Setup I used

Do not use the repo's own `environment.yml`. It pins Python 3.7 and CUDA 11.6, which do not work on Blackwell.

```bash
conda create -n gigs python=3.10 cuda-nvcc=12.8 -c nvidia
conda activate gigs

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
conda install cuda-nvrtc cuda-libraries-dev -c nvidia/label/cuda-12.8.0
conda install gxx=13 -c conda-forge

export CPATH=$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH

pip install ninja pyexr imageio
pip install git+https://github.com/NVlabs/nvdiffrast.git --no-build-isolation
pip install submodules/diff-gaussian-rasterization --no-build-isolation
pip install submodules/simple-knn --no-build-isolation
```

Why each piece:

| Piece                  | Reason                                                   |
| ---------------------- | -------------------------------------------------------- |
| conda `cuda-nvcc=12.8` | Blackwell (sm_120) needs CUDA 12.8 or newer              |
| PyTorch `cu128` build  | It has kernels for Blackwell                             |
| `gxx=13`               | CUDA 12.8 rejects newer g++ versions                     |
| `--no-build-isolation` | The build must see the PyTorch that is already installed |
| `CPATH`                | Lets the compiler find the CUDA headers inside conda     |

## How the method works

<img src="docs/what_gigs_does.svg" alt="What GI-GS does" width="50%">

## Credits

GI-GS is by Hongze Chen, Zehong Lin and Jun Zhang (ICLR 2025). The method and the original code are theirs. My changes are only the ones listed above.

- [Original repo](https://github.com/stopaimme/GI-GS), with the dataset, training and relighting instructions
- [Paper](https://arxiv.org/abs/2410.02619)
- [Project page](https://stopaimme.github.io/GI-GS-site/)
