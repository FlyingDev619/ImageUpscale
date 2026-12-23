# 4x GAN Image Upscaler

A PyTorch project for training and running a 4x image super-resolution GAN.
Training images are high-resolution photos; matching low-resolution inputs are
created by bicubic downsampling while training.

The generator is a residual CNN with eight residual blocks and two 2x
PixelShuffle stages. The discriminator judges real versus generated HR
patches. Training combines L1 content loss and adversarial loss. This is an
educational SRGAN-style baseline, not a full reproduction of the original
VGG-perceptual-loss SRGAN.

## Requirements and setup

The included requirements target Windows, Python 3.14, and the CUDA-enabled
PyTorch 2.12.0 build for CUDA 13.0. An NVIDIA GPU and compatible driver are
needed for GPU training.

From PowerShell in the project directory:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Activate the virtual environment before running the examples below. Run them
from the project root so dataset and checkpoint paths resolve correctly.

Verify that PyTorch can use the GPU:

```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'GPU unavailable')"
```

The last value should be `True`. In VS Code, select `.venv\Scripts\python.exe`
as the workspace interpreter.

## Training data

The workspace includes 5,000 COCO 2017 validation images in
`data\coco_val2017\val2017`. The downloaded archive was about 778 MiB and was
removed after extraction. The largest images are 640x640. With the default
256x256 patch size, 4,958 images are eligible; smaller images are skipped.
See [the dataset notes](data/coco_val2017/README.md) for source and licensing
information. Because these validation images are used for training, do not
use them to report an unbiased evaluation score.

You can also point `--data` at a folder of your own HR images. The loader
searches subfolders recursively. It samples 256x256 HR crops and makes
matching 64x64 LR inputs. By default, it samples 16 crops per eligible image
per epoch, with random flips and rotations. No LR files need to be prepared.

## Train

This example randomly selects 500 eligible images. Omit `--num-images` to use
all eligible images; `--seed` controls the repeatable image selection.

```powershell
python .\src\train.py --data .\data\coco_val2017\val2017 --num-images 500 --seed 42 --epochs 50 --batch-size 2 --patch-size 256 --device cuda

python ./src/train.py --data ./data/flickr8k_div2k_10k --num-images 10000 --seed 42 --epochs 100 --batch-size 3 --patch-size 256 --device cuda
```

After each epoch, the console reports progress and mean generator/discriminator
losses. Checkpoints are written to `checkpoints\`:

- `latest.pt`: latest full training state
- `generator.pt`: latest generator for inference
- `generator_epoch_NNN.pt`: generator snapshot for each epoch
- `previews\epoch_NNN.png`: after each epoch, an original HR crop, simple
  nearest-neighbor 4x resize, and SRGAN 4x result for five randomly selected
  training images

If `checkpoints\latest.pt` exists, training automatically restores both
networks and their optimizers, then continues at the next epoch. `--epochs`
is the total target epoch, so increase it when resuming a run that has already
reached the previous target. If training is interrupted during an epoch, it
resumes from the last fully saved epoch. Pass `--fresh-start` to ignore the
existing checkpoint and initialize new weights.

Useful options include `--num-images`, `--patches-per-image`, `--batch-size`,
`--patch-size`, `--epochs`, `--seed`, and `--device`. `--device auto` uses CUDA
when available; `--device cuda` requires a CUDA-enabled PyTorch installation.

## Image upscaling UI

Launch the desktop app:

```powershell
python .\src\ui.py
```

Choose an input image, select a trained model checkpoint (defaults to
`checkpoints\generator.pt`), and click **Upscale with GAN**. The app displays
the original, a simple nearest-neighbor 4x resize with no GAN, and the GAN's
4x result, with the original above both 4x previews. Use **Save GAN result**
to export the generated image. Choose `auto` to use CUDA when available, or
select CPU/CUDA explicitly. Large images are processed in overlapping tiles
to limit GPU memory use. Each image is initially centered and fitted to its
panel while preserving its aspect ratio. Scroll the mouse wheel over a panel
to zoom that image, drag it to pan, or use its individual scrollbars. These
view controls do not change the source or saved GAN result. The app uses a
dark theme, and rapid wheel input is grouped to avoid excessive redraws.

## Upscale from the command line

```powershell
python .\src\upscale.py --input .\input.jpg --output .\outputs\input_4x.png --checkpoint .\checkpoints\generator.pt --device cuda
```

For a folder of images:

```powershell
python .\src\upscale.py --input .\photos --output .\outputs --checkpoint .\checkpoints\generator.pt --device cuda
```

The generator outputs an image four times the input width and height. GANs can
invent plausible details, so check the result when exact image fidelity is
important.

## Source layout

- `src/data.py`: image discovery, random HR crops, and LR/HR pairs
- `src/model.py`: generator and discriminator
- `src/train.py`: training, checkpoints, and epoch previews
- `src/inference.py`: model loading and tiled 4x inference
- `src/ui.py`: desktop image selection, comparison, and saving
- `src/upscale.py`: single-image and folder command-line inference
