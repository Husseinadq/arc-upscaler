# Arc Upscaler

**Real-ESRGAN 4x image upscaler accelerated on Intel Arc GPUs via OpenVINO.**

Enhance your images to 4x resolution using the Real-ESRGAN model, optimized to run on Intel Arc GPUs through OpenVINO. Falls back to CPU automatically if no GPU is available.

## Features

- **4x Super-Resolution** — Uses Real-ESRGAN x4plus for high-quality upscaling
- **Intel Arc GPU Acceleration** — Runs on Intel Arc GPUs via OpenVINO for blazing-fast inference
- **Automatic CPU Fallback** — Works on CPU if no compatible GPU is detected
- **Tiled Processing** — Handles large images by processing in tiles to avoid memory issues
- **Alpha Channel Support** — Preserves transparency in PNG images
- **Batch Processing** — Enhance all images in a directory at once
- **Auto Model Conversion** — Converts PyTorch `.pth` to OpenVINO IR format automatically

## Requirements

- Python 3.8+
- Intel Arc GPU (optional, falls back to CPU)
- [OpenVINO](https://docs.openvino.ai/) runtime
- [Real-ESRGAN x4plus model](https://github.com/xinntao/Real-ESRGAN) (`.pth` file)

## Installation

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/arc-upscaler.git
cd arc-upscaler

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install opencv-python numpy torch openvino spandrel tqdm
```

## Usage

1. Place your images and the `RealESRGAN_x4plus.pth` model in the project directory.

2. Run the enhancer:

```bash
python image_enhancer.py
```

Enhanced images will be saved to a subdirectory.

### Custom output directory

Edit the `__main__` block in `image_enhancer.py`:

```python
process_directory('./', 'my_output_folder', device='GPU')
```

## How It Works

1. **Model Conversion** — On first run, the PyTorch model is converted to OpenVINO IR format (`.xml` + `.bin`)
2. **GPU Compilation** — The OpenVINO model is compiled for the Intel Arc GPU
3. **Tiled Inference** — Images are split into 256×256 tiles with overlap padding to avoid seam artifacts
4. **Reassembly** — Tiles are stitched back into the full 4x resolution image

## License

MIT License — see [LICENSE](LICENSE) for details.
