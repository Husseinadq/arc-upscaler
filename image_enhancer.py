
# -----------------------------------------------------------------------
# image_enhancer.py
# Real-ESRGAN Image Enhancer — Intel Arc GPU Accelerated via OpenVINO
#
# Uses the official Real-ESRGAN x4plus model converted to OpenVINO IR
# and runs on your Intel Arc GPU for massive speed improvement.
# -----------------------------------------------------------------------

import os
import cv2
import numpy as np
import torch
import openvino as ov
from spandrel import ModelLoader
from tqdm import tqdm


def convert_to_openvino(model_path, ov_model_path, input_shape=(1, 3, 256, 256)):
    """Convert PyTorch Real-ESRGAN model to OpenVINO IR format."""
    print("Converting model to OpenVINO format (one-time operation)...")

    # Load PyTorch model via spandrel
    model = ModelLoader().load_from_file(model_path)
    model = model.eval().cpu()

    # Trace the model with a dummy input
    dummy_input = torch.randn(*input_shape)
    with torch.no_grad():
        traced_model = torch.jit.trace(model.model, dummy_input)

    # Convert directly from PyTorch to OpenVINO IR
    ov_model = ov.convert_model(traced_model, example_input=dummy_input)
    ov.save_model(ov_model, ov_model_path)

    print(f"OpenVINO model saved to {ov_model_path}")


def load_openvino_model(ov_model_path, device="GPU"):
    """Load the OpenVINO model and compile for the target device."""
    core = ov.Core()

    available = core.available_devices
    print(f"Available devices: {available}")

    if device not in available:
        print(f"Warning: {device} not available, falling back to CPU")
        device = "CPU"

    print(f"Loading model on {device}: {core.get_property(device, 'FULL_DEVICE_NAME')}...")
    compiled = core.compile_model(ov_model_path, device)
    return compiled


def enhance_image(compiled_model, image_path, output_path, tile_size=256):
    """
    Enhance a single image using Real-ESRGAN on Intel GPU via OpenVINO.
    Uses tiling to handle large images without running out of memory.
    """
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"  Failed to load: {image_path}")
        return

    # Handle alpha channel
    has_alpha = len(img.shape) == 3 and img.shape[2] == 4
    if has_alpha:
        alpha = img[:, :, 3]
        img = img[:, :, :3]

    # Convert BGR to RGB, normalize to 0-1 float32
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    h, w, c = img_rgb.shape
    scale = 4

    # Output canvas
    output = np.zeros((h * scale, w * scale, c), dtype=np.float32)

    # Tile padding to avoid seam artifacts
    pad = 10

    for y in range(0, h, tile_size):
        for x in range(0, w, tile_size):
            # Tile boundaries with padding
            y_start = max(y - pad, 0)
            x_start = max(x - pad, 0)
            y_end = min(y + tile_size + pad, h)
            x_end = min(x + tile_size + pad, w)

            # Extract tile
            tile = img_rgb[y_start:y_end, x_start:x_end, :]

            # Convert to NCHW format: (H, W, C) -> (1, C, H, W)
            tile_input = np.transpose(tile, (2, 0, 1))[np.newaxis, ...]

            # Run inference on GPU
            result = compiled_model([tile_input])[0]

            # Convert back: (1, C, H, W) -> (H, W, C)
            result = np.squeeze(result, axis=0)
            result = np.transpose(result, (1, 2, 0))

            # Calculate output region (accounting for padding)
            out_y_start = (y - y_start) * scale
            out_x_start = (x - x_start) * scale
            out_y_end = out_y_start + min(tile_size, h - y) * scale
            out_x_end = out_x_start + min(tile_size, w - x) * scale

            dest_y_start = y * scale
            dest_x_start = x * scale
            dest_y_end = dest_y_start + min(tile_size, h - y) * scale
            dest_x_end = dest_x_start + min(tile_size, w - x) * scale

            output[dest_y_start:dest_y_end, dest_x_start:dest_x_end] = \
                result[out_y_start:out_y_end, out_x_start:out_x_end]

    # Clip and convert
    output = np.clip(output * 255.0, 0, 255).astype(np.uint8)
    output_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

    # Handle alpha
    if has_alpha:
        alpha_up = cv2.resize(alpha, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
        output_bgr = np.dstack([output_bgr, alpha_up])

    cv2.imwrite(output_path, output_bgr)


def process_directory(input_dir, output_dir_name, device="GPU"):
    """Process all images using Real-ESRGAN on Intel GPU."""

    pth_model = os.path.join(input_dir, "RealESRGAN_x4plus.pth")
    ov_model = os.path.join(input_dir, "RealESRGAN_x4plus.xml")

    # Convert to OpenVINO format if not already done
    if not os.path.exists(ov_model):
        if not os.path.exists(pth_model):
            print(f"Error: Model '{pth_model}' not found.")
            return
        convert_to_openvino(pth_model, ov_model)

    # Load on GPU
    compiled = load_openvino_model(ov_model, device=device)

    output_dir = os.path.join(input_dir, output_dir_name)
    os.makedirs(output_dir, exist_ok=True)

    image_files = [
        f for f in os.listdir(input_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    ]

    if not image_files:
        print("No images found.")
        return

    for filename in tqdm(image_files, desc=f"Real-ESRGAN 4x ({device})"):
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)
        enhance_image(compiled, input_path, output_path)

    print(f"\nDone! Enhanced images saved to: {output_dir}")


if __name__ == "__main__":
    # Try GPU first, falls back to CPU automatically if unavailable
    process_directory('./', 'ahmad_enhanced', device='GPU')
