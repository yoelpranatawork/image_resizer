# Image Resizer

**Image Resizer** (`img_resizer`) is a local Windows CLI tool for AI image upscaling (up to 4K) and aspect-ratio-preserving image resizing.

Instead of the blurriness or pixelation caused by standard resizing in Paint or basic editors, Image Resizer uses free, open-source **Real-ESRGAN** super-resolution models locally via PyTorch and `spandrel`-with automatic NVIDIA CUDA GPU acceleration and automatic CPU fallback.

## Features

- **AI Super-Resolution (`2x` / `4x`)** - Upscales images cleanly using pre-trained `RealESRGAN_x2plus.pth` and `RealESRGAN_x4plus.pth` models (auto-downloaded on first run).
- **Aspect-Ratio-Preserving Up & Downscaling** - Supports presets (`4k`, `2k`, `1080p`, `720p`), pixel targets (`1600`), and scale factors (`2x`, `4x`, `0.5x`) without distorting `1:1`, `3:4`, `9:16`, or other ratios.
- **VRAM-Friendly Tiled Inference** - Uses FP16 and overlapping image tiles on CUDA GPUs so `1024x1024` $\rightarrow$ `4K` runs comfortably on 4-6 GB VRAM GPUs with no tile seams.
- **Automatic GPU / CPU Detection** - Uses NVIDIA CUDA (`FP16`) when available and automatically falls back to `CPU` (`FP32`) on machines without a compatible GPU.
- **Transparency & EXIF Support** - Preserves `RGBA` alpha channels and automatically applies camera EXIF rotation.
- **Automatic Configuration & Logging** - Auto-creates and repairs `img_resizer_config.yaml` beside the executable, and writes rotating logs to `img_resizer.log`.
- **Graceful Interruption** - Cleanly handles `Ctrl+C` without leaving corrupted downloads or partial files behind.
- **Standalone Windows Bundle** - Runs via PyInstaller `--onedir` without requiring a separate Python installation.

## Getting Started

### Option A: Using the Standalone Executable (Windows)

#### 1. Download Image Resizer

Download `img_resizer.zip` from the [Image Resizer v1.0.0 release](https://github.com/yoelpranatawork/image_resizer/releases/tag/v1.0.0) and extract the folder (keep `img_resizer.exe` together with its `_internal\` folder).

*(Optional)* Add the extracted `img_resizer` folder to your Windows `PATH` environment variable so you can run `img_resizer` from any directory.

#### 2. Run Image Resizer

Open Command Prompt or PowerShell in the folder containing your images:

```cmd
cd "C:\Path\To\Your\Images"
```

Run `img_resizer` with an image filename:

```cmd
img_resizer 01.png
```

By default, Image Resizer targets `4k` (long edge `4096px`, aspect ratio preserved) and saves the result in the same folder (for example, `01_result_4096x4096.png`).

Examples with options:

```cmd
img_resizer 01.png -t 2k
img_resizer 01.png -s 2
img_resizer 01_4k.png -t 1080p
img_resizer 01.png -t 2k -d cpu -f jpg
```

---

### Option B: Running from Source / Building the Executable

Requires **Python 3.13+**.

1. Create and activate a virtual environment:

   ```cmd
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. Install PyTorch + `torchvision` first:

   - **NVIDIA GPU (CUDA 13.0, Driver 580+):**
     ```cmd
     pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
     ```
   - **CPU-only machine:**
     ```cmd
     pip install torch torchvision
     ```

3. Install the remaining dependencies:

   ```cmd
   pip install -r requirements.txt
   ```

4. Run directly with Python:

   ```cmd
   python app.py 01.png
   ```

5. *(Optional)* Build the Windows `--onedir` bundle with PyInstaller:

   ```cmd
   pip install pyinstaller
   pyinstaller --clean -y img_resizer.spec
   ```

## Configuration

Image Resizer automatically creates `img_resizer_config.yaml` beside `img_resizer.exe` (or `app.py`) on first run, and restores any missing keys from defaults automatically. Detailed comments at the top of `img_resizer_config.yaml` explain every option.

### Configuration Sections

- **`device`** - `mode` (`auto`, `cuda`, `cpu`), `use_fp16` (`true`/`false`), `tile_size` (`512`, `256`, or `0`), `tile_pad` (`16`).
- **`resize`** - `default_target` (`4k`, `2k`, `1080p`, pixels, or scale), `max_dimension` (`4096`), `downscale_filter` (`lanczos` or `bicubic`), `preserve_alpha` (`true`/`false`).
- **`output`** - `prefix`, `suffix` (`_result`), `include_dimensions` (`true`/`false`), `format` (`same`, `png`, `jpg`, `webp`), `jpeg_quality` (`95`), `overwrite` (`false`), `increment_digits` (`3` $\rightarrow$ `_001`, `_002`).
- **`models`** - `models_dir` (`models`), `auto_download` (`true`/`false`), `x2_filename`, `x2_url`, `x4_filename`, `x4_url`.
- **`logging`** - `level` (`INFO`), `console_enabled` (`true`), `file_enabled` (`true`), `log_dir` (`.`), `log_filename` (`img_resizer.log`), `max_bytes`, `backup_count`.

## Command-Line Options

| Option | Description |
|---|---|
| `input_image` | *(Required)* Path to the input image (resolved from current working directory). |
| `-h`, `--help` | Display help information. |
| `-t`, `--target TARGET` | Target size or preset: `4k`, `2k`, `1080p`, `720p`, `1600`, `2x`, `0.5x`. |
| `-s`, `--scale SCALE` | Explicit numeric scale multiplier (e.g., `2`, `4`, `0.5`). |
| `-o`, `--output OUTPUT` | Explicit output file path (overrides prefix/suffix naming). |
| `-f`, `--format {same,png,jpg,webp}` | Output image format override. |
| `-d`, `--device {auto,cuda,cpu}` | Compute device override. |
| `--fp16`, `--no-fp16` | Force enable or disable FP16 on CUDA GPUs. |
| `--overwrite`, `--no-overwrite` | Overwrite existing output file instead of auto-incrementing. |
| `-c`, `--config CONFIG` | Path to a custom `img_resizer_config.yaml` file. |
| `-v`, `--verbose` | Enable `DEBUG` logging. |
| `-V`, `--version` | Display the application version. |

## Important Notes

- Image Resizer runs **100% locally** on your machine after the pre-trained Real-ESRGAN `.pth` weights (~64 MB each) are downloaded on first use.
- GPU acceleration in the CUDA 13.0 build requires an NVIDIA GPU with **Driver 580+** (`CUDA Version: 13.0+` in `nvidia-smi`). Machines without an NVIDIA GPU or with an older driver automatically fall back to CPU processing (which works cleanly but is significantly slower).
- Version 1.0.0 caps output dimensions at `4096px` by default (adjustable via `resize.max_dimension` in `img_resizer_config.yaml`).
- Image Resizer has currently been tested on Windows 11.

## Requirements

- Windows 10 / 11 (64-bit)
- No separate Python installation is required when using the standalone executable bundle (`img_resizer.exe` + `_internal\`).
- Python 3.13+ if running from source.

## Disclaimer

Image Resizer is provided **"as is" and "as available,"** without any express or implied warranties, to the fullest extent permitted by applicable law.

There is no guarantee that the tool will work without errors, meet every user's requirements, or receive future updates, new features, bug fixes, maintenance, or technical support. The author has no obligation to continue developing or maintaining the project.

You are responsible for reviewing and verifying your input and output images before modifying, sharing, or deleting original files (for example, if `overwrite: true` is enabled or when downloading third-party model weights).

To the fullest extent permitted by applicable law, the author shall not be liable for any loss, damage, or other consequences arising from the use of, inability to use, or reliance on this tool or its generated output.

## Version

Current application version: **1.0.0**

## License

Image Resizer is distributed under the **Image Resizer Custom Free Distribution License**. Free non-commercial use, modification, and redistribution are permitted under the license terms, subject to attribution requirements and restrictions on commercial use and commercial benefit.

Commercial use or commercial benefit connected to Image Resizer requires prior written permission from the copyright holder.

The software is provided "as is", without warranty. No updates, bug fixes, technical support, or future features are guaranteed.

See the [LICENSE](LICENSE) file for the complete terms and third-party scope notice.
