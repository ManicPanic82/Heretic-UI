# Heretic UI

A Windows-first desktop control centre for [Heretic](https://heretic-project.org), built with Python and PySide6.

Heretic UI is a separate front end. It does not fork, patch, or bundle the Heretic engine. It installs the engine into its own Python virtual environment, installs PyTorch separately for the chosen accelerator, writes an isolated Heretic 2.x configuration per run, launches the real Heretic CLI, streams its output, and brokers Heretic's interactive prompts into native dialogs.

## Compatibility

- **Heretic:** 2.x only. The installer constrains PyPI installs to **heretic-llm>=2.0,<3.0**, and the UI checks the installed version before allowing a run.
- **Python:** 3.10 or later for the Heretic environment.
- **PyTorch:** 2.6 or later, selected for the user's CPU/GPU platform.
- **Desktop:** Windows 10/11 first. The source is portable to Linux where PySide6 and the required Qt runtime libraries are available.

The PyPI release page lists Heretic 2.1.0, published on 8 November 2026. The original GitHub repository is archived, so PyPI is the recommended source. GitHub, Codeberg and extracted local release folders remain available as explicit alternatives. See the [Heretic installation guide](https://heretic-project.org/installation), [PyPI package](https://pypi.org/project/heretic-llm/), and [upstream repository](https://github.com/p-e-w/heretic).

> Heretic 1.x configuration files are not compatible with Heretic 2.x. The UI detects a common legacy configuration shape and warns before launching. Import a v2-compatible TOML file or use the generated v2 settings.

## What is included

### Installation and hardware

- Creates a dedicated Heretic virtual environment, separate from other Python and AI projects.
- Installs PyTorch and Heretic as separate operations.
- Supports PyPI, GitHub, Codeberg, and an extracted local release folder.
- Detects Heretic/PyTorch versions, CUDA visibility, GPU names and VRAM.
- Shows live CPU, system RAM, NVIDIA GPU utilisation, VRAM and temperature while a run is active.
- Remembers the selected environment, workspace, model and PyTorch install command.

### Model modification

- Hugging Face model IDs and local model folders.
- ARA and directional Abliteration modifiers.
- Dtype order, no quantization or bitsandbytes 4-bit quantization.
- Automatic or manual batch sizing, maximum batch probe, output offload, response length and trial counts.
- Full editable Heretic 2.x TOML, including custom scorer/modifier plugins, datasets, prompt prefixes, seed, device maps and per-device memory limits.
- Import and export TOML presets. This includes Heretic's own config.default.toml, config.noslop.toml, config.nohumor.toml, config.nosyco.toml, config.emotions.toml and config.terse.toml files.

### Run workflow

- Per-run workspace, config.toml, metadata and persistent heretic-ui.log.
- Live engine output, phase detection and trial counter.
- Native dialogs for checkpoint decisions, Pareto trial selection, additional trials, export strategy, save folder, Hugging Face upload/visibility/reproducibility options, chat and benchmark selection.
- A Run History screen to reopen a run folder and resume/view its checkpoint results.
- Quick, Balanced and Quality speed profiles that adjust only trial counts and the existing fast-evaluation setting; all other hardware and optimizer settings remain under your control.
- Per-run performance reports (`performance.json`) with wall-clock duration, observed phase/trial timing and sampled CPU, RAM, GPU utilization, VRAM and temperature. Run History shows elapsed time and average time between trials for comparison.
- Batched log rendering to reduce UI repaint overhead during high-volume optimizer output.
- Graceful interrupt requests so Heretic can finish the current operation and preserve completed trials where supported. A timed forced stop remains available if a process will not exit.

### Reproduction and Grimoire

- Reproduce a model from its reproduce.json manifest.
- Collect public manifests into a local Heretic Grimoire archive.

## Install from source

Install Python 3.10+ first. In PowerShell:

    git clone https://github.com/ManicPanic82/Heretic-UI.git
    Set-Location Heretic-UI

    py -3.11 -m venv .venv
    .\.venv\Scripts\Activate.ps1

    python -m pip install --upgrade pip
    python -m pip install -e .
    python -m heretic_ui

Or run **.\run.ps1** from the repository folder. It creates the UI development environment, installs the UI dependencies and launches the application.

## Install and configure Heretic

1. Open **Install** and create the separate Heretic environment.
2. Install PyTorch 2.6+ using the command from the [official PyTorch selector](https://pytorch.org/get-started/locally/). The prefilled command is a CUDA 12.4 starter for the GTX 1660 workstation profile. Change it when using different hardware.
3. Install Heretic from PyPI (recommended), GitHub, Codeberg, or an extracted release folder.
4. Refresh the installation check. A supported Heretic 2.x and PyTorch 2.6+ installation are required before starting a run.

PyTorch wheels are accelerator-specific. Do not blindly reuse the prefilled NVIDIA command on an AMD or CPU-only machine. PyTorch's official [Get Started](https://docs.pytorch.org/get-started/) page explains how to select the matching Windows/Pip/CUDA combination.

## Run a model

1. Open **New Run**.
2. Enter a Hugging Face model ID, or browse to a local model folder.
3. Select the modifier and the desired quantization/dtype/batch settings.
4. Set trial counts and the run workspace.
5. Optional: import an upstream TOML preset.
6. Start the run. Heretic downloads required model and dataset assets and shows interactive decisions as native dialogs.
7. Use the Pareto trial dialog to choose a result, then save/export, upload, chat or benchmark.

Open **Advanced Config** to edit the complete TOML generated from the basic controls. The validator checks TOML syntax and common Heretic 2.x structure; Heretic remains the authoritative validator for plugin imports, dataset IDs, dataset columns, model architectures and runtime compatibility.

Open **Run History** to inspect previous runs and resume a checkpoint. Runs retain their configuration, metadata, log and Heretic checkpoint folder.

## Hardware notes

Heretic's tutorial gives a rough planning estimate of around 2.5 GB of VRAM per billion model parameters without quantization. Its 4-bit bitsandbytes option can reduce VRAM requirements substantially, but actual usage depends on architecture, batch size, sequence length, intermediate tensors and runtime overhead. Treat the estimate as a planning aid, not a fit guarantee.

CPU-only processing is supported by Heretic but is described upstream as orders of magnitude slower and suitable only for tiny models. This UI asks for confirmation before proceeding when PyTorch cannot see CUDA.

## Windows packaged build

The **Build Windows desktop app** GitHub Actions workflow creates a Windows folder build and a **HereticUI-Windows.zip** artifact. Run it from the Actions tab (or push a v* tag). Extract the artifact and launch **HereticUI.exe**.

The packaged UI still needs an installed Python 3.10+ interpreter (and the Python Launcher on Windows is recommended) to create the separate Heretic environment. It does not bundle PyTorch, CUDA, model weights or Heretic itself. Install those in the **Install** screen so the backend can match the actual hardware.

## Development and tests

    python -m pip install -e ".[dev]"
    python -m compileall -q src tests
    python -m pytest -q

GitHub Actions tests Windows and Linux on Python 3.11 and 3.12, including an offscreen Qt startup smoke test.

## Safety, privacy and data

- The UI does not request or store Hugging Face access tokens itself. Heretic's own Hugging Face integration handles authentication; tokens are entered only in Heretic's prompt dialog.
- Heretic's optional in-context Python shell gives full system access to the Heretic session. The UI does not enable it by default.
- Model repositories and custom model code are external content. Only load models you trust.
- Run folders can contain configuration, logs, checkpoint journals, metadata and large model weights. Treat them as sensitive and large.
- The original Heretic engine remains separately installed. The UI runner patches only the questionary prompt factories in the child process; it does not modify Heretic's source files.

## License

Heretic UI is MIT licensed. Heretic itself is distributed separately under its own AGPL-3.0-or-later licence. Installing or running Heretic UI does not relicense or bundle the upstream engine.
