# Heretic UI

A native Windows-first PySide6 desktop interface for the Heretic language-model modification tool.

Heretic UI is a separate front end. It does not fork, patch, or bundle the Heretic engine. It creates a dedicated Python environment, lets you install PyTorch for your accelerator, writes a per-run `config.toml`, launches Heretic, streams its output, and converts Heretic's interactive questions into native dialogs.

## Current compatibility target

- Heretic stable PyPI package: `heretic-llm` (the UI installs the current stable release by default).
- Python 3.10 or later.
- PyTorch 2.6 or later, installed separately for the user's accelerator.
- Heretic 2.x TOML configuration.
- Windows 10/11 first; the application is kept portable where practical.

**Upstream status:** the original `p-e-w/heretic` GitHub repository was archived on 28 November 2026. PyPI still provides the 2.1.0 release published on 8 November 2026. The UI therefore recommends the stable PyPI installation and treats Git installs as an advanced, explicitly chosen route. See the upstream [repository](https://github.com/p-e-w/heretic), [PyPI package](https://pypi.org/project/heretic-llm/), and the [Heretic installation guide](https://heretic-project.org/installation).

## Features

- Dedicated Heretic virtual environment; does not overwrite another Python/AI environment.
- Separate PyTorch and Heretic installation actions.
- Hardware/environment checks for Python, PyTorch, CUDA availability, GPU names, and VRAM.
- Run setup for a Hugging Face model ID or a local model folder.
- Core controls for dtype, 4-bit quantization, batch sizing, CPU output offload, trial count, modifier, and run workspace.
- Per-run TOML configuration, leaving upstream defaults and other runs untouched.
- Live Heretic output, phase detection, trial progress, and graceful stop.
- Native dialogs for Heretic's interactive trial selection, export options, save paths, Hugging Face upload choices, chat input, and benchmark choices.
- Checkpoint reuse through Heretic's own checkpoint mechanism.

## Install the UI

Use Python 3.10+:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python -m heretic_ui
```

The UI creates a separate Heretic environment under the Windows Local AppData folder by default. In the **Install** page, create that environment, install a suitable PyTorch build, then install Heretic.

Do not blindly install PyTorch from a generic command. Choose the wheel matching your NVIDIA CUDA or AMD ROCm setup on the [official PyTorch selector](https://pytorch.org/get-started/locally/). The UI does not silently replace or downgrade PyTorch.

## First run

1. Open **Install** and create the isolated Heretic environment.
2. Install PyTorch in that environment using the official selector's command.
3. Install Heretic from PyPI.
4. Open **New Run**, enter a Hugging Face model ID (or browse to a local model folder), and configure the run.
5. Start the run. Heretic's interactive decisions appear as native UI dialogs.
6. Choose a Pareto-optimal trial, then save, upload, chat with, or benchmark the resulting model from the dialogs.

Heretic downloads model and dataset assets as required. Ensure you have enough disk space and a stable network connection for Hugging Face downloads.

## Hardware notes

Heretic's tutorial gives a rough planning estimate of around 2.5 GB of VRAM per billion model parameters without quantization. Its 4-bit bitsandbytes option can reduce VRAM requirements substantially, but actual usage also depends on architecture, batch size, sequence length, and other runtime overhead. The UI reports detected hardware and warns about likely pressure; it does not promise that a model will fit.

CPU-only operation is supported by Heretic but is described upstream as orders of magnitude slower and suitable only for tiny models.

## Safety and privacy

- The UI does not request or store Hugging Face access tokens itself. Heretic's own Hugging Face integration handles authentication.
- Never enable Heretic's in-context Python shell unless you understand that it provides full system access to the Heretic session.
- Model repositories and custom model code are external content. Only load models you trust.
- Run folders may contain model metadata, logs, configurations, checkpoints, and exported model weights. Treat them as sensitive and large.

## Development

```powershell
python -m pip install -e ".[dev]"
python -m pytest
```

The runner bridge is deliberately small: it replaces the interactive prompt factories used by Heretic with a JSON request/response bridge. The Heretic package itself remains an independent installed dependency.
