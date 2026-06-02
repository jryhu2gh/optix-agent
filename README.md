# OptixAgent

Agent-driven automatic optics design system powered by Claude. Translates natural-language instructions into simulation tool calls across three optical domains: geometric optics, wave optics (FDTD), and Fourier optics.

## Architecture

```
User (terminal)
  |
  v
CLI  -->  AgentOrchestrator  -->  Claude API (tool use)
                |
                v
          ToolsRegistry.dispatch()
                |
        +-------+-------+-------+
        |       |       |       |
   Optiland  FDTDX  TorchOptics  Synthesis
  (geometric) (FDTD)  (Fourier)   (1st principles)
```

The agent operates as a **tool operator** -- the user provides optics domain expertise, and the agent faithfully executes simulation tools, reports results, and iterates.

## Features

### Geometric Optics (Optiland)
- Create/modify lens systems (surfaces, materials, apertures, fields)
- Paraxial analysis (EFL, BFL, FNO, pupils)
- Ray tracing and spot diagrams
- Aberration analysis (Seidel coefficients, wavefront, Zernike)
- MTF, PSF, encircled energy, distortion, field curvature
- Optimization (LeastSquares, DualAnnealing, DifferentialEvolution, BasinHopping)
- GlassExpert categorical glass optimization
- 2D layout drawing

### First-Principles Lens Synthesis
- Thin-lens power distribution (Petzval sum, achromatism constraints)
- Glass selection from Schott/Ohara/Hoya catalogs
- Thin-to-thick lens conversion with aberration-aware bending
- End-to-end synthesis from specs to Optiland prescription
- Validation against known design forms (Cooke Triplet, Tessar, Double Gauss, Petzval, Telephoto, Retrofocus)

### Wave Optics / FDTD (FDTDX)
- Phase profile computation (metalens, beam deflector, vortex, axicon)
- Unit cell library management and on-demand simulation
- Metasurface assembly (phase map to unit cell placement)
- Multi-scale simulation (FDTDX near-field to TorchOptics far-field)
- FDTD simulation setup (objects, sources, detectors)
- Template library for common structures

### Fourier Optics (TorchOptics)
- Field creation (Gaussian, plane wave, Laguerre-Gaussian modes)
- Optical system building with ordered elements
- Angular spectrum propagation
- Diffractive optical element (DOE) creation and inverse design
- Zernike decomposition
- GPU-accelerated via PyTorch

### Cross-Domain
- External optimizers (scipy, pymoo, optuna)
- File I/O (Zemax .zmx, JSON, CSV)
- Analysis comparison and tolerancing

## Requirements

- Python 3.10+
- Anthropic API key
- NVIDIA GPU recommended (required for FDTD and TorchOptics)

## Installation

```bash
git clone https://github.com/jryhu2gh/optix-agent.git
cd optix-agent

# Core + geometric optics
pip install -e ".[geometric,dev]"

# All domains (adds TorchOptics, pymoo, optuna)
pip install -e ".[all]"

# FDTD (requires CUDA)
pip install fdtdx[cuda12]
```

## Configuration

```bash
cp .env.example .env
```

Edit `.env` with your settings:

```
ANTHROPIC_API_KEY=sk-ant-your-key-here
OPTIX_MODEL=claude-sonnet-4-6
OPTIX_OUTPUT_DIR=./output
OPTIX_GPU_DEVICE=cuda:0
```

## Usage

```bash
optix
```

```
   ____        __  _       ___                    __
  / __ \____  / /_(_)  __ /   | ____ ____  ____  / /_
 / / / / __ \/ __/ / |/_/ / /| |/ __ `/ _ \/ __ \/ __/
/ /_/ / /_/ / /_/ />  < / ___ / /_/ /  __/ / / / /_
\____/ .___/\__/_/_/|_|/_/  |_\__, /\___/_/ /_/\__/
    /_/                      /____/

> Design a 4-element f/2.8 lens, 35mm EFL, visible band. Name "f28_v1".
> Optimize all radii and conics. Minimize RMS spot size. Keep EFL within 1%.
> Show me the spot diagram and MTF.
> Export as Zemax file.
```

### CLI Commands

| Command | Description |
|---------|-------------|
| `/quit` | Exit |
| `/history` | Show recent operations |
| `/designs` | List all designs in the session |
| `/undo` | Undo last design modification |
| `/clear` | Clear conversation (keeps designs) |
| `/help` | Show help |

## Project Structure

```
optix-agent/
├── pyproject.toml
├── .env.example
├── src/optix/
│   ├── main.py                  # Entry point
│   ├── cli.py                   # Terminal I/O loop
│   ├── config.py                # Configuration (paths, GPU, model)
│   ├── agent/
│   │   ├── orchestrator.py      # Claude API conversation loop + tool dispatch
│   │   ├── tools_registry.py    # Tool collection and routing
│   │   └── system_prompt.py     # System prompt
│   ├── synthesis/               # First-principles lens design
│   │   ├── thin_lens.py         # Power distribution engine
│   │   ├── glass_selection.py   # Achromatic glass pairing
│   │   ├── thick_lens.py        # Thin-to-thick conversion
│   │   ├── aberration_targets.py # Bending for min aberration
│   │   ├── forms_library.py     # Known design form catalog
│   │   └── validation.py        # Synthesis quality checker
│   ├── fdtd_synthesis/          # FDTD design generation
│   │   ├── phase_profiles.py    # Target phase computation
│   │   ├── unit_cell.py         # Unit cell library
│   │   ├── assembly.py          # Phase map to geometry
│   │   ├── multiscale.py        # FDTDX-TorchOptics bridge
│   │   └── templates.py         # Template loader
│   ├── design_forms/            # JSON catalog of classic lenses
│   │   ├── cooke_triplet.json
│   │   ├── tessar.json
│   │   ├── double_gauss.json
│   │   ├── petzval.json
│   │   ├── telephoto.json
│   │   └── retrofocus.json
│   ├── tools/                   # Claude tool implementations
│   │   ├── base.py              # BaseTool ABC + ToolResult
│   │   ├── optiland_tools.py    # 18 geometric optics tools
│   │   ├── synthesis_tools.py   # 7 synthesis tools
│   │   ├── fdtdx_tools.py       # 14 FDTD tools
│   │   ├── torchoptics_tools.py # 10 Fourier optics tools
│   │   ├── optimization_tools.py
│   │   ├── file_tools.py
│   │   └── analysis_tools.py
│   ├── state/                   # Session management
│   │   ├── session.py           # SessionState
│   │   ├── design_store.py      # Named design registry + undo
│   │   └── history.py           # Operation log
│   └── results/                 # Output handling
│       ├── handler.py           # Save plots and data
│       └── formatters.py        # Format metrics as tables
└── tests/
    ├── test_foundation.py
    ├── test_synthesis.py
    ├── test_optiland_tools.py
    ├── test_fdtdx_tools.py
    └── test_torchoptics_tools.py
```

## Tool Count

| Domain | Tools |
|--------|-------|
| Optiland (geometric) | 18 |
| Synthesis (first principles) | 7 |
| FDTDX (wave/FDTD) | 14 |
| TorchOptics (Fourier) | 10 |
| Optimization | 4 |
| File I/O | 4 |
| Analysis | 2 |
| **Total** | **59** |

## Running Tests

```bash
pytest tests/ -v
```

## License

MIT
