# Infraspect

Edge inspection pipeline for UAVs and field robotics surveying concrete civil infrastructure (bridges, tunnels, retaining walls, pavements).

## What It Does

- **Three-Stage Pipeline**: Restores degraded RGB frames (`models/`), localizes structural anomalies against uncracked concrete baselines, and classifies defects into 6 classes (*Background, Crack, Spalling, Corrosion Stain, Efflorescence, Exposed Rebars*).
- **Switchable Backbones & C++ Bridge**: Supports CNN and SNN ONNX models (`exports/`) with a C++ PyBind11 extension (`src_cpp/`).
- **Interactive HUD & Reporting**: Provides OpenCV and DearPyGui live inspection dashboards (`scripts/gui_dashboard.py`) and generates HTML, JSON, and PDF inspection reports mapped to AASHTO Condition States (`CS1`–`CS4`) via `infraspect-report`.

## Setup

Prerequisites: Python 3.10–3.12, CMake (3.20+), a C++17 compiler, and OpenCV C++ (`libopencv-dev` on Ubuntu or `brew install opencv` on macOS).

```bash
git clone https://github.com/wwwrryyy/infraspect.git
cd infraspect
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cmake -B src_cpp/build -S src_cpp
cmake --build src_cpp/build --config Release
```

## Usage & Testing

Launch the inspection HUD:

```bash
python scripts/gui_dashboard.py --gui cv --arch cnn
python scripts/gui_dashboard.py --gui dpg --arch snn
python scripts/gui_dashboard.py --gui cv --headless --frames 10
```

HUD controls:
- `C` / `Tab`: Switch between SNN and CNN models
- `+` / `-`: Adjust detection sensitivity
- `G`: Toggle crack width overlay
- `Space`: Pause / resume video stream
- `S`: Save diagnostic snapshot
- `Q` / `Esc`: Quit and flush telemetry

Generate an inspection report (install package with `pip install -e .` to use CLI entry points like `infraspect-hud` and `infraspect-report`):

```bash
infraspect-report --db civil_inspection_telemetry.db --asset-id "Bridge Pier #4B - North Span" --output inspection_report.html --json-output inspection_report.json
infraspect-report --db civil_inspection_telemetry.db --output inspection_report.pdf
```

Run tests:

```bash
pytest tests/ -v
```

## License

[MIT](./LICENSE).
