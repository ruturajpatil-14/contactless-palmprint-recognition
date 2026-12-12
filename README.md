# Contactless Palmprint Recognition

This repository reconstructs a contactless palmprint recognition academic project as a local, consent-based Python prototype. It will compare VGG16, ResNet18 and MobileNetV2 on the Tongji benchmark and demonstrate claimed-identity verification locally.

- [Project status](docs/PROJECT_STATUS.md)
- [Project plan and analysis](docs/PROJECT_PLAN.md)
- [Pipeline diagrams](docs/ARCHITECTURE.md)
- [Research and dataset access](docs/RESEARCH_REFERENCES.md)

Keep the original report, biometric data and all generated models private. Current model results are pending.

## Native setup

From this repository with native Python 3.11:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.config
python -m src.config --device cpu
```

The first check selects CUDA, MPS or CPU in that order. The CPU flag is available for machines or operations that need it.
