# CanalGuard AI

Offline computer vision for preliminary inspection of open concrete roadside drainage canals. Two independent object detectors identify visible concrete cracks/spalling and floating garbage/aquatic vegetation. The app provides preliminary maintenance recommendations, not structural safety certification.

## Project status
Dataset engineering. Environment setup and initial archive inspection are reported complete. EDA, annotation validation, training, evaluation, export and mobile implementation remain pending. No measured model results yet.

## Repository layout
```
CanalGuard-AI/
  datasets/raw/{damsegment,banjarmasin}/
  datasets/processed/{damage,waste}/
  notebooks/
  src/{preprocessing,training,evaluation,inference,optimization,assessment}/
  configs/
  models/{pretrained,trained,exported}/
  experiments/{damage,waste}/
  tests/test_images/local_canals/
  reports/
  mobile/
  docs/
  requirements.txt
  AGENTS.md
  README.md
```
This documentation bundle does not create training code or datasets.

## Setup (WSL2 Ubuntu)
Use the existing environment if configured. For a new environment:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Install CUDA-compatible PyTorch and torchvision using the official selector first:
# https://pytorch.org/get-started/locally/
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
python -m pip freeze > requirements-lock.txt
```
Use a separate compatible export environment later. Do not replace a working CUDA installation blindly.

## Datasets
- Damage: [DamSegment](https://data.mendeley.com/datasets/z5z6gtt5t4/1) → `datasets/raw/damsegment/`.
- Waste: [Banjarmasin](https://data.mendeley.com/datasets/j26w4m645z/2) → `datasets/raw/banjarmasin/`.

Verify licenses, actual annotations and class mappings before use or redistribution. Keep original archives unchanged. Dataset sources are selected, but their contents have not been independently verified in this bundle.

## Documentation
- [Project specification](docs/PROJECT.md)
- [Dataset engineering](docs/DATASET.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Experiments](docs/EXPERIMENTS.md)
- [Task checklist](docs/TASK.md)
- [AI mentoring rules](AGENTS.md)

## Next step
Start EDA in `notebooks/01_damage_dataset_analysis.ipynb`, then repeat for waste. Validate labels and group splits before training. See DATASET.md for the acceptance gate.

## Licensing and limitations
Project code license is not yet selected. Dataset, pretrained model and deployment library licenses must be checked separately (including Ultralytics licensing before redistribution or commercial deployment). This is an educational prototype. It cannot certify canal safety, detect hidden defects or prescribe structural repairs.
