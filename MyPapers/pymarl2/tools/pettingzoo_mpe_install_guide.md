# PettingZoo MPE install guide for the current `pymarl2` env

Current environment observed on 2026-06-17:

- Python: `3.8.20`
- Pip: `24.2`
- Env Python: `/home/bison/.conda/envs/pymarl2/bin/python`
- Installed: `gym==0.11.0`, editable OpenAI `multiagent==0.0.1`, `numpy==1.24.3`, `scipy==1.10.1`
- Not installed: `pettingzoo`, `mpe2`, `gymnasium`, `cloudpickle`, `supersuit`

Because this environment is Python 3.8, use the PettingZoo MPE route:

```bash
pettingzoo==1.24.3
gymnasium==0.29.1
```

Do not install `mpe2` here unless the environment is upgraded to Python 3.9+.

## 1. Dry-run and snapshot only

This records package versions and pip resolution without changing the env:

```bash
bash tools/install_pettingzoo_mpe_py38.sh
```

The dry-run writes a timestamped folder under:

```bash
results/env_snapshots/
```

Look at:

- `initial/pip-show-targets.txt`
- `initial/pip-freeze-all.txt`
- `initial/conda-explicit.txt`
- `install.log`
- `ROLLBACK_NOTES.txt`

## 2. Install

This records snapshots before/after install, then verifies both PettingZoo and the PyMARL2 MPE wrapper:

```bash
APPLY=1 bash tools/install_pettingzoo_mpe_py38.sh
```

For headless training, do not install render deps. Rendering deps can pin or downgrade `pygame`.

If you explicitly need PettingZoo rendering later:

```bash
APPLY=1 INSTALL_RENDER_DEPS=1 bash tools/install_pettingzoo_mpe_py38.sh
```

## 3. Smoke test after install

```bash
PYTHONPATH=src python src/main.py --config=qmix --env-config=mpe with \
  use_cuda=False \
  use_tensorboard=False \
  t_max=200 \
  batch_size_run=2 \
  buffer_size=4 \
  batch_size=2
```

KAN-QMIX smoke:

```bash
PYTHONPATH=src python src/main.py --config=kan_qmix --env-config=mpe with \
  use_cuda=False \
  use_tensorboard=False \
  t_max=200 \
  batch_size_run=2 \
  buffer_size=4 \
  batch_size=2
```

## 4. Rollback notes

Each script run writes `ROLLBACK_NOTES.txt`.

The most useful rollback baseline is:

```bash
results/env_snapshots/<run>/initial/pip-freeze-all.txt
```

Lightweight rollback:

```bash
python -m pip install -r results/env_snapshots/<run>/initial/pip-freeze-all.txt
python -m pip uninstall -y pettingzoo gymnasium farama-notifications cloudpickle
python -m pip check
```

If `initial/conda-explicit.txt` exists, a cleaner restore is:

```bash
conda create -n pymarl2_restore --file results/env_snapshots/<run>/initial/conda-explicit.txt
```
