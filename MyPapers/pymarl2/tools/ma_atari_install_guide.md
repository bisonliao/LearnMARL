# Multi-Agent Atari install guide for PyMARL2

This guide installs the backend needed by `env: ma_atari`.

The error:

```bash
AutoROM: command not found
```

means the `AutoROM` Python package is not installed in the active environment, or its script directory is not on `PATH`. In the current `pymarl2` env, `pettingzoo==1.24.3` and `multi-agent-ale-py==0.1.11` are present, but `AutoROM` is missing.

References:

- PettingZoo Atari docs: https://pettingzoo.farama.org/environments/atari/
- AutoROM: https://github.com/Farama-Foundation/AutoROM

## Recommended install

Activate the target environment first:

```bash
conda activate pymarl2
```

Run a dry run:

```bash
bash tools/install_ma_atari_py38.sh
```

Install backend packages and ROMs:

```bash
APPLY=1 ACCEPT_ATARI_ROM_LICENSE=1 bash tools/install_ma_atari_py38.sh
```

By default, ROMs are installed under:

```bash
/home/bison/pymarl2/.roms/atari
```

Use a shared ROM directory on servers:

```bash
APPLY=1 ACCEPT_ATARI_ROM_LICENSE=1 ROM_DIR=/data/atari_roms bash tools/install_ma_atari_py38.sh
```

If the server already has ROMs:

```bash
APPLY=1 INSTALL_ROMS=0 ROM_DIR=/data/atari_roms bash tools/install_ma_atari_py38.sh
```

## Manual fix for `AutoROM: command not found`

```bash
python -m pip install "AutoROM[accept-rom-license]"
```

Then try:

```bash
AutoROM --accept-license --install-dir /home/bison/pymarl2/.roms/atari
```

If the command still is not on `PATH`, locate the environment script directory:

```bash
python - <<'PY'
import sysconfig
print(sysconfig.get_path("scripts"))
PY
```

Then run the command by absolute path, for example:

```bash
/home/bison/.conda/envs/pymarl2/bin/AutoROM --accept-license --install-dir /home/bison/pymarl2/.roms/atari
```

## Verify the environment

```bash
PYTHONPATH=src python - <<'PY'
from envs import REGISTRY

env = REGISTRY["ma_atari"](
    map_name="space_invaders_v2",
    obs_type="ram",
    max_cycles=10,
    auto_rom_install_path="/home/bison/pymarl2/.roms/atari",
)
print(env.get_env_info())
env.close()
PY
```

Expected shape with RAM observations:

```text
state_shape=128, obs_shape=128, n_agents=2
```

## Smoke training

```bash
PYTHONPATH=src python src/main.py --config=qmix --env-config=ma_atari with \
  env_args.auto_rom_install_path=/home/bison/pymarl2/.roms/atari \
  use_cuda=False \
  use_tensorboard=False \
  t_max=1000 \
  batch_size_run=2 \
  buffer_size=4 \
  batch_size=2
```

KAN-QMIX smoke:

```bash
PYTHONPATH=src python src/main.py --config=kan_qmix_2c_fair --env-config=ma_atari with \
  env_args.auto_rom_install_path=/home/bison/pymarl2/.roms/atari \
  use_cuda=False \
  use_tensorboard=False \
  t_max=1000 \
  batch_size_run=2 \
  buffer_size=4 \
  batch_size=2
```

Other supported maps:

```bash
env_args.map_name=pong_v3
env_args.map_name=entombed_cooperative_v3
```

## Notes for servers

- Keep `pettingzoo==1.24.3` for this Python 3.8 environment.
- Use `ROM_DIR` to point every run at the same ROM directory.
- Do not commit `.roms/` or downloaded ROM files.
- The script writes snapshots under `results/env_snapshots/` with `pip freeze` and rollback notes.
