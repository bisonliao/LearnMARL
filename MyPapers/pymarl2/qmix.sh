#!/bin/bash
set -e

#CONFIGS=(kan_qmix_harder qmix vdn iql comma vmix)
CONFIGS=(qmix)
#MAPS=(5m_vs_6m 2c_vs_64zg bane_vs_bane 3s_vs_5z MMM2 27m_vs_30m)
MAPS=(5m_vs_6m 2c_vs_64zg bane_vs_bane MMM2)
SEEDS=(42 31 7 132 56)

for config in "${CONFIGS[@]}"; do
  for map in "${MAPS[@]}"; do
    for seed in "${SEEDS[@]}"; do

#      if [[ "${map}" == "bane_vs_bane" && ( "${seed}" == "42" || "${seed}" == "31" || "${seed}" == "7" ) ]]; then
#        echo "Skipping config=${config}, map=${map}, seed=${seed}"
#        continue
#      fi

      extra_args=()
      if [[ "${map}" == "bane_vs_bane" ]]; then
        extra_args=(batch_size_run=4 buffer_size=2500 batch_size=64 t_max=1000000)
      fi
      if [[ "${map}" == "27m_vs_30m" ]]; then
        extra_args=(batch_size_run=4 buffer_size=2500 batch_size=64)
      fi

      echo "Running config=${config}, map=${map}, seed=${seed}"
      python src/main.py --config="${config}" --env-config=sc2 with env_args.map_name="${map}" seed="${seed}" "${extra_args[@]}"
    done
  done
done
~

