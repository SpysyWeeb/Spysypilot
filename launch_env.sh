#!/usr/bin/env bash

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1

if [ -z "$AGNOS_VERSION" ]; then
  # not comma's: StarPilot's 20.8.4, which is comma's 20.8 with Bluetooth, for the link to the phone (its boot, system, xbl and abl are in agnos.json)
  export AGNOS_VERSION="20.8.4"
fi

export STAGING_ROOT="/data/safe_staging"
