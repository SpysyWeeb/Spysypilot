#!/usr/bin/env python3
"""Make the file for the windows of the comma 3X's cameras (window.py). Without it modeld sends the whole pictures to the Chestnut. Run it once by hand,
in the openpilot folder of the parked comma 3X with the Chestnut on, and again when window.SIZES or tinygrad changes:
  PYTHONPATH=$PWD openpilot/selfdrive/modeld/parallax/vision/make_window.py
It takes the file only when it gives the same input of the big model as the whole pictures do."""
import os
import pickle
import subprocess
import sys
from pathlib import Path

# what compile_window_warp.py asks for, before tinygrad is imported
SETTINGS = {'GMMU': '0', 'AM_POWER_LIMIT': '100', 'DEV': 'USB+AMD:LLVM', 'JIT_BATCH_SIZE': '0', 'HCQ2': '1', 'TC_OPT': '2', 'TC_MIN_GLOBALS': '32'}
for name, value in SETTINGS.items():
  os.environ.setdefault(name, value)

import numpy as np
from tinygrad.codegen.compile import lower_and_compile
from tinygrad_repo.examples.openpilot.helpers import allocate_inputs, benchmark

from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.modeld.helpers import MODELS_DIR
from openpilot.selfdrive.modeld.parallax.vision.window import SIZES, cut, window_bytes, window_start, window_warp_path
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

CAMERAS = DEVICE_CAMERAS['tizi', 'ox03c10']
WIDTH, HEIGHT = CAMERAS.narrow_road.width, CAMERAS.narrow_road.height
CALIBRATIONS = [[0., 0., 0.], [.01, -.08, .06], [-.01, .16, -.06]]


def run(path, **arrays):
  with open(path, 'rb') as f:
    warp = pickle.load(f)
  warp['run'].captured._linear = lower_and_compile(warp['run'].captured._linear)

  def fill(views):
    for name, array in arrays.items():
      views[name][...] = array
  return benchmark(warp['run'], **allocate_inputs(warp['input_specs'], fill))[0]


def check(window_path, whole_path):
  """Both warps make the same input of the big model from the same pictures. A place right between two pixels can be rounded to either of them"""
  stride, y_height, uv_height, _ = get_nv12_info(WIDTH, HEIGHT)
  sizes = SIZES[WIDTH, HEIGHT]
  pictures = np.random.default_rng(0).integers(0, 256, (2, stride * (y_height + uv_height)), dtype=np.uint8)
  for calibration in CALIBRATIONS:
    transforms = np.array([get_warp_matrix(np.array(calibration), camera.intrinsics, big)
                           for camera, big in ((CAMERAS.narrow_road, False), (CAMERAS.wide_road, True))], np.float32)
    starts, windows = [], [np.empty(window_bytes(size), np.uint8) for size in sizes]
    for i, size in enumerate(sizes):
      start = window_start(transforms[i], size, WIDTH, HEIGHT)
      assert start is not None
      cut(windows[i], pictures[i], start, size, stride, y_height)
      starts.append(start)
    different = np.mean(run(window_path, input_frame=np.concatenate(windows), M_inv=transforms, start=starts) !=
                        run(whole_path, input_frame=pictures, M_inv=transforms))
    if different > 1e-4:
      sys.exit(f"The window does not give the same picture, {different:.2%} of the bytes differ. Nothing is changed.")


if __name__ == '__main__':
  if not Params().get_bool("IsOffroad"):
    sys.exit("Turn the car off first: the model needs the Chestnut while it is on.")
  path = window_warp_path(WIDTH, HEIGHT)
  new = path.with_suffix('.pkl.new')
  environment = os.environ | {'PYTHONPATH': f'{BASEDIR}:{BASEDIR}/tinygrad_repo'}
  subprocess.run([sys.executable, Path(__file__).with_name('compile_window_warp.py'), str(WIDTH), str(HEIGHT), new], env=environment, check=True)
  check(new, MODELS_DIR / f'big_driving_warp_{WIDTH}x{HEIGHT}_tinygrad.pkl')
  os.replace(new, path)
  print(f"{path.name} is in place, modeld takes it at its next start")
