"""Names of the driving models, for the onroad screen (fork only).

The screen knows a model by the size in bytes of its file, which is cheap to read and differs between the models named
here. A retrained model can keep the size of the one before it, so each entry also holds the file's sha256, which the
tree test checks.
"""
from functools import cache
from pathlib import Path

from openpilot.selfdrive.modeld.helpers import MODELS_DIR, modeld_pkl_path

BIG_MODEL_PATH = modeld_pkl_path(chestnut=True)  # runs on the Chestnut eGPU dock
SMALL_MODEL_PATH = MODELS_DIR / 'driving_supercombo.onnx'  # compiled into driving_tinygrad.pkl by the build

# file size -> (name, sha256): the `size` and `oid` lines of the git LFS pointer the model came in with
MODELS = {
  764_648_487: ('Springbock', '165e00a350b6361bf8fb06c296fb8e5f1f5b65464b48836bb88080f32d2b1ed0'),  # big, commaai/openpilot#39609
  767_228_907: ('Light-speed 2', 'b4dead3ee091d66ab002a6b8e716c26f4f79e3c931e4be5f48e017ba92f6e960'),  # big, #39236
  69_671_018: ('Cheddar', '350a47ea36e554fb71634c7361b2c2a2a3da07ecb211a4c6cff3d2c3013d1d82'),  # small, #39255
  69_700_577: ('Smoked Cheddar', '1fde7dcba06458495ceefed58cc62757ffa236972eb38446540208704d4c3716'),  # small, #39443
  69_699_272: ('Crumbly Cheddar', '962396e7909556af6a9c7bfb7ad6db01a8d2c8da0760379eb71efda004cb3548'),  # small, #39451
}

LFS_POINTER_MAX_SIZE = 1024  # git-lfs reads only files smaller than this as pointers


def model_file_size(path: Path) -> int | None:
  """Size of the model at path in bytes, read from the git LFS pointer when the model is not fetched; None without a file."""
  try:
    size = path.stat().st_size
    if size < LFS_POINTER_MAX_SIZE:
      for line in path.read_bytes().splitlines():
        if line.startswith(b'size '):
          return int(line[5:])
  except (OSError, ValueError):
    return None
  return size


def model_name(path: Path, big: bool) -> str:
  model = MODELS.get(model_file_size(path))
  return model[0] if model else 'Big model' if big else 'Small model'


@cache
def driving_model_name(big: bool) -> str:
  """Name of the big model (on the dock) or the small one; the files only change with an update, so read once."""
  return model_name(BIG_MODEL_PATH if big else SMALL_MODEL_PATH, big)


def driving_model_label(sm, started_frame: int) -> str:
  """Name of the model that made the latest modelV2, blank while none came this drive or modeld has gone quiet."""
  if sm.recv_frame['modelV2'] <= started_frame or not sm.alive['modelV2']:
    return ''
  return driving_model_name(sm['modelV2'].big)
