import hashlib
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.modeld import model_names
from openpilot.selfdrive.modeld.model_names import (BIG_MODEL_PATH, LFS_POINTER_MAX_SIZE, MODELS, SMALL_MODEL_PATH, driving_model_label,
                                                    driving_model_name, model_file_size, model_name)

SPRINGBOCK = 764_648_487
CHEDDAR = 69_671_018
STARTED_FRAME = 10


def lfs_pointer(path, size):
  path.write_text(f"version https://git-lfs.github.com/spec/v1\noid sha256:{'0' * 64}\nsize {size}\n")
  return path


def sparse_file(path, size):
  with open(path, 'wb') as f:
    f.truncate(size)
  return path


def model_sha256(path):
  # the oid line of the git LFS pointer when the model is not fetched (CI leaves the big model a pointer), else the file's hash
  if path.stat().st_size < LFS_POINTER_MAX_SIZE:
    for line in path.read_bytes().splitlines():
      if line.startswith(b'oid sha256:'):
        return line.removeprefix(b'oid sha256:').decode()
  with open(path, 'rb') as f:
    return hashlib.file_digest(f, 'sha256').hexdigest()


@pytest.mark.parametrize('path', [BIG_MODEL_PATH, SMALL_MODEL_PATH], ids=lambda p: p.name)
def test_every_model_in_the_tree_has_its_name(path):
  # the screen goes by size, but a retrained model can keep the size of the one before it, so the sha256 must match too
  size = model_file_size(path)
  assert size in MODELS, f"{path.name} is {size} bytes, which MODELS does not name"
  name, sha256 = MODELS[size]
  assert model_sha256(path) == sha256, f"{path.name} has the size MODELS gives {name} but is another model: replace that entry"


@pytest.mark.parametrize('make_file', [lfs_pointer, sparse_file], ids=['pointer', 'file'])
def test_known_sizes(tmp_path, make_file):
  assert model_name(make_file(tmp_path / 'big', SPRINGBOCK), big=True) == 'Springbock'
  assert model_name(make_file(tmp_path / 'small', CHEDDAR), big=False) == 'Cheddar'


@pytest.mark.parametrize('make_file', [lfs_pointer, sparse_file], ids=['pointer', 'file'])
def test_unknown_size_says_big_or_small(tmp_path, make_file):
  assert model_name(make_file(tmp_path / 'big', SPRINGBOCK + 1), big=True) == 'Big model'
  assert model_name(make_file(tmp_path / 'small', CHEDDAR + 1), big=False) == 'Small model'


def test_missing_file_says_big_or_small(tmp_path):
  assert model_file_size(tmp_path / 'missing') is None
  assert model_name(tmp_path / 'missing', big=True) == 'Big model'
  assert model_name(tmp_path / 'missing', big=False) == 'Small model'


class Sm(dict):
  def __init__(self, big, recv_frame=STARTED_FRAME + 1, alive=True):
    super().__init__(modelV2=SimpleNamespace(big=big))
    self.recv_frame = {'modelV2': recv_frame}
    self.alive = {'modelV2': alive}


@pytest.fixture
def tree_models(tmp_path, monkeypatch):
  monkeypatch.setattr(model_names, 'BIG_MODEL_PATH', lfs_pointer(tmp_path / 'big', SPRINGBOCK))
  monkeypatch.setattr(model_names, 'SMALL_MODEL_PATH', lfs_pointer(tmp_path / 'small', CHEDDAR))
  driving_model_name.cache_clear()
  yield
  driving_model_name.cache_clear()


def test_label_names_the_model_that_drove_the_latest_modelV2(tree_models):
  sm = Sm(big=True)
  assert driving_model_label(sm, STARTED_FRAME) == 'Springbock'
  # the big model fails and the small one takes over: the next modelV2 changes the label
  sm['modelV2'].big = False
  assert driving_model_label(sm, STARTED_FRAME) == 'Cheddar'


@pytest.mark.parametrize('sm', [Sm(big=True, recv_frame=0), Sm(big=True, recv_frame=STARTED_FRAME), Sm(big=True, alive=False)],
                         ids=['never', 'before this drive', 'stale'])
def test_label_is_blank_without_a_recent_modelV2(tree_models, sm):
  assert driving_model_label(sm, STARTED_FRAME) == ''
