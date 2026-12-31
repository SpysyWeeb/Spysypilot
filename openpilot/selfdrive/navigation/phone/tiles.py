"""The map tiles of the phone on disk: mapsd writes down which ones it needs, phoned gets them from the phone.

current             the maps of the last phone, "<zoom>-<its maps value>"
wanted              what mapsd waits for, JSON [the maps, [[x, y], ...]]
<maps>/<x>-<y>      a tile as the phone sent it: its status and its roads, see TILE in PROTOCOL.md
"""
import gzip
import json
import os
import re
import shutil
import time
from pathlib import Path

from openpilot.common.hardware import PC
from openpilot.common.hardware.hw import Paths
from openpilot.common.utils import atomic_write
from openpilot.selfdrive.navigation.tiles import ArchiveChanged, NoNetwork

CACHE_LIMIT = 64 * 1024 * 1024
BLOCK = 4096  # the least that a file takes on the disk
MAX_WANTED = 1000  # tiles in one list, see PROTOCOL.md
ROADS_FOLLOW, NO_SUCH_TILE = 0, 1  # the status of a tile
WAIT_SECONDS = 10  # without one more tile: the phone is not there


def tiles_path() -> Path:
  return Path(Paths.comma_home() if PC else '/data') / 'navigation' / 'phone'


def current_maps() -> str:
  try:
    return (tiles_path() / 'current').read_text()
  except FileNotFoundError:
    raise NoNetwork('no phone gave its maps yet') from None


def is_there(path: Path) -> bool:
  """An empty file is one that a power cut left."""
  try:
    return path.stat().st_size > 0
  except FileNotFoundError:
    return False


class PhoneTiles:
  """For mapsd, with the calls of PMTiles. A tile has only its roads."""
  def __init__(self):
    self.maps = current_maps()
    self.min_zoom = self.max_zoom = int(self.maps.split('-')[0])

  def check(self):
    """The tiles of other maps are gone from the disk, also the ones that mapsd has loaded."""
    if current_maps() != self.maps:
      raise ArchiveChanged('the phone has other maps')

  def path(self, x: int, y: int) -> Path:
    return tiles_path() / self.maps / f'{x}-{y}'

  def get(self, z: int, x: int, y: int) -> bytes | None:
    """Only from the disk: the map loop never waits for the phone."""
    path = self.path(x, y)
    if not is_there(path):
      raise NoNetwork('a map tile is not there')
    os.utime(path)  # the ones in use are the last to go
    data = path.read_bytes()
    return gzip.decompress(data[1:]) if data[0] == ROADS_FOLLOW else None

  def there(self, tiles) -> set:
    """The ones that need no phone"""
    return {(z, x, y) for z, x, y in tiles if is_there(self.path(x, y))}

  def prefetch(self, tiles):
    """Waits until the phone sent all (z, x, y) tiles."""
    missing = sorted((x, y) for _, x, y in set(tiles) - self.there(tiles))
    for k in range(0, len(missing), MAX_WANTED):
      self._fetch(missing[k:k + MAX_WANTED])

  def _fetch(self, missing):
    with atomic_write(str(tiles_path() / 'wanted'), overwrite=True) as f:
      json.dump([self.maps, missing], f)
    give_up = time.monotonic() + WAIT_SECONDS
    while missing:
      time.sleep(.05)
      self.check()
      left = [tile for tile in missing if not is_there(self.path(*tile))]
      if len(left) < len(missing):
        give_up = time.monotonic() + WAIT_SECONDS
      elif time.monotonic() > give_up:
        raise NoNetwork('the phone sends no map tiles')
      missing = left

  def close(self):
    pass


class TileStore:
  """For phoned."""
  def __init__(self):
    self.maps = ''
    self.ready = False  # these maps have their place on the disk, and mapsd knows them
    self.asked = None  # which list of mapsd was read last
    self.size = 0

  def open(self, maps: str, zoom: int):
    """The maps of the phone that is there now"""
    if not re.fullmatch('[0-9a-f]{0,64}', maps) or not 0 <= zoom <= 26:
      raise ValueError
    self.maps, self.ready, self.asked = f'{zoom:d}-{maps}', False, None

  def _prepare(self):
    """Tiles of other maps go."""
    directory = tiles_path() / self.maps
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    with atomic_write(str(tiles_path() / 'current'), overwrite=True) as f:
      f.write(self.maps)
    for other in tiles_path().iterdir():
      if other.is_dir() and other != directory:
        shutil.rmtree(other)
    self.size = sum(size for _, size, _ in self._files())
    self.ready = True

  def _files(self):
    stats = [(path, path.stat()) for path in (tiles_path() / self.maps).iterdir()]
    return [(stat.st_mtime, max(stat.st_size, BLOCK), path) for path, stat in stats]

  def wanted(self) -> list:
    """The tiles that mapsd waits for, empty when it asked for nothing new."""
    if not self.ready:
      self._prepare()
    try:
      stat = (tiles_path() / 'wanted').stat()
      if (stat.st_ino, stat.st_mtime_ns) == self.asked:
        return []
      self.asked = stat.st_ino, stat.st_mtime_ns
      maps, tiles = json.loads((tiles_path() / 'wanted').read_text())
    except (FileNotFoundError, ValueError):  # no list yet, or one that a power cut left empty
      return []
    return [[x, y] for x, y in tiles if not is_there(tiles_path() / maps / f'{x}-{y}')] if maps == self.maps else []

  def put(self, x: int, y: int, tile: bytes):
    with atomic_write(str(tiles_path() / self.maps / f'{x}-{y}'), mode='wb', overwrite=True) as f:
      f.write(tile)
    self.size += max(len(tile), BLOCK)
    if self.size > CACHE_LIMIT:
      self._trim()

  def _trim(self):
    """Down to three quarters of the limit, the ones not used for the longest time first"""
    files = self._files()
    self.size = sum(size for _, size, _ in files)
    for _, size, path in sorted(files):
      if self.size <= CACHE_LIMIT * 3 // 4:
        break
      path.unlink()
      self.size -= size
