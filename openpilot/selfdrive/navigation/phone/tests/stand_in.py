"""A stand-in for Beamline: it guides one made-up route and has the tiles of one map file."""
import itertools
import gzip
import json
import struct
import threading
import zlib
from pathlib import Path

from openpilot.selfdrive.navigation.phone.link import HELLO, ROUTE, STATE, TILE, TILES_WANTED, Link, frame, json_frame
from openpilot.selfdrive.navigation.pmtiles import PMTiles, read_varint
from openpilot.selfdrive.navigation.vector_tile import fields

# through the center of Pittsburgh, near its streets but not on them
CORNERS = [(-80006000, 40441500), (-79997500, 40444000), (-79989000, 40447000), (-79970000, 40453000), (-79950000, 40444000)]


def made_up_route(route_id=7, steps=25):
  """A ROUTE with a right turn, an exit and the destination"""
  points = [[a[axis] + (b[axis] - a[axis]) * k // steps for axis in (0, 1)] for a, b in itertools.pairwise(CORNERS) for k in range(steps)]
  points.append(list(CORNERS[-1]))
  limits = [40] * steps + [0] * steps + [56] * (2 * steps)
  return {'id': route_id, 'points': points, 'turns': [[0, 1], [steps, 10], [2 * steps, 20], [3 * steps, 8], [len(points) - 1, 4]], 'limits': limits}


class MapFile:
  """What PMTiles reads, from a file on this computer"""
  def __init__(self, path):
    self.data = Path(path).open('rb')
    self.size = Path(path).stat().st_size

  def read(self, offset, length):
    self.data.seek(offset)
    return self.data.read(length)

  def prefetch(self, ranges):
    pass

  def close(self):
    self.data.close()


def roads_of(tile: bytes) -> bytes:
  """The `roads` layers of a vector tile, byte for byte"""
  out, offset = b'', 0
  while offset < len(tile):
    start = offset
    tag, offset = read_varint(tile, offset)
    assert tag & 7 == 2  # a tile has only fields with a length
    length, offset = read_varint(tile, offset)
    layer, offset = tile[offset:offset + length], offset + length
    if tag >> 3 == 3 and any(number == 1 and value == b'roads' for number, _, value in fields(layer)):
      out += tile[start:offset]
  return out


def tile_frame(x, y, tile: bytes | None) -> bytes:
  if tile is None:
    return frame(TILE, struct.pack('>IIB', x, y, 1))
  return frame(TILE, struct.pack('>IIB', x, y, 0) + gzip.compress(roads_of(tile)))


class StandInPhone:
  def __init__(self, sock, pack, maps='3f9a00', route=None):
    self.link = Link(sock)
    self.archive = PMTiles(MapFile(pack))
    self.route = made_up_route() if route is None else route
    self.sent: list[tuple[int, int]] = []
    self.answers: list[tuple[int, dict]] = []
    self.link.send(json_frame(HELLO, {'v': 1, 'app': 'beamline', 'build': 1, 'maps': maps, 'zoom': self.archive.max_zoom}))
    self.stop = threading.Event()
    self.thread = threading.Thread(target=self.run, daemon=True)
    self.thread.start()

  def run(self):
    longitude, latitude = self.route['points'][0]
    fix = {'lon': longitude, 'lat': latitude, 'speed': 1340, 'course': None, 'accuracy': 480, 'age': 120}
    wait = 0
    try:
      while not self.stop.wait(.01):
        for kind, payload in self.link.receive():
          self.answers.append((kind, json.loads(payload)))
          if kind == HELLO:
            self.link.send(frame(ROUTE, zlib.compress(json.dumps(self.route).encode())))
          if kind == TILES_WANTED:
            for x, y in self.answers[-1][1]['tiles']:
              self.link.send(tile_frame(x, y, self.archive.get(self.archive.max_zoom, x, y)))
              self.sent.append((x, y))
        if wait == 0 and self.answers:
          self.link.send(json_frame(STATE, {'route': self.route['id'], 'fix': fix}))
        self.link.send()
        wait = (wait + 1) % 50
    except OSError:
      pass

  def close(self):
    self.stop.set()
    self.thread.join()
    self.link.close()
    self.archive.close()
