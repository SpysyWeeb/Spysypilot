"""What the comma does with the frames of a phone, see PROTOCOL.md: it keeps the route that the phone guides and gets the map tiles that mapsd needs."""
import json
import struct
import time

import numpy as np

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.phone.link import (GZIP, HELLO, ROUTE, ROUTE_OK, STATE, TILE, TILES_WANTED, VERSION, ZLIB, Link, LinkError,
                                                       json_frame, unpack)
from openpilot.selfdrive.navigation.phone.tiles import NO_SUCH_TILE, ROADS_FOLLOW, TileStore

SILENCE_SECONDS = 10  # then the phone is gone, and its route with it
MAX_POINTS = 200_000
MAX_LIMIT = 255  # km/h, what navRoute can hold

# Valhalla's maneuver type -> Mapbox's type and modifier, the words of navRoute. The other types are no road change for the model
MANEUVERS = {
  4: ('arrive', ''), 5: ('arrive', 'right'), 6: ('arrive', 'left'),
  9: ('turn', 'slight right'), 10: ('turn', 'right'), 11: ('turn', 'sharp right'),
  12: ('turn', 'uturn right'), 13: ('turn', 'uturn left'),  # Mapbox has no side for a U-turn, the model's map has one
  14: ('turn', 'sharp left'), 15: ('turn', 'left'), 16: ('turn', 'slight left'),
  17: ('on ramp', ''), 18: ('on ramp', 'right'), 19: ('on ramp', 'left'),
  20: ('off ramp', 'right'), 21: ('off ramp', 'left'),
  23: ('fork', 'right'), 24: ('fork', 'left'),
  25: ('merge', ''), 26: ('roundabout', ''), 37: ('merge', 'right'), 38: ('merge', 'left'),
}


def nav_route(route) -> dict:
  """The navRoute of a ROUTE"""
  points, turns, limits = np.array(route['points'], dtype=np.int64), route['turns'], route['limits']
  if points.ndim != 2 or points.shape[1] != 2 or not 2 <= len(points) <= MAX_POINTS or (np.abs(points) > [180_000_000, 90_000_000]).any():
    raise ValueError
  limits = np.clip(np.array(limits, dtype=np.int64), 0, MAX_LIMIT).tolist()
  if len(limits) not in (0, len(points) - 1) or not all(0 <= index < len(points) for index, _ in turns):
    raise ValueError
  return {
    'coordinates': [{'longitude': longitude, 'latitude': latitude} for longitude, latitude in (points / 1e6).tolist()],
    'maneuvers': [{'index': int(index), 'type': MANEUVERS[kind][0], 'modifier': MANEUVERS[kind][1]} for index, kind in turns if kind in MANEUVERS],
    'speedLimits': limits + [0] if limits else [],
  }


def phone_fix(fix) -> dict:
  """The phoneFix of a STATE"""
  return {
    'longitude': fix['lon'] / 1e6, 'latitude': fix['lat'] / 1e6, 'speed': fix['speed'] / 100, 'horizontalAccuracy': fix['accuracy'] / 100,
    'bearingDeg': (fix['course'] or 0) / 100, 'hasBearing': fix['course'] is not None, 'age': fix['age'] / 1000,
  }


class Receiver:
  def __init__(self):
    self.tiles = TileStore()
    self.link: Link | None = None
    self.greeted = False  # the phone's HELLO came
    self.last_route: tuple = (None, None)  # the last ROUTE: (its id, its navRoute)
    self.guided = None  # the id of the route that the phone guides now
    self.heard = -np.inf  # when the last frame came
    self.disk_failed = False  # on this link
    self.fix = None  # the phone's own position, when a new STATE brought it
    self.received = 0  # tiles

  @property
  def route(self) -> dict | None:
    route_id, route = self.last_route
    return route if route_id == self.guided else None

  def connect(self, sock):
    self.disconnect()
    self.link, self.greeted, self.disk_failed = Link(sock), False, False

  def disconnect(self):
    """The route stays until SILENCE_SECONDS are over: the phone can be back before."""
    if self.link is not None:
      self.link.close()
    self.link = None

  def update(self):
    """Reads and answers what is there now, without waiting."""
    self.fix = None
    if self.link is not None:
      try:
        for kind, payload in self.link.receive():
          self.heard = time.monotonic()
          self.handle(kind, payload)
        if self.greeted and (wanted := self.on_disk(self.tiles.wanted)):
          self.link.send(json_frame(TILES_WANTED, {'tiles': wanted}))
        self.link.send()
      except (OSError, LinkError) as e:
        cloudlog.warning(f"phoned: the connection ended: {e if isinstance(e, LinkError) else type(e).__name__}")
        self.disconnect()
    silence_began = time.monotonic() - SILENCE_SECONDS
    if self.heard < silence_began:
      self.guided = None  # on a slow link the phone's next STATE takes it up again: the phone sends a route only once
    if self.link is not None and self.link.heard < silence_began:
      self.disconnect()

  def on_disk(self, work, *args):
    """Only the tiles need the disk: the route goes on without it."""
    try:
      return work(*args)
    except OSError as e:
      if not self.disk_failed:  # its text has the name of the tile
        cloudlog.warning(f"phoned: the map tiles cannot be kept on the disk: {e.strerror}")
      self.disk_failed = True

  def handle(self, kind, payload):
    assert self.link is not None
    if not self.greeted and kind != HELLO:
      raise LinkError("a frame before the first HELLO")
    try:
      if kind == HELLO:
        self.hello(json.loads(payload))
      elif kind == ROUTE:
        self.last_route, self.guided = (None, None), None  # the phone left it, also when the new one cannot be read
        route = json.loads(unpack(payload, ZLIB))
        self.last_route = route['id'], nav_route(route)
        self.guided = route['id']
        self.link.send(json_frame(ROUTE_OK, {'id': route['id']}))
        cloudlog.warning(f"phoned: got a route, {len(route['points'])} points, speed limits {'yes' if any(route['limits']) else 'no'}")
      elif kind == STATE:
        state = json.loads(payload)
        self.guided = state['route']
        if self.guided is None:
          self.last_route = None, None
        self.fix = phone_fix(state['fix']) if state['fix'] is not None else None
      elif kind == TILE:
        x, y, status = struct.unpack_from('>IIB', payload)
        if status == ROADS_FOLLOW:
          unpack(payload[9:], GZIP)
        elif status != NO_SUCH_TILE:
          raise ValueError
        self.on_disk(self.tiles.put, x, y, payload[8:])
        self.received += 1
    except (OSError, LinkError):
      raise
    except Exception as e:  # its text can have what the phone sent
      raise LinkError(f"a payload cannot be read ({type(e).__name__})") from None

  def hello(self, hello):
    assert self.link is not None
    self.link.send(json_frame(HELLO, {'v': VERSION, 'app': 'comma'}))
    if hello['v'] != VERSION:
      raise LinkError("the phone has another version of the format")
    self.tiles.open(hello['maps'], hello['zoom'])
    self.greeted = True
