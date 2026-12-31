import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.common.basedir import BASEDIR
from openpilot.selfdrive.modeld.parallax.heads.v4 import weights
from openpilot.selfdrive.navigation import course, helpers, mapsd, model_map
from openpilot.selfdrive.navigation.mapsd import MapsD
from openpilot.selfdrive.navigation.model_map import ModelMap, TileLoader
from openpilot.selfdrive.navigation.phone import tiles
from openpilot.selfdrive.navigation.phone.receiver import Receiver
from openpilot.selfdrive.navigation.phone.tests.stand_in import MapFile, StandInPhone, made_up_route
from openpilot.selfdrive.navigation.pmtiles import PMTiles
from openpilot.selfdrive.navigation.renderer import MapRenderer
from openpilot.selfdrive.navigation.route import RouteTracker

PACK = Path(os.environ.get('BEAMLINE_PACK', 'none'))  # a map file of Beamline that has Pittsburgh, .pmtiles
SPEED = 20.  # m/s
STEP = SPEED / 20  # m in one pass of mapsd's loop
AGE = .6  # s, of a fix of the phone when it comes


class MadeUpCar:
  """The messages that mapsd reads, at a time of its own. The comma has no GPS fix, the phone has one each second"""
  def __init__(self):
    self.now = 1000.
    self.frame = 0
    self.route = messaging.new_message('navRoute').navRoute
    self.valid = {'gpsLocation': False, 'gpsLocationExternal': False, 'phoneFix': False}
    self.alive = {'carState': True}
    self.updated = {'navRoute': False}
    self.recv_time = {'phoneFix': 0.}
    self.logMonoTime = {'phoneFix': 0}
    self.fix = None
    self.places = deque(maxlen=round(AGE * 20) + 1)

  def monotonic(self):
    return self.now

  def drive(self, place):
    self.now += .05
    self.frame += 1
    self.places.append(place)
    if self.frame % 20 == 1:
      longitude, latitude, bearing = self.places[0]
      self.fix = SimpleNamespace(longitude=longitude, latitude=latitude, bearingDeg=bearing, hasBearing=True, speed=SPEED, horizontalAccuracy=4., age=AGE)
      self.valid['phoneFix'], self.recv_time['phoneFix'], self.logMonoTime['phoneFix'] = True, self.now, self.frame

  def __getitem__(self, service):
    return {'phoneFix': self.fix, 'navRoute': self.route, 'deviceMotion': SimpleNamespace(angularVelocityDevice=SimpleNamespace(valid=True, z=0.)),
            'carState': SimpleNamespace(vEgo=SPEED, gearShifter=course.GearShifter.drive)}[service]


class Map:
  """The two pictures of mapsd's loop, with one source of tiles"""
  def __init__(self, archive=None):
    self.loader = TileLoader()
    if archive is not None:
      self.loader.renderer = MapRenderer(archive)
    self.loader.start()
    self.mapsd = MapsD(self.loader)
    self.model_map = ModelMap(weights())

  def look(self, sm):
    self.mapsd.update_route(sm)
    self.model_map.look(sm)
    if self.model_map.tracker is not self.mapsd.tracker:
      self.model_map.set_route(sm['navRoute'], self.mapsd.tracker)

  def make(self, sm):
    return self.mapsd.update(sm)[0], self.model_map.update(sm, self.mapsd.renderer, self.loader)


@unittest.skipUnless(PACK.is_file(), 'BEAMLINE_PACK is not a map file')
class TestDrive(unittest.TestCase):
  def test_the_same_map_as_from_the_file(self):
    """The model gets the same numbers and pictures over the link as from the phone's map file itself."""
    home = self.enterContext(tempfile.TemporaryDirectory())
    for module in (tiles, course):
      self.enterContext(patch.object(module.Paths, 'comma_home', return_value=home))
      self.enterContext(patch.object(module, 'PC', True))  # also on a device: never its own files
    car = MadeUpCar()
    ours, theirs = socket.socketpair()
    receiver = Receiver()
    receiver.connect(ours)
    self.addCleanup(receiver.disconnect)
    phone = StandInPhone(theirs, PACK)
    self.addCleanup(phone.close)
    while receiver.route is None:
      receiver.update()
    car.route.coordinates = receiver.route['coordinates']
    car.route.maneuvers = receiver.route['maneuvers']
    car.route.speedLimits = receiver.route['speedLimits']

    from_phone, from_file = Map(), Map(PMTiles(MapFile(PACK)))
    for module in (mapsd, model_map, course, helpers):
      self.enterContext(patch.object(module, 'time', SimpleNamespace(monotonic=car.monotonic, sleep=time.sleep)))

    maps = from_phone, from_file
    tracker = RouteTracker(np.array([(c.longitude, c.latitude) for c in car.route.coordinates]))

    def drive(meters):
      for _ in range(round(meters / STEP)):
        car.updated['navRoute'] = car.frame == 0
        car.drive(tracker.pose(car.frame * STEP))
        for one in maps:
          one.look(car)
      return [one.make(car) for one in maps]

    drive(20.)
    give_up = time.monotonic() + 30
    while any(one.loader.renderer_at(0.) is None for one in maps):
      self.assertLess(time.monotonic(), give_up)
      receiver.update()
      time.sleep(.01)
    changes = set()
    while car.frame * STEP < tracker.distance[-1] - 50.:
      (image, msg), (image_2, msg_2) = drive(30.)
      made, made_2 = msg.navModelInput, msg_2.navModelInput
      self.assertTrue(msg.valid and msg_2.valid, (from_phone.model_map.reason, from_file.model_map.reason))
      self.assertFalse(made.roadsOnly)
      self.assertEqual(list(made.feature), list(made_2.feature))
      self.assertEqual(list(made.numbers), list(made_2.numbers))
      self.assertEqual(made.picture, made_2.picture)
      np.testing.assert_array_equal(image, image_2)
      self.assertTrue(image.any())
      changes.add(tuple(made.numbers))
    self.assertGreater(len(changes), 50)
    self.assertGreater(len(set(phone.sent)), 5)
    self.assertEqual(len(set(phone.sent)), len(phone.sent))  # none asked twice

  def test_listen(self):
    """The command for tests with the real app, with the real mapsd process"""
    with socket.create_server(('127.0.0.1', 0)) as free:
      port = free.getsockname()[1]
    command = subprocess.Popen([sys.executable, '-m', 'openpilot.selfdrive.navigation.phone.listen', str(port), '--seconds', '6'],
                               cwd=BASEDIR, stdout=subprocess.PIPE, text=True)
    self.addCleanup(command.kill)
    give_up = time.monotonic() + 30
    while True:
      try:
        connection = socket.create_connection(('127.0.0.1', port))
        break
      except ConnectionRefusedError:
        self.assertLess(time.monotonic(), give_up)
        time.sleep(.1)
    phone = StandInPhone(connection, PACK)
    self.addCleanup(phone.close)
    summary = json.loads(command.communicate(timeout=60)[0])
    route = made_up_route()
    self.assertEqual((summary['route_points'], summary['turns'], summary['limits']), (len(route['points']), 3, sum(limit > 0 for limit in route['limits'])))
    self.assertEqual(summary['tiles'], len(phone.sent))
    self.assertGreater(summary['phone_fixes'], 5)
    self.assertGreater(summary['valid_with_route'], 5)


if __name__ == '__main__':
  unittest.main()
