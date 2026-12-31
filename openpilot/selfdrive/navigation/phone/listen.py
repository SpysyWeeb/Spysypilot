#!/usr/bin/env python3
"""The comma's side of the link without Bluetooth and without a car: takes one phone on 127.0.0.1, drives along its route at a made-up speed with the real
receiver and the real mapsd, and prints a JSON summary. For tests on a computer.

  python -m openpilot.selfdrive.navigation.phone.listen PORT [--seconds 20] [--speed 15]"""
import argparse
import json
import multiprocessing
import socket
import time

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.common.realtime import Ratekeeper
from openpilot.selfdrive.navigation import mapsd
from openpilot.selfdrive.navigation.phone.phoned import RoutePublisher
from openpilot.selfdrive.navigation.phone.receiver import Receiver
from openpilot.selfdrive.navigation.route import RouteTracker

RATE = 20  # Hz


def send_drive(pm, place, speed, frame):
  """The messages of a car at (longitude, latitude, bearing)"""
  car_state = messaging.new_message('carState', valid=True)
  car_state.carState.vEgo = speed
  car_state.carState.gearShifter = 'drive'
  pm.send('carState', car_state)
  motion = messaging.new_message('deviceMotion', valid=True)
  motion.deviceMotion.angularVelocityDevice.valid = True
  pm.send('deviceMotion', motion)
  if frame % 2 == 0:
    longitude, latitude, bearing = place
    gps = messaging.new_message('gpsLocationExternal', valid=True)
    gps.gpsLocationExternal = {'hasFix': True, 'longitude': longitude, 'latitude': latitude, 'bearingDeg': bearing, 'speed': speed, 'horizontalAccuracy': 1.}
    pm.send('gpsLocationExternal', gps)


def drive(server, seconds, speed):
  """Until so many seconds after the first route, or until the phone is gone"""
  receiver = Receiver()
  pm = messaging.PubMaster(['navRoute', 'carState', 'deviceMotion', 'gpsLocationExternal'])
  sm = messaging.SubMaster(['navModelInput'])
  publisher = RoutePublisher(pm)
  receiver.connect(server.accept()[0])
  rk = Ratekeeper(RATE, print_delay_threshold=None)
  tracker, route, started = None, None, None
  fixes = inputs = valid = with_route = 0
  while receiver.link is not None and (started is None or time.monotonic() - started < seconds):
    receiver.update()
    publisher.update(receiver.route)
    fixes += receiver.fix is not None
    if receiver.route is not None and receiver.route is not route:
      route = receiver.route
      tracker = RouteTracker(np.array([(c['longitude'], c['latitude']) for c in route['coordinates']]))
      started = time.monotonic()
    if tracker is not None and started is not None:
      send_drive(pm, tracker.pose(min((time.monotonic() - started) * speed, tracker.distance[-1])), speed, rk.frame)
    sm.update(0)
    if sm.updated['navModelInput']:
      inputs += 1
      valid += sm.valid['navModelInput']
      with_route += sm.valid['navModelInput'] and not sm['navModelInput'].roadsOnly
    rk.keep_time()
  receiver.disconnect()
  route = route or {'coordinates': [], 'maneuvers': [], 'speedLimits': []}
  return {'route_points': len(route['coordinates']), 'turns': len(route['maneuvers']), 'limits': sum(limit > 0 for limit in route['speedLimits']),
          'phone_fixes': fixes, 'tiles': receiver.received, 'map_inputs': inputs, 'valid_map_inputs': valid, 'valid_with_route': with_route}


def main():
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('port', type=int)
  parser.add_argument('--seconds', type=float, default=20)
  parser.add_argument('--speed', type=float, default=15, help='m/s')
  args = parser.parse_args()
  with OpenpilotPrefix(), socket.create_server(('127.0.0.1', args.port)) as server:
    process = multiprocessing.Process(target=mapsd.main, daemon=True)
    process.start()
    try:
      print(json.dumps(drive(server, args.seconds, args.speed)), flush=True)
    finally:
      process.terminate()
      process.join()


if __name__ == '__main__':
  main()
