from itertools import groupby
from unittest.mock import patch

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.selfdrived.events import EVENTS, ET
from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD

from opendbc.car import gen_empty_fingerprint
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.values import CAR
from opendbc.car.structs import car

EventName = log.OnroadEvent.EventName
DASHCAM, STARTUP, ROUTE = "Dashcam Mode", "Dashcam mode", "Route received"


def nav_route(points: int):
  msg = messaging.new_message('navRoute', valid=True)
  msg.navRoute.coordinates = [{'latitude': 40. + i / 1e3, 'longitude': -80.} for i in range(points)]
  return msg.as_reader()


class TestRouteNotice(OpenpilotTestCase):
  def setup_method(self):
    platform = CAR.HYUNDAI_PALISADE
    cp = interfaces[platform].get_params(platform, gen_empty_fingerprint(), [], alpha_long=False, is_release=False, docs=False)
    cp.passive = True
    self.selfdrive = SelfdriveD(car.CarParams.from_bytes(cp.to_bytes()).__enter__())

  def shown(self, seconds: float, points: int | None = None, event=None) -> list[tuple[str, float]]:
    """Runs selfdrived, with a navRoute in the first frame and [event] in every frame: the texts on the screen, each with its seconds.
    A text of one frame, which nobody sees, is left out."""
    selfdrive, texts = self.selfdrive, []
    sm = selfdrive.sm

    def data_sample():
      sm.update_msgs(0., [nav_route(points)] if points is not None and not texts else [])
      return car.CarState.new_message(canValid=True, gearShifter='drive')

    update_events = selfdrive.update_events

    def with_event(CS):
      update_events(CS)
      if event is not None:
        selfdrive.events.add(event)

    with patch.object(selfdrive, 'data_sample', data_sample), patch.object(selfdrive, 'update_events', with_event):
      for _ in range(round(seconds / DT_CTRL)):
        selfdrive.step()
        texts.append(selfdrive.AM.current_alert.alert_text_1)
        selfdrive.initialized = True
    stretches = [(text, len(list(frames))) for text, frames in groupby(texts)]
    return [(text, round(frames * DT_CTRL, 1)) for text, frames in stretches if frames > 1]

  def test_once_a_trip(self):
    self.assertEqual(self.shown(8.), [(STARTUP, 5.), (DASHCAM, 3.)])
    self.assertEqual(self.shown(10., points=100), [(ROUTE, 4.), (DASHCAM, 6.)])
    self.assertEqual(self.shown(10., points=100), [(DASHCAM, 10.)], "the same route again, for a restarted mapsd")
    self.assertEqual(self.shown(10., points=150), [(DASHCAM, 10.)], "a re-route")
    self.assertEqual(self.shown(10., points=0), [(DASHCAM, 10.)], "arrived")
    self.assertEqual(self.shown(10., points=80), [(ROUTE, 4.), (DASHCAM, 6.)], "the next trip")

  def test_after_the_startup_notice(self):
    """The trip began in the house: the route is there before the car"""
    self.assertEqual(self.shown(12., points=100), [(STARTUP, 5.), (ROUTE, 4.), (DASHCAM, 3.)])

  def test_a_trip_that_ended_meanwhile_is_not_said(self):
    self.assertEqual(self.shown(2., points=100), [(STARTUP, 2.)])
    self.assertEqual(self.shown(8., points=0), [(STARTUP, 3.), (DASHCAM, 5.)])

  def test_a_more_important_alert_hides_it(self):
    self.shown(6.)
    self.assertEqual(self.shown(1., points=100), [(ROUTE, 1.)])
    with patch.dict(EVENTS, {EventName.laneChange: {ET.PERMANENT: EVENTS[EventName.laneChange][ET.WARNING]}}):
      self.assertEqual(self.shown(1., event=EventName.laneChange), [("Changing Lanes", 1.)])
    self.assertEqual(self.shown(5.), [(ROUTE, 2.), (DASHCAM, 3.)], "its 4 s went on underneath")
