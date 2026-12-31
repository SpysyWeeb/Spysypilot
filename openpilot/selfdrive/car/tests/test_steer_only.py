import itertools
from unittest.mock import MagicMock, patch

import openpilot.cereal.messaging as messaging
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car import STEER_ONLY, card

from opendbc.car import gen_empty_fingerprint
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.values import CAR as HYUNDAI
from opendbc.car.structs import CarParams, car
from opendbc.car.values import PLATFORMS
from opendbc.safety import ALTERNATIVE_EXPERIENCE

# every switch that card reads before it writes the CarParams
SWITCHES = {'IsReleaseBranch', 'AlphaLongitudinalEnabled', 'OpenpilotEnabledToggle', 'IsMetric'}


class TestSteerOnly(OpenpilotTestCase):
  def setup_method(self):
    self.params = Params()

  def make_card(self, platform):
    """card as it starts in a car. Returns the CarParams that every process gets"""
    asked = []

    def get_car(can_recv, can_send, set_obd, alpha_long, is_release, cached):
      asked.append(alpha_long)
      cp = interfaces[platform].get_params(platform, gen_empty_fingerprint(), [], alpha_long=alpha_long, is_release=is_release, docs=False)
      return interfaces[platform](cp)

    with patch.object(card, 'get_car', get_car), patch.object(card.messaging, 'recv_one_retry', return_value=MagicMock(can=[1])):
      self.card = card.Car()
    self.assertEqual(asked, [False])
    with car.CarParams.from_bytes(self.params.get("CarParams")) as cp:
      return cp.as_builder()

  def assert_recorded_only(self, cp):
    self.assertTrue(cp.passive)
    self.assertEqual([c.safetyModel for c in cp.safetyConfigs], [CarParams.SafetyModel.noOutput])
    self.assertEqual(cp.alternativeExperience, 0)

  def assert_steer_only(self, cp):
    self.assertFalse(cp.passive or cp.openpilotLongitudinalControl)
    self.assertTrue(cp.pcmCruise)
    self.assertEqual([c.safetyModel for c in cp.safetyConfigs], [CarParams.SafetyModel.hyundai])
    self.assertEqual(cp.alternativeExperience, ALTERNATIVE_EXPERIENCE.AOL_ENABLE)

  def test_no_switch_gives_speed_control(self):
    self.assertTrue(STEER_ONLY)
    read = set()
    get_bool = Params.get_bool

    def recorded(params, key, *args, **kwargs):
      read.add(key)
      return get_bool(params, key, *args, **kwargs)

    for values in itertools.product((False, True), repeat=len(SWITCHES)):
      switches = dict(zip(sorted(SWITCHES), values, strict=True))
      for switch, value in switches.items():
        self.params.put_bool(switch, value, block=True)
      with patch.object(Params, 'get_bool', recorded):
        cp = self.make_card(HYUNDAI.HYUNDAI_PALISADE)
      # the driver's own switch for openpilot still turns everything off
      (self.assert_steer_only if switches['OpenpilotEnabledToggle'] else self.assert_recorded_only)(cp)
    self.assertEqual(read, SWITCHES)

  def test_every_car(self):
    self.params.put_bool("OpenpilotEnabledToggle", True, block=True)
    self.params.put_bool("AlphaLongitudinalEnabled", True, block=True)
    steered = set()
    for platform in PLATFORMS:
      cp = self.make_card(platform)
      if cp.passive:
        self.assert_recorded_only(cp)
      else:
        self.assert_steer_only(cp)
        steered.add(platform)
    self.assertIn(HYUNDAI.HYUNDAI_PALISADE, steered)
    self.assertLess(steered, set(HYUNDAI))

  def test_nothing_is_sent_to_a_car_that_is_only_recorded(self):
    self.make_card(HYUNDAI.HYUNDAI_PALISADE)
    self.assertTrue(self.card.CP.passive)  # OpenpilotEnabledToggle is off
    sendcan = messaging.sub_sock('sendcan')
    self.card.sm = MagicMock(seen={'onroadEvents': True}, frame=1, all_checks=MagicMock(return_value=True))
    self.card.sm.__getitem__.side_effect = lambda name: [] if name == 'onroadEvents' else car.CarControl.new_message(enabled=True, latActive=True)
    with patch.object(self.card, 'controls_update') as controls_update, patch.object(messaging, 'drain_sock_raw', return_value=[]):
      for _ in range(5):
        self.card.step()
    controls_update.assert_not_called()
    self.assertIsNone(messaging.recv_one_or_none(sendcan))
