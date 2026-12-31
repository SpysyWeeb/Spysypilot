import itertools
from unittest.mock import MagicMock, patch

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car import RECORD_ONLY, card
from openpilot.selfdrive.controls.controlsd import Controls
from openpilot.selfdrive.selfdrived.events import ET
from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD

from opendbc.car import gen_empty_fingerprint
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.values import CAR as HYUNDAI
from opendbc.car.structs import CarParams, car
from opendbc.car.tesla.values import CAR as TESLA
from opendbc.car.toyota.values import CAR as TOYOTA
from opendbc.car.values import PLATFORMS

# every switch that card reads before it writes the CarParams
SWITCHES = {'IsReleaseBranch', 'AlphaLongitudinalEnabled', 'OpenpilotEnabledToggle', 'IsMetric'}


class TestRecordOnly(OpenpilotTestCase):
  def setup_method(self):
    self.params = Params()

  def make_card(self, platform):
    """card as it starts in a car; a car that could be controlled is asked for with the experimental cruise control"""
    asked = []

    def get_car(can_recv, can_send, set_obd, alpha_long, is_release, cached):
      asked.append(alpha_long)
      cp = interfaces[platform].get_params(platform, gen_empty_fingerprint(), [], alpha_long=alpha_long, is_release=is_release, docs=False)
      return interfaces[platform](cp)

    with patch.object(card, 'get_car', get_car), patch.object(card.messaging, 'recv_one_retry', return_value=MagicMock(can=[1])):
      made = card.Car()
    self.assertEqual(asked, [False])
    return made

  def assert_no_output(self, platform):
    with car.CarParams.from_bytes(self.params.get("CarParams")) as cp:
      self.assertTrue(cp.passive, platform)
      self.assertEqual([c.safetyModel for c in cp.safetyConfigs], [CarParams.SafetyModel.noOutput], platform)
      self.assertEqual(cp.alternativeExperience, 0)
    # without it pandad would stay in the mode for the car's diagnosis
    self.assertTrue(self.params.get_bool("ControlsReady", block=True))

  def test_no_switch_gives_control(self):
    self.assertTrue(RECORD_ONLY)
    read = set()
    get_bool = Params.get_bool

    def recorded(params, key, *args, **kwargs):
      read.add(key)
      return get_bool(params, key, *args, **kwargs)

    for platform in (HYUNDAI.HYUNDAI_PALISADE, TOYOTA.TOYOTA_RAV4_PRIME, TESLA.TESLA_MODEL_Y):
      for values in itertools.product((False, True), repeat=len(SWITCHES)):
        for switch, value in zip(sorted(SWITCHES), values, strict=True):
          self.params.put_bool(switch, value, block=True)
        self.params.remove("ControlsReady")
        with patch.object(Params, 'get_bool', recorded):
          self.make_card(platform)
        self.assert_no_output(platform)
    self.assertEqual(read, SWITCHES)

  def test_every_car(self):
    self.params.put_bool("OpenpilotEnabledToggle", True, block=True)
    self.params.put_bool("AlphaLongitudinalEnabled", True, block=True)
    for platform in PLATFORMS:
      self.make_card(platform)
      self.assert_no_output(platform)

  def test_nothing_is_sent(self):
    made = self.make_card(HYUNDAI.HYUNDAI_PALISADE)
    sendcan = messaging.sub_sock('sendcan')
    made.sm = MagicMock(seen={'onroadEvents': True}, frame=1, all_checks=MagicMock(return_value=True))
    made.sm.__getitem__.side_effect = lambda name: [] if name == 'onroadEvents' else car.CarControl.new_message(enabled=True, latActive=True)
    with patch.object(made, 'controls_update') as controls_update, patch.object(messaging, 'drain_sock_raw', return_value=[]):
      for _ in range(5):
        made.step()
    controls_update.assert_not_called()
    self.assertIsNone(messaging.recv_one_or_none(sendcan))

  def test_never_engages(self):
    """Also with the CarParams of a car that is controlled"""
    platform = HYUNDAI.HYUNDAI_PALISADE
    cp = interfaces[platform].get_params(platform, gen_empty_fingerprint(), [], alpha_long=True, is_release=False, docs=False)
    self.assertFalse(cp.passive or cp.dashcamOnly)
    selfdrive = SelfdriveD(car.CarParams.from_bytes(cp.to_bytes()).__enter__())
    self.assertEqual(selfdrive.startup_event, log.OnroadEvent.EventName.startupNoControl)
    selfdrive.initialized = True
    CS = car.CarState.new_message(canValid=True, vEgo=20., gearShifter='drive')
    CS.cruiseState.available = CS.cruiseState.enabled = True
    CS.buttonEvents = [{'type': 'setCruise', 'pressed': False}]
    selfdrive.events.add(log.OnroadEvent.EventName.pcmEnable, static=True)
    with patch.object(selfdrive, 'data_sample', return_value=CS), patch.object(selfdrive, 'update_alerts'):
      for _ in range(10):
        selfdrive.step()
        self.assertTrue(selfdrive.events.contains(ET.ENABLE))
        self.assertFalse(selfdrive.enabled or selfdrive.active)

  def test_the_model_gets_its_inputs(self):
    """modeld runs Parallax only with valid messages from controlsd, also when nothing is controlled"""
    self.make_card(HYUNDAI.HYUNDAI_PALISADE)
    controls = Controls()
    sm = messaging.SubMaster(['controlsState', 'carControl'])
    controls.sm = MagicMock(valid={'driverAssistance': False, 'lateralManeuverPlan': False}, logMonoTime={'longitudinalPlan': 0, 'modelV2': 0})
    messages = {name: getattr(messaging.new_message(name), name) for name in
                ('carState', 'vehicleParameters', 'selfdriveState', 'longitudinalPlan', 'modelV2', 'driverMonitoringState', 'carOutput',
                 'lateralDelay', 'lateralTorqueParameters', 'extrinsicsCalibration')}
    messages['carState'].canValid = True
    messages['carState'].vEgo = 20.
    messages['carState'].steeringAngleDeg = 10.
    messages['vehicleParameters'].steerRatio = 15.
    messages['vehicleParameters'].stiffnessFactor = 1.
    controls.sm.__getitem__.side_effect = messages.__getitem__
    controls.publish(*controls.state_control())
    sm.update(100)
    self.assertTrue(sm.valid['controlsState'] and sm.valid['carControl'])
    self.assertNotEqual(sm['controlsState'].curvature, 0.)
    self.assertFalse(sm['carControl'].enabled or sm['carControl'].latActive or sm['carControl'].longActive)
