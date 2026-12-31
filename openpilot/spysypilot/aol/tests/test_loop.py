"""SOL from the driver's button to the steering command: the real selfdrived, controlsd, Hyundai code and panda safety code.
Simulated are the car, the driver, and pandad with its 10 Hz (the panda's state first, then the heartbeat)."""
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from opendbc.car import gen_empty_fingerprint
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.values import CAR
from opendbc.car.structs import car
from opendbc.safety.tests import test_hyundai
from opendbc.safety.tests.libsafety import libsafety_py
from openpilot.cereal import custom, log, messaging
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car import card
from openpilot.selfdrive.controls.controlsd import Controls
from openpilot.selfdrive.selfdrived.selfdrived import SelfdriveD

LKAS11, LFAHDA_MFC, CLU11 = 0x340, 0x485, 0x4F1
State = custom.AolState.AolStateEnum


def make_card(platform, alpha_long=True):
  """card as it starts in this car"""
  def get_car(can_recv, can_send, set_obd, alpha_long, is_release, cached):
    cp = interfaces[platform].get_params(platform, gen_empty_fingerprint(), [], alpha_long=alpha_long, is_release=is_release, docs=False)
    return interfaces[platform](cp)

  Params().put_bool("AlphaLongitudinalEnabled", alpha_long, block=True)
  with patch.object(card, 'get_car', get_car), patch.object(card.messaging, 'recv_one_retry', return_value=MagicMock(can=[1])):
    return card.Car()


class Sm(dict):
  """a SubMaster in which every message is there and good, unless a test says otherwise"""
  def __init__(self, services):
    super().__init__({s: getattr(messaging.new_message(s, 0) if s in ('pandaStates', 'onroadEvents') else messaging.new_message(s), s)
                      for s in services})
    self.alive = dict.fromkeys(services, True)
    self.valid = dict.fromkeys(services, True)
    self.freq_ok = dict.fromkeys(services, True)
    self.seen = dict.fromkeys(services, True)
    self.updated = dict.fromkeys(services, False) | {'modelV2': True}
    self.recv_frame = dict.fromkeys(services, 1)
    self.logMonoTime = dict.fromkeys(services, 1)
    self.frame = 0
    self.ignore_alive, self.ignore_valid = [], []

  def update(self, timeout=0):
    self.frame += 1
    for s in ('narrowRoadCameraState', 'gpsLocationExternal', 'gpsLocation', 'accelerometer', 'gyroscope'):
      if s in self.recv_frame:
        self.recv_frame[s] = self.frame

  def all_alive(self, services=None):
    return all(self.alive[s] for s in (services or self.alive))

  def all_valid(self, services=None):
    return all(self.valid[s] for s in (services or self.valid))

  def all_freq_ok(self, services=None):
    return True

  def all_checks(self, services=None):
    return self.all_alive(services) and self.all_valid(services)


class Loop:
  def __init__(self):
    Params().put_bool("OpenpilotEnabledToggle", True, block=True)
    made = make_card(CAR.HYUNDAI_PALISADE)
    self.CP = made.CP.as_reader() if hasattr(made.CP, 'as_reader') else made.CP
    self.CI = made.CI
    self.CI.CS.lkas11 = MagicMock(__getitem__=lambda *_: 0)
    self.CI.CS.clu11 = MagicMock(__getitem__=lambda *_: 0)

    self.sd = SelfdriveD(self.CP)
    self.sd.startup_event = None
    self.sd.initialized = True
    self.sd.sm = sm = Sm(self.sd.sm.services)
    sm['deviceState'].freeSpacePercent = 50
    sm['extrinsicsCalibration'].calStatus = 'calibrated'
    sm['deviceMotion'].posenetOK = sm['deviceMotion'].inputsOK = True
    sm['vehicleParameters'].valid = True
    sm['modelV2'].parallaxHead = 'V4.4.7'
    sm['modelV2'].action.desiredCurvature = .004
    sm.recv_frame['navRoute'] = sm.recv_frame['alertDebug'] = sm.recv_frame['lateralManeuverPlan'] = 0

    self.controls = Controls()
    self.controls.sm = csm = Sm(self.controls.sm.services)
    csm['modelV2'] = sm['modelV2']
    csm['vehicleParameters'].steerRatio = 15.
    csm['vehicleParameters'].stiffnessFactor = 1.
    csm['lateralDelay'].lateralDelay = .2
    csm.valid['lateralManeuverPlan'] = csm.valid['driverAssistance'] = False

    self.messages = test_hyundai.TestHyundaiSafety()
    self.messages.packer = libsafety_packer()
    self.panda = libsafety_py.libsafety
    self.start_panda()

    self.frame = 0
    self.main = self.main_button = self.lane_button = False
    self.gas = self.brake = self.cruise = False
    self.cruise_frame = 0
    self.late = False
    self.speed = 15.
    self.car = {'gearShifter': 'drive'}
    self.engaged = self.engaged_aol = False
    self.selfdrived_runs = self.can_ok = True
    self.torque, self.alerts, self.blocked, self.pressed = 0, [], 0, set()

  def start_panda(self):
    config = self.CP.safetyConfigs[0]
    self.panda.set_safety_hooks(config.safetyModel.raw, config.safetyParam)
    self.panda.init_tests()
    self.panda.set_alternative_experience(self.CP.alternativeExperience)

  def can(self):
    m = self.messages
    msgs = [m._user_gas_msg(self.gas), m._user_brake_msg(self.brake), m._speed_msg(self.speed * 3.6), m._torque_driver_msg(0)]
    if self.frame % 2 == 0:
      set_button = self.cruise and self.frame - self.cruise_frame < 10
      msgs += [m._button_msg(2 if set_button else 0, main_button=self.main_button),
               m.packer.make_can_msg_safety("SCC11", 0, {"MainMode_ACC": self.main}), m._pcm_status_msg(self.cruise and not set_button),
               m.packer.make_can_msg_safety("BCM_PO_11", 0, {"LDA_BTN": self.lane_button})]
    return msgs

  def car_state(self):
    CS = car.CarState.new_message(canValid=self.can_ok, vEgo=self.speed, vEgoRaw=self.speed, standstill=self.speed < .1, brakePressed=self.brake,
                                  gasPressed=self.gas, **self.car)
    CS.cruiseState.available = self.main
    CS.cruiseState.enabled = self.cruise
    CS.cruiseState.standstill = self.cruise and self.speed < .1
    buttons = {'mainCruise': self.main_button, 'lkas': self.lane_button}
    CS.buttonEvents = [{'type': k, 'pressed': v} for k, v in buttons.items() if v != (k in self.pressed)]
    self.pressed = {k for k, v in buttons.items() if v}
    return CS

  def step(self):
    now = self.frame * 10_000
    self.panda.set_timer(now)
    if self.can_ok:
      for msg in self.can():
        assert self.panda.safety_rx_hook(msg)
    if self.frame % 100 == 99:
      self.panda.safety_tick()
      self.panda.safety_heartbeat_check()
    assert not self.panda.safety_redundancy_fault

    sm, csm = self.sd.sm, self.controls.sm
    sm.updated['pandaStates'] = self.frame % 10 == 0
    if self.frame % 10 == 0:
      ps = log.PandaState.new_message(safetyModel=self.panda.get_current_safety_mode(), safetyParam=self.panda.get_current_safety_param(),
                                      alternativeExperience=self.CP.alternativeExperience, controlsAllowed=self.panda.get_controls_allowed(),
                                      lateralAllowed=self.panda.get_lateral_allowed())
      sm['pandaStates'] = csm['pandaStates'] = [ps]
      sm.logMonoTime['pandaStates'] = csm.logMonoTime['pandaStates'] = (now + 1) * 1000
      self.panda.safety_heartbeat(self.engaged)
      self.panda.safety_heartbeat_aol(self.engaged_aol)

    CS = self.car_state()
    if self.selfdrived_runs:
      sent = {}
      self.sd.pm = SimpleNamespace(send=lambda name, msg: sent.update({name: msg}))
      with patch('openpilot.selfdrive.selfdrived.selfdrived.messaging.recv_one', return_value=None if self.late else SimpleNamespace(carState=CS)):
        self.sd.step()
      csm['selfdriveState'] = sent['selfdriveState'].selfdriveState
      csm['spysydriveStateSP'] = sent['spysydriveStateSP'].spysydriveStateSP
      csm.logMonoTime['spysydriveStateSP'] = (now + 2) * 1000
      self.engaged, self.engaged_aol = self.sd.enabled, self.sd.aol.enabled
      self.alerts.append(csm['selfdriveState'].alertText1)
    else:
      csm.alive['spysydriveStateSP'] = False

    csm['carState'] = CS
    commands = {}
    self.controls.pm = SimpleNamespace(send=lambda name, msg: commands.update({name: msg}))
    self.controls.publish(*self.controls.state_control())
    self.CC = commands['carControl'].carControl
    sm['carControl'], sm['controlsState'] = self.CC, commands['controlsState'].controlsState

    self.CI.CS.out = CS.as_reader()
    output, can_sends = self.CI.apply(self.CC.as_reader(), now * 1000)
    csm['carOutput'].actuatorsOutput = output
    self.sent = {m[0] for m in can_sends}
    for addr, dat, bus in can_sends:
      ok = self.panda.safety_tx_hook(libsafety_py.make_CANPacket(addr, bus, dat))
      self.blocked += not ok
      if addr == LKAS11:
        self.torque = output.torqueOutputCan if ok else 0
    self.frame += 1

  def run(self, seconds):
    self.alerts, self.blocked = [], 0
    for _ in range(round(seconds * 100)):
      self.step()

  def press(self, button):
    setattr(self, button, True)
    if button == 'main_button':
      self.main = not self.main
    self.run(.2)
    setattr(self, button, False)
    self.step()

  def set_cruise(self):
    self.cruise, self.cruise_frame = True, self.frame
    self.run(1.)
    assert self.sd.enabled and self.CC.enabled and self.panda.get_controls_allowed() and not self.CC.longActive

  @property
  def steers(self):
    return self.CC.latActive and self.torque != 0


def libsafety_packer():
  from opendbc.safety.tests.common import CANPackerSafety
  return CANPackerSafety("hyundai_can_generated")


class TestLoop(OpenpilotTestCase):
  def setup_method(self):
    self.loop = Loop()
    self.loop.run(1.)
    assert not self.loop.steers and self.loop.blocked == 0

  def turn_on(self, button='main_button'):
    self.loop.press(button)
    self.loop.run(.5)
    assert self.loop.steers and self.loop.blocked == 0
    assert not self.loop.sd.enabled and not self.loop.CC.enabled and not self.loop.CC.longActive

  def assert_off(self):
    assert not self.loop.sd.aol.enabled and not self.loop.CC.latActive and self.loop.torque == 0
    assert not self.loop.panda.get_lateral_allowed()

  def test_main_switch(self):
    self.turn_on()
    self.loop.press('main_button')
    self.assert_off()
    assert self.loop.blocked == 0 and not any(self.loop.alerts)
    self.turn_on()

  def test_lane_button(self):
    self.turn_on('lane_button')
    self.loop.press('lane_button')
    self.assert_off()
    assert not any(self.loop.alerts)
    # and with the main switch on it changes only the steering
    self.loop.press('main_button')
    self.loop.run(.5)
    assert self.loop.steers
    self.loop.press('lane_button')
    self.loop.run(.5)
    self.assert_off()
    assert self.loop.main

  def test_switch_on_from_the_start(self):
    self.loop = Loop()
    self.loop.main = True
    for _ in range(300):
      self.loop.step()
      self.assert_off()
    assert not any(self.loop.alerts)
    self.loop.press('main_button')
    self.turn_on()

  def test_the_car_turns_its_switch_on_by_itself(self):
    for _ in range(3):
      self.loop.main = True
      self.loop.run(1.)
      self.assert_off()
      self.loop.main = False
      self.loop.run(.5)
      self.assert_off()

  def test_late_messages_do_not_repeat_a_press(self):
    self.turn_on('lane_button')
    for steers in (False, True):
      self.loop.lane_button = True
      self.loop.step()
      self.loop.late = True
      self.loop.step()
      self.loop.late = False
      self.loop.run(.1)
      self.loop.lane_button = False
      self.loop.run(.5)
      assert self.loop.steers == steers

  def test_pedals(self):
    self.turn_on()
    for pedal in ('brake', 'gas'):
      setattr(self.loop, pedal, True)
      self.loop.run(1.)
      assert self.loop.steers and self.loop.blocked == 0, pedal
      setattr(self.loop, pedal, False)
      self.loop.run(1.)
      assert self.loop.steers and self.loop.blocked == 0, pedal

  def test_pauses(self):
    self.turn_on()
    for change, back in (({'doorOpen': True}, {'doorOpen': False}), ({'parkingBrake': True}, {'parkingBrake': False})):
      self.loop.car.update(change)
      self.loop.run(.5)
      assert self.loop.sd.aol.enabled and not self.loop.CC.latActive and self.loop.torque == 0
      assert self.loop.alerts[-1] == "Steering Paused"
      self.loop.car.update(back)
      self.loop.run(.5)
      assert self.loop.steers and self.loop.blocked == 0
    self.loop.speed = 0.
    self.loop.brake = True
    self.loop.run(5.)
    assert self.loop.sd.aol.enabled and not self.loop.CC.latActive and self.loop.torque == 0
    self.loop.car['doorOpen'] = True
    self.loop.run(1.)
    self.loop.car['doorOpen'] = False
    assert not any(self.loop.alerts)
    # the Palisade's steering reports a fault while it stands
    self.loop.car['steerFaultTemporary'] = True
    self.loop.run(5.)
    assert self.loop.sd.aol.enabled
    self.loop.car['steerFaultTemporary'] = False
    self.loop.speed, self.loop.brake = 5., False
    self.loop.run(.5)
    assert self.loop.steers and self.loop.blocked == 0

  def test_a_fault_that_outlasts_a_pause(self):
    """It does not steer again by itself much later"""
    valid = self.loop.sd.sm.valid
    for speed in (0., 15.):  # at the kerb, and a door signal of a moment while driving
      self.turn_on('lane_button')
      self.loop.speed = speed
      valid['modelV2'] = False
      self.loop.run(.5)
      self.loop.car['doorOpen'] = True
      self.loop.run(.05)
      self.loop.car['doorOpen'] = False
      self.loop.speed = 15.
      self.loop.run(2.)
      assert not self.loop.steers and set(self.loop.alerts) == {"Steering Temporarily Unavailable"}
      self.loop.run(2.)
      self.assert_off()
      assert "Always-On Lateral DISENGAGED" in self.loop.alerts
      valid['modelV2'] = True
      self.loop.run(5.)
      self.assert_off()

  def test_reverse_and_park(self):
    for gear in ('reverse', 'park'):
      self.turn_on('lane_button')
      self.loop.car['gearShifter'] = gear
      self.loop.step()
      assert not self.loop.CC.latActive and self.loop.torque == 0
      self.loop.run(5.)
      self.assert_off()
      assert not any("Always-On" in a or "Steering" in a for a in self.loop.alerts)
      self.loop.car['gearShifter'] = 'drive'
      self.loop.run(1.)
      self.assert_off()

  def test_with_the_cars_cruise_control(self):
    self.turn_on()
    self.loop.set_cruise()
    assert self.loop.steers and self.loop.blocked == 0
    # the lane keeping button ends the steering, the car keeps its speed
    self.loop.press('lane_button')
    self.loop.run(1.)
    assert self.loop.sd.enabled and self.loop.torque == 0 and not self.loop.CC.latActive
    assert not self.loop.CC.cruiseControl.cancel and CLU11 not in self.loop.sent
    assert not self.loop.panda.get_lateral_allowed() and not any(self.loop.alerts)
    self.loop.press('lane_button')
    self.loop.run(1.)
    assert self.loop.steers
    # the brake ends the cruise control, not the steering
    self.loop.brake, self.loop.cruise = True, False
    self.loop.run(1.)
    assert not self.loop.sd.enabled and self.loop.steers and self.loop.blocked == 0

  def test_never_drives_off_by_itself(self):
    self.turn_on()
    self.loop.set_cruise()
    self.loop.speed = 0.
    for _ in range(300):
      self.loop.step()
      assert self.loop.sd.enabled and self.loop.sent <= {LKAS11, LFAHDA_MFC}
      assert not self.loop.CC.cruiseControl.resume and self.loop.CC.actuators.accel == 0.

  def test_the_panda_refuses(self):
    self.turn_on()
    self.loop.start_panda()
    self.loop.run(1.)
    self.assert_off()
    assert "Always-On Lateral DISENGAGED" in self.loop.alerts
    self.turn_on('lane_button')

  def test_it_ends_with_cruise_control_on(self):
    """The car keeps its speed without the steering: the driver has to hear it"""
    self.turn_on()
    self.loop.set_cruise()
    # one heartbeat that says off, for example because of a late message
    self.loop.panda.safety_heartbeat_aol(False)
    self.loop.step()
    assert self.loop.torque == 0
    self.loop.run(1.)
    self.assert_off()
    assert self.loop.sd.enabled and self.loop.alerts[-1] == "Always-On Lateral DISENGAGED"
    # an alert about the driver does not hide it
    self.loop.press('lane_button')
    self.loop.run(5.)
    assert self.loop.steers
    self.loop.sd.sm['driverMonitoringState'].alertLevel = 'three'
    self.loop.run(1.)
    assert self.loop.steers and self.loop.alerts[-1] == "DISENGAGE IMMEDIATELY"
    self.loop.panda.safety_heartbeat_aol(False)
    self.loop.run(1.)
    assert self.loop.alerts[-1] == "Always-On Lateral DISENGAGED"

  def test_lockout_of_a_distracted_driver(self):
    """It ends the steering, and the driver hears it with and without cruise control"""
    dm = self.loop.sd.sm['driverMonitoringState']
    self.turn_on()
    for cruise in (False, True):
      if cruise:
        self.loop.set_cruise()
      dm.alertLevel = 'three'
      self.loop.run(1.)
      assert self.loop.steers and self.loop.alerts[-1] == "DISENGAGE IMMEDIATELY"
      dm.lockout = True
      self.loop.run(1.)
      self.assert_off()
      assert self.loop.sd.enabled == cruise and self.loop.alerts[-1] == "Always-On Lateral DISENGAGED"
      # it can't be turned on again before the lockout ends, and does not come back by itself
      self.loop.press('lane_button')
      self.loop.run(1.)
      self.assert_off()
      dm.alertLevel, dm.lockout = 'none', False
      self.loop.run(1.)
      self.assert_off()
      if not cruise:
        self.turn_on('lane_button')

  def test_one_bad_model_message(self):
    self.turn_on()
    self.loop.sd.sm.valid['modelV2'] = False
    self.loop.step()
    self.loop.sd.sm.valid['modelV2'] = True
    self.loop.run(1.)
    assert self.loop.steers
    self.loop.sd.sm.valid['modelV2'] = False
    self.loop.run(4.)
    self.assert_off()

  def test_lost_can(self):
    self.turn_on()
    self.loop.can_ok = False
    self.loop.step()
    assert not self.loop.CC.latActive and self.loop.torque == 0
    self.loop.run(3.)
    self.assert_off()
    self.loop.can_ok = True
    self.loop.run(3.)
    self.assert_off()

  def test_selfdrived_hangs(self):
    self.turn_on()
    self.loop.selfdrived_runs = False
    self.loop.step()
    assert not self.loop.CC.latActive and self.loop.torque == 0

  def test_dock_lost(self):
    """The big model stops: the steering ends after a warning, also without cruise control"""
    sm = self.loop.sd.sm
    sm['deviceState'].chestnutPresent = True
    self.loop.sd.chestnut_active = True
    self.turn_on()
    assert self.loop.sd.big_model_active
    sm['deviceState'].chestnutPresent = False
    self.loop.run(1.)
    assert self.loop.sd.aol.state_machine.state == State.softDisabling and self.loop.steers
    assert "Steering Temporarily Unavailable" in self.loop.alerts or "Big Model Failed " in self.loop.alerts
    self.loop.run(3.)
    self.assert_off()

  def test_dock_lost_during_a_pause(self):
    self.loop.sd.sm['deviceState'].chestnutPresent = True
    self.loop.sd.chestnut_active = True
    self.turn_on('lane_button')
    self.loop.car['doorOpen'] = True
    self.loop.run(.5)
    self.loop.sd.sm['deviceState'].chestnutPresent = False
    self.loop.run(5.)
    self.loop.car['doorOpen'] = False
    self.loop.run(5.)
    self.assert_off()
    # one press turns it on again, with the small model
    self.turn_on('lane_button')

  def test_big_model_loads(self):
    self.loop.sd.chestnut_loading = True
    self.loop.press('main_button')
    self.loop.run(1.)
    self.assert_off()
    # it does not start by itself when the model is ready
    self.loop.sd.chestnut_loading = False
    self.loop.run(1.)
    self.assert_off()

  def test_alerts_about_the_steering(self):
    self.turn_on()
    self.loop.car['leftBlinker'] = True
    self.loop.run(.5)
    assert "Blinker seen" in self.loop.alerts
    self.loop.car['leftBlindspot'] = True
    self.loop.run(.5)
    assert "Car Detected in Blindspot" in self.loop.alerts
    self.loop.car.update(leftBlinker=False, leftBlindspot=False)
    self.loop.run(.5)
    assert self.loop.alerts[-1] == ""
    # not when it does not steer
    self.loop.press('main_button')
    self.loop.car['leftBlinker'] = True
    self.loop.run(.5)
    assert not any(self.loop.alerts)

  def test_route_received(self):
    """The notice shows without dashcam mode too, also while SOL steers"""
    for route, steers in ((100, False), (0, True), (100, True)):
      if steers and not self.loop.steers:
        self.turn_on()
      self.loop.sd.sm['navRoute'].coordinates = [{'latitude': 40. + i / 1e3, 'longitude': -80.} for i in range(route)]
      self.loop.run(6.)
      assert self.loop.steers == steers
      assert abs(self.loop.alerts.count("Route received") - (400 if route else 0)) <= 1, (route, steers)
      assert set(self.loop.alerts) <= {"", "Route received"}
