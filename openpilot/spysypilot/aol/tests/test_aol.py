"""The parts around SOL: the messages, the panda's permission, the state machine, the driver monitoring, the screen and the sound"""
from types import SimpleNamespace

from opendbc.car.structs import car
from openpilot.cereal import custom, log, messaging
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.realtime import DT_CTRL, DT_DMON
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.controlsd_ext import ControlsExt, PANDA_PERMISSION_MAX_AGE_NS
from openpilot.selfdrive.monitoring.policy import DriverMonitoring
from openpilot.selfdrive.ui.soundd import SELFDRIVE_STATE_TIMEOUT, check_selfdrive_timeout_alert
from openpilot.selfdrive.ui.ui_state import UIState, UIStatus
from openpilot.spysypilot.aol.state import AolStateMachine, State

SafetyModel = car.CarParams.SafetyModel
MS = 1_000_000


class Sm(dict):
  def __init__(self, **messages):
    super().__init__(messages)
    self.alive = dict.fromkeys(messages, True)
    self.valid = dict.fromkeys(messages, True)
    self.updated = dict.fromkeys(messages, True)
    self.recv_time = dict.fromkeys(messages, 0.)
    self.logMonoTime = dict.fromkeys(messages, 0)
    self.frame = 2

  def all_checks(self, services):
    return all(self.alive[s] and self.valid[s] for s in services)


def aol_message(**fields):
  return custom.SpysydriveStateSP.new_message(aol=fields)


class TestPermission(OpenpilotTestCase):
  def setup_method(self):
    self.reset()

  def reset(self):
    self.ext = ControlsExt()
    self.sm = Sm(spysydriveStateSP=aol_message(available=True, active=False), selfdriveState=log.SelfdriveState.new_message(), pandaStates=[])
    self.now = 0

  def step(self, active=True, panda=True, lateral=False, controls=False, model=SafetyModel.hyundai):
    """one report of the panda, and the state of SOL right after it"""
    self.now += 100 * MS
    if panda:
      self.sm['pandaStates'] = [log.PandaState.new_message(safetyModel=model, lateralAllowed=lateral, controlsAllowed=controls)]
      self.sm.logMonoTime['pandaStates'] = self.now
    self.sm['spysydriveStateSP'].aol.active = active
    self.sm.logMonoTime['spysydriveStateSP'] = self.now + 1
    return self.ext.get_lat_active(self.sm)

  def test_waits_for_the_panda(self):
    assert not self.step(active=False, lateral=True)
    assert not self.step(lateral=True)  # from before the request
    assert not self.step(lateral=True)  # may be from before an off that was on its way
    assert self.step(lateral=True)
    assert not self.step(lateral=False)

  def test_a_new_request_waits_again(self):
    for _ in range(2):
      assert [self.step(lateral=True) for _ in range(3)] == [False, False, True]
      assert not self.step(active=False, lateral=True)

  def test_cruise_control_is_no_permission(self):
    assert not any(self.step(controls=True) for _ in range(5))

  def test_other_modes_of_the_panda(self):
    for model in (SafetyModel.silent, SafetyModel.noOutput, SafetyModel.elm327, SafetyModel.hyundaiCanfd):
      self.ext = ControlsExt()
      assert not any(self.step(lateral=True, controls=True, model=model) for _ in range(5)), model

  def test_old_or_bad_messages(self):
    for service in ('spysydriveStateSP', 'pandaStates'):
      for field in ('alive', 'valid'):
        self.reset()
        assert [self.step(lateral=True) for _ in range(3)][-1]
        getattr(self.sm, field)[service] = False
        self.sm['selfdriveState'].active = True  # no way around it
        assert not self.step(lateral=True), (service, field)
    self.reset()
    assert [self.step(lateral=True) for _ in range(3)][-1]
    late = [self.step(panda=False) for _ in range(5)]
    assert not any(late[PANDA_PERMISSION_MAX_AGE_NS // (100 * MS):])


class TestStateMachine(OpenpilotTestCase):
  def step(self, *events):
    self.sm.clear_events()
    for e in events:
      self.sm.add_event(e)
    return self.sm.update()

  def setup_method(self):
    self.sm = AolStateMachine(DT_CTRL)

  def test_faults_come_first(self):
    for fault in ('immediateDisable', 'userDisable'):
      self.step('lkasEnable')
      assert self.step(fault, 'lkasEnable', 'overrideLateral', 'canPause') == (False, False)
    assert self.step('lkasEnable', 'softDisable') == (False, False)

  def test_soft_disable(self):
    self.step('lkasEnable')
    for _ in range(int(2.9 / DT_CTRL)):
      assert self.step('softDisable') == (True, True)
    assert self.step() == (True, True)  # gone in time, and the 3 seconds start again
    seconds = 0.
    while self.step('softDisable')[0]:
      seconds += DT_CTRL
    assert abs(seconds - 3.) < .1
    assert self.step() == (False, False)

  def test_what_only_blocks_turning_it_on(self):
    assert self.step('lkasEnable', 'noEntry') == (False, False)
    self.step('lkasEnable')
    assert self.step('noEntry') == (True, True)
    self.step('noEntry', 'canPause')
    assert self.step('noEntry') == (True, True)

  def test_pause(self):
    self.step('lkasEnable')
    assert self.step('canPause') == (True, False)
    assert self.step('canPause', 'softDisable') == (True, False)
    assert self.step('overrideLateral') == (True, True)
    assert self.sm.state == State.overriding

  def test_fault_after_a_pause(self):
    """It goes on by itself only when the fault is short"""
    for seconds, goes_on in ((2., True), (3.1, False)):
      self.step('lkasEnable')
      self.step('softDisable')
      for _ in range(1000):  # a door that stays open does not end it
        assert self.step('canPause', 'softDisable') == (True, False)
      for _ in range(int(seconds / DT_CTRL)):
        assert not self.step('softDisable')[1]
      assert self.step() == (goes_on, goes_on)


class TestAround(OpenpilotTestCase):
  def test_messages(self):
    assert SERVICE_LIST['spysydriveStateSP'].frequency == 100.
    event = messaging.new_message('spysydriveStateSP')
    event.spysydriveStateSP.aol = {'state': 'enabled', 'enabled': True, 'active': True, 'available': True}
    with log.Event.from_bytes(event.to_bytes()) as read:
      assert read.which() == 'spysydriveStateSP' and read.spysydriveStateSP.aol.active
    assert log.PandaState.new_message(lateralAllowed=True).lateralAllowed

  def test_driver_monitoring(self):
    """Looking away while only SOL steers ends in the same alerts as with full engagement"""
    def levels(enabled, lat_active, face=1., **pressed):
      dm = DriverMonitoring()
      driver = log.DriverStateV2.new_message()
      for side in (driver.leftDriverData, driver.rightDriverData):
        side.faceOrientation, side.facePosition = [0., 0., 0.], [0., 0.]
        side.faceOrientationStd, side.facePositionStd = [0., 0., 0.], [0., 0.]
        side.faceProb, side.phoneProb = face, face
      meta = SimpleNamespace(disengagePredictions=SimpleNamespace(brakeDisengageProbs=[0.]))
      sm = {'driverStateV2': driver, 'extrinsicsCalibration': SimpleNamespace(rpyCalib=[0., 0., 0.]), 'modelV2': SimpleNamespace(meta=meta),
            'carState': car.CarState.new_message(vEgo=20., gearShifter='drive', **pressed), 'selfdriveState': SimpleNamespace(enabled=enabled),
            'carControl': SimpleNamespace(latActive=lat_active)}
      seen = []
      for _ in range(int(40 / DT_DMON)):
        dm.run_step(sm)
        seen.append(int(dm.alert_level))
      return seen

    assert max(levels(False, False)) == 0
    assert levels(False, True) == levels(True, True)
    assert max(levels(False, True)) == 3
    # no face to be seen: the foot on the gas is no sign that the driver watches the steering, the hand on the wheel is
    assert max(levels(False, True, face=0., gasPressed=True)) == 3
    assert max(levels(False, True, face=0., steeringPressed=True)) == 0
    assert max(levels(True, True, face=0., gasPressed=True)) == 0

  def test_the_colour_shows_the_steering(self):
    ui = object.__new__(UIState)
    ui.started = ui._started_prev = True
    ui._engaged_prev = False
    ui._engaged_transition_callbacks, ui._offroad_transition_callbacks = [], []
    for available, enabled, active, overriding, alive, want in (
      (True, False, False, False, True, UIStatus.DISENGAGED),
      (True, False, True, False, True, UIStatus.AOL_ACTIVE),
      (True, False, True, True, True, UIStatus.OVERRIDE),
      (True, False, True, False, False, UIStatus.DISENGAGED),
      (True, True, True, False, True, UIStatus.ENGAGED),
      (True, True, False, False, True, UIStatus.DISENGAGED),  # the car holds the speed, nothing steers
      (False, True, False, False, True, UIStatus.ENGAGED),
      (False, 'overriding', False, False, True, UIStatus.OVERRIDE),
      (True, 'overriding', False, False, True, UIStatus.DISENGAGED),  # gas with cruise control
      (True, 'overriding', True, False, True, UIStatus.ENGAGED),
    ):
      ui.status = None
      ui.sm = Sm(selfdriveState=log.SelfdriveState.new_message(enabled=bool(enabled), state=enabled if isinstance(enabled, str) else
                                                                     'enabled' if enabled else 'disabled'),
                 spysydriveStateSP=aol_message(available=available, enabled=active, active=active, state='overriding' if overriding else 'enabled'))
      ui.sm.alive['spysydriveStateSP'] = alive
      ui._update_status()
      assert ui.status == want
      assert ui.engaged == bool(enabled or active)  # no restart or reset from the settings

  def test_sound_when_selfdrived_hangs(self, mocker):
    clock = mocker.patch("openpilot.selfdrive.ui.soundd.time.monotonic", return_value=SELFDRIVE_STATE_TIMEOUT + .1)
    for enabled in (False, True):
      sm = Sm(selfdriveState=log.SelfdriveState.new_message(enabled=False), spysydriveStateSP=aol_message(enabled=enabled))
      assert check_selfdrive_timeout_alert(sm) == enabled
    clock.return_value = SELFDRIVE_STATE_TIMEOUT
    assert not check_selfdrive_timeout_alert(sm)
