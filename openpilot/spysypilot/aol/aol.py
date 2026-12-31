"""Sometimes-On-Lateral (SOL, "aol" in the code): openpilot steers while the driver controls the speed, with the pedals or with
the car's own cruise control. From the daily branch, for Hyundai cars that keep their own cruise control.

On and off: the main switch of the cruise control, or the lane keeping button, which changes only the steering. Reverse and park
turn it off too.
The panda has to see the same button before it lets the steering through (opendbc/safety/aol.h)."""
from openpilot.cereal import log, messaging
from opendbc.car.structs import car
from opendbc.safety import ALTERNATIVE_EXPERIENCE
from openpilot.common.realtime import DT_CTRL
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.selfdrived.events import (ET, EVENTS, Events, Alert, Priority, AlertSize,
                                                   AlertStatus, VisualAlert, AudibleAlert)
from openpilot.spysypilot.aol.state import AolStateMachine, State

ButtonType = car.CarState.ButtonEvent.Type
GearShifter = car.CarState.GearShifter
EventName = log.OnroadEvent.EventName
OpenpilotState = log.SelfdriveState.OpenpilotState

# WARNING alerts about the steering. selfdrived shows WARNING alerts only while cruise control is engaged too
STEERING_WARNINGS = (EventName.preLaneChangeLeft, EventName.preLaneChangeRight, EventName.laneChangeBlocked, EventName.laneChange,
                     EventName.parallaxBlinkerLeft, EventName.parallaxBlinkerRight, EventName.steerSaturated)

# How long the one-shot "disengaged" warning stays up after SOL turns itself off
DISABLE_ALERT_TIME = 3.0
MAIN_BUTTON_TIME = 1.0  # the main switch follows its button within this time
PANDA_MISMATCH_TIME = 0.5  # five reports of the panda

# Cruise and pedals are independent on purpose; door, parking brake and temporary steering faults are handled below
SOL_MANAGED_EVENTS = {EventName.pcmDisable, EventName.buttonCancel, EventName.pedalPressed,
                      EventName.steerDisengage, EventName.wrongCarMode, EventName.wrongCruiseMode,
                      EventName.resumeBlocked, EventName.belowEngageSpeed, EventName.speedTooLow,
                      EventName.cruiseDisabled, EventName.doorOpen, EventName.parkBrake, EventName.steerTempUnavailable}


class AolDriver:
  """Runs next to selfdrived's own state machine. controlsd steers by aol.active instead of selfdriveState.active."""

  def __init__(self, selfdrived):
    self.sd = selfdrived
    self.CP = selfdrived.CP
    self.available = not self.CP.passive and bool(self.CP.alternativeExperience & ALTERNATIVE_EXPERIENCE.AOL_ENABLE)

    self.state_machine = AolStateMachine(DT_CTRL)
    self.enabled = False
    self.active = False

    self._main_switch_prev = False
    self._main_button_frames = 0
    self._mismatch_frames = 0
    self._disable_alert_frames = 0

  def check_panda_mismatch(self) -> None:
    """SOL steers, but the panda does not allow it. pandaStates comes at 10 Hz and later than the CAN messages, so not at once"""
    pandas = [ps for ps in self.sd.sm['pandaStates'] if ps.safetyModel == car.CarParams.SafetyModel.hyundai]
    allowed = len(pandas) > 0 and all(ps.lateralAllowed for ps in pandas)
    self._mismatch_frames = self._mismatch_frames + 1 if self.active and not allowed else 0
    if self._mismatch_frames >= int(PANDA_MISMATCH_TIME / DT_CTRL):
      cloudlog.error("SOL: the panda does not allow it")
      self.state_machine.add_event('immediateDisable')

  def update_events(self, CS) -> None:
    self.state_machine.clear_events()
    self.check_panda_mismatch()
    if not self.available or not CS.canValid:
      self.state_machine.add_event('immediateDisable')
    if any(not self.sd.sm.alive[s] or not self.sd.sm.valid[s] for s in ('controlsState', 'pandaStates', 'modelV2')):
      self.state_machine.add_event('softDisable')

    # The same faults as for full engagement. What only blocks turning on cruise control ends SOL too, as on the daily branch: for
    # example the lockout of a distracted driver
    for event in self.sd.events.events:
      if event in SOL_MANAGED_EVENTS:
        continue
      types = EVENTS[event]
      if ET.IMMEDIATE_DISABLE in types or (ET.NO_ENTRY in types and ET.SOFT_DISABLE not in types):
        self.state_machine.add_event('immediateDisable')
      elif ET.SOFT_DISABLE in types:
        self.state_machine.add_event('softDisable')

    # The model only looks ahead, and a parked car waits for a new press. The driver's own act, like a button: no alert
    if CS.gearShifter in (GearShifter.reverse, GearShifter.park):
      self.state_machine.add_event('userDisable')

    # The driver steers against or with it
    if CS.steeringPressed:
      self.state_machine.add_event('overrideLateral')

    # selfdrived uses the last carState again when the next one is late: its press counts once
    button_events = [] if CS is self.sd.CS_prev else CS.buttonEvents
    if any(be.type == ButtonType.lkas and be.pressed for be in button_events):
      self.state_machine.add_event('userDisable' if self.enabled else 'lkasEnable')

    # The main switch, turned on by its button: the panda reads the same signals. The car can turn it on by itself when it starts
    self._main_button_frames = max(self._main_button_frames - 1, 0)
    if any(be.type == ButtonType.mainCruise for be in button_events):
      self._main_button_frames = int(MAIN_BUTTON_TIME / DT_CTRL)
    if CS.canValid:
      main_switch = CS.cruiseState.available
      if main_switch and not self._main_switch_prev and self._main_button_frames > 0:
        self.state_machine.add_event('lkasEnable')
      elif not main_switch and self._main_switch_prev:
        self.state_machine.add_event('userDisable' if self._main_button_frames > 0 else 'immediateDisable')
      self._main_switch_prev = main_switch

    # Door open or parking brake: pause, and go on by itself afterwards
    if CS.doorOpen or CS.parkingBrake:
      self.state_machine.add_event('canPause')

    if CS.steerFaultPermanent:
      self.state_machine.add_event('immediateDisable')
    elif CS.steerFaultTemporary:
      # The Palisade's MDPS raises a temporary fault about a second after the steering pauses at every stop, until the car
      # moves again. controlsd sends nothing at standstill, so it only counts while the car moves
      if not self.standstill(CS):
        self.state_machine.add_event('softDisable')

  def standstill(self, CS) -> bool:
    return abs(CS.vEgo) <= max(self.CP.minSteerSpeed, 0.3) or CS.standstill

  def update(self, CS) -> None:
    prev_enabled = self.enabled
    self.enabled, self.active = self.state_machine.update()

    intentional = self.state_machine.has('userDisable')
    if self.enabled:
      self._disable_alert_frames = 0
    elif prev_enabled:
      cloudlog.event("SOL off", intentional=intentional, events=self.sd.events.names)
      self._disable_alert_frames = 0 if intentional else int(DISABLE_ALERT_TIME / DT_CTRL)
    else:
      self._disable_alert_frames = max(self._disable_alert_frames - 1, 0)

  def create_alerts(self, callback_args: list) -> list:
    """What selfdrived does not show: its WARNING alerts about the steering without cruise control, and that SOL pauses or ends.
    The last two also with cruise control, which goes on without the steering"""
    CS = callback_args[1]
    alerts = []
    if self.active and not self.sd.enabled:
      warnings = Events()
      for event in STEERING_WARNINGS:
        if event in self.sd.events.events:
          warnings.add(event)
      alerts += warnings.create_alerts([ET.WARNING], callback_args)
    pausing = self.state_machine.state == State.paused
    soft_disabling = self.state_machine.state == State.softDisabling or (pausing and not self.state_machine.has('canPause'))
    if pausing and not soft_disabling and not self.standstill(CS):
      a = Alert("Steering Paused", "Door Open" if CS.doorOpen else "Parking Brake Engaged",
                AlertStatus.userPrompt, AlertSize.small, Priority.LOW,
                VisualAlert.steerRequired, AudibleAlert.prompt, .2)
      a.alert_type = "aolPaused/warning"
      a.event_type = ET.WARNING
      alerts.append(a)
    if soft_disabling and self.sd.state_machine.state != OpenpilotState.softDisabling:
      a = Alert("Steering Temporarily Unavailable", "Always-On Lateral disengaging",
                AlertStatus.userPrompt, AlertSize.small, Priority.LOW,
                VisualAlert.steerRequired, AudibleAlert.prompt, .2)
      a.alert_type = "aolSoftDisabling/warning"
      a.event_type = ET.WARNING
      alerts.append(a)
    if self._disable_alert_frames > 0:
      a = Alert("Always-On Lateral DISENGAGED", "Steering is off",
                AlertStatus.userPrompt, AlertSize.mid, Priority.HIGH,
                VisualAlert.steerRequired, AudibleAlert.warningSoft, .2)
      a.alert_type = "aolDisengaged/warning"
      a.event_type = ET.WARNING
      alerts.append(a)
    return alerts

  def publish(self, pm) -> None:
    msg = messaging.new_message('spysydriveStateSP')
    msg.valid = True
    aol = msg.spysydriveStateSP.aol
    aol.state = self.state_machine.state
    aol.enabled = self.enabled
    aol.active = self.active
    aol.available = self.available
    pm.send('spysydriveStateSP', msg)
