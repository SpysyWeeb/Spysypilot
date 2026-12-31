from opendbc.car.structs import car
import openpilot.cereal.messaging as messaging

PANDA_PERMISSION_MAX_AGE_NS = 250_000_000  # 2.5 reports at pandaStates' 10 Hz rate


class ControlsExt:
  """Steering without cruise control (SOL): steer only after the panda has confirmed that it lets the steering through"""

  def __init__(self):
    self._aol_requested = False
    self._aol_request_time = 0
    self._aol_first_panda_time = 0

  def get_lat_active(self, sm: messaging.SubMaster) -> bool:
    if not sm.alive['spysydriveStateSP'] or not sm.valid['spysydriveStateSP']:
      self._aol_requested = False
      return False

    aol = sm['spysydriveStateSP'].aol
    if not aol.available:
      self._aol_requested = False
      return bool(sm['selfdriveState'].active)

    if aol.active and not self._aol_requested:
      self._aol_request_time = sm.logMonoTime['spysydriveStateSP']
      self._aol_first_panda_time = 0
    self._aol_requested = bool(aol.active)
    panda_time = sm.logMonoTime['pandaStates']
    if not self._aol_requested or not sm.all_checks(['pandaStates']) or \
       sm.logMonoTime['spysydriveStateSP'] - panda_time >= PANDA_PERMISSION_MAX_AGE_NS:
      self._aol_first_panda_time = 0
      return False
    if panda_time <= self._aol_request_time:
      return False
    if not self._aol_first_panda_time:
      self._aol_first_panda_time = panda_time
    # pandad reads the state of the panda BEFORE it sends its heartbeat, so the first report after the request can be from before
    # an "off" that was still on its way: it needs a later one
    pandas = [p for p in sm['pandaStates'] if p.safetyModel not in (car.CarParams.SafetyModel.silent, car.CarParams.SafetyModel.noOutput)]
    return len(pandas) > 0 and panda_time > self._aol_first_panda_time and \
           all(p.safetyModel == car.CarParams.SafetyModel.hyundai and p.lateralAllowed for p in pandas)
