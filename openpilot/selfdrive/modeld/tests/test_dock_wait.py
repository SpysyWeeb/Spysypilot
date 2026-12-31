"""How modeld waits for the Chestnut: a remote start gives the dock no power until the driver gets in with the key.
The scenarios are those of the daily branch."""
from types import SimpleNamespace

from opendbc.car.structs import car
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.modeld import modeld

# the carState a scenario publishes at a poll second t: (gear, canValid, vEgo), None for no message since the last poll,
# or 'raise' for a read that raises
CAR_STATES = {
  'parked_late_link': lambda t: ('park', True, 0.),
  'parked_then_drive': lambda t: ('park' if t < 200 else 'drive', True, 0.),
  'stale_carstate': lambda t: ('park', True, 0.) if t < 20 else None,
  'can_invalid': lambda t: ('park', t < 200, 0.),
  'park_but_moving': lambda t: ('park', True, 0. if t < 200 else 5.),
  'driving_no_link': lambda t: ('drive', True, 8.),
  'unknown_gear': lambda t: ('unknown', True, 0.),
  'parked_engine_off': lambda t: ('park', True, 0.),
  'carstate_error': lambda t: 'raise' if 30 <= t < 40 or t >= 100 else ('park', True, 0.),
}
# the second the PCIe link comes up; the other scenarios never get it
LINK_AT = {'ready': 0, 'late_link': 2, 'load_error': 0, 'parked_late_link': 300}
# the second the link wait ends and the reason it logs
WAIT_END = {'ready': (0, 'link up'), 'late_link': (2, 'link up'), 'load_error': (0, 'link up'), 'no_link': (60, 'no carState'),
            'parked_late_link': (300, 'link up'), 'parked_then_drive': (200, 'gear drive'), 'stale_carstate': (60, 'no carState'),
            'can_invalid': (200, 'CAN invalid'), 'park_but_moving': (200, 'moving'), 'driving_no_link': (60, 'gear drive'),
            'unknown_gear': (60, 'gear unknown'), 'carstate_error': (100, 'carState error')}
ENGINE_OFF = 600


class TestDockWait(OpenpilotTestCase):
  def test_startup_enumeration_link_and_standby(self, monkeypatch):
    for scenario in ('ready', 'cable_only', 'late_link', 'no_link', 'load_error', 'no_chestnut', *CAR_STATES):
      with self.subTest(scenario=scenario):
        self.check(monkeypatch, scenario)

  def check(self, monkeypatch, scenario):
    calls, values, requests, polls, logged, errors = [], {}, [], [], [], []
    clock = [0.0]

    class StartupDone(Exception):
      pass

    class EngineOff(Exception):
      # manager stops modeld when the ignition goes off
      pass

    class Params:
      def get_bool(self, key):
        return values.get(key, False)

      def put_bool(self, key, value, block=False):
        values[key] = value

      def remove(self, key):
        values.pop(key, None)

    class Vision:
      width, height, buffer_len = 4, 2, 16

      def __init__(self, *_):
        pass

      @staticmethod
      def available_streams(*_, **__):
        return [modeld.VisionStreamType.VISION_STREAM_NARROW_ROAD]

      def connect(self, *_):
        return True

    class Model:
      def __init__(self, _w, _h, chestnut):
        self.chestnut = chestnut
        self.parallax_runner = None
        calls.append('big' if chestnut else 'small')
        if chestnut and scenario == 'load_error':
          raise RuntimeError('test load failure')

      def warmup(self):
        calls.append('warm_big' if self.chestnut else 'warm_small')

    class Thread:
      def __init__(self, target, daemon):
        assert daemon
        self.target = target

      def start(self):
        calls.append('loader')
        self.target()

      def join(self, timeout):
        # the load itself keeps its own timeout, however long the link wait was
        assert timeout == modeld.BIG_MODEL_TIMEOUT

      def is_alive(self):
        return False

    class SubMaster:
      def __init__(self, services):
        assert services == ['carState']
        self.updated = {'carState': False}
        self.car_state = car.CarState.new_message().as_reader()

      def update(self, timeout):
        assert timeout == 0
        polls.append(clock[0])
        sample = CAR_STATES.get(scenario, lambda _: None)(clock[0])
        if sample == 'raise':
          raise RuntimeError('test carState read failure')
        self.updated['carState'] = sample is not None
        if sample is not None:
          gear, can_valid, v_ego = sample
          self.car_state = car.CarState.new_message(gearShifter=gear, canValid=can_valid, vEgo=v_ego).as_reader()

      def __getitem__(self, service):
        return self.car_state

    def enumeration():
      calls.append('enumerate')
      if scenario == 'cable_only':
        clock[0] += 10.1
        raise TimeoutError('test no device')

    def link(request=True):
      calls.append('link')
      requests.append((clock[0], request))
      # power is requested only in the first 60 s, as before; after that the link is only read
      assert request is (clock[0] < modeld.BIG_MODEL_TIMEOUT)
      return scenario in LINK_AT and clock[0] >= LINK_AT[scenario]

    def sleep(seconds):
      assert values['ChestnutLoading'] is True, 'Big Model Loading shows for the whole wait'
      clock[0] += seconds
      if clock[0] >= ENGINE_OFF:
        raise EngineOff

    def realtime(*_):
      assert values['ChestnutLoading'] is False
      raise StartupDone

    monkeypatch.setattr(modeld, 'Params', Params)
    monkeypatch.setattr(modeld, 'VisionIpcClient', Vision)
    monkeypatch.setattr(modeld, 'ModelState', Model)
    monkeypatch.setattr(modeld, 'SubMaster', SubMaster)
    monkeypatch.setattr(modeld, 'threading', SimpleNamespace(Thread=Thread))
    monkeypatch.setattr(modeld, 'time', SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(modeld, 'gc', SimpleNamespace(disable=lambda: None))
    monkeypatch.setattr(modeld, 'cloudlog', SimpleNamespace(warning=lambda *_: None, error=lambda *_: None,
                                                          exception=errors.append, event=lambda *a, **kw: logged.append((*a, kw))))
    monkeypatch.setattr(modeld, 'chestnut_compiled', lambda: scenario != 'no_chestnut')
    monkeypatch.setattr(modeld, 'chestnut_present', lambda: scenario != 'cable_only')
    monkeypatch.setattr(modeld, 'cable_connected', lambda: True)
    monkeypatch.setattr(modeld, 'usb_host_connected', lambda: False)
    monkeypatch.setattr(modeld, 'has_side_net', lambda: False)
    monkeypatch.setattr(modeld, 'has_cabin', lambda: False)
    monkeypatch.setattr(modeld, 'wait_for_chestnut', enumeration)
    monkeypatch.setattr(modeld, 'link_up', link)
    monkeypatch.setattr(modeld, 'config_realtime_process', realtime)
    try:
      modeld.main()
      raise AssertionError('modeld.main() returned')
    except (EngineOff, StartupDone) as e:
      assert isinstance(e, EngineOff) == (scenario == 'parked_engine_off')

    # no failure asks for an onroad cycle: it would take the steering away in a drive that has begun
    assert 'OnroadCycleRequested' not in values
    assert 'ChestnutRetry' not in values
    if scenario == 'no_chestnut':
      assert calls == ['small']
      assert 'ChestnutActive' not in values
      return
    assert calls[0] == 'enumerate'
    if scenario == 'parked_engine_off':
      # nobody got in: Big Model Loading until the engine stops, with no load, no model built and nothing recorded
      assert calls == ['enumerate'] + ['link'] * ENGINE_OFF
      assert polls == list(range(ENGINE_OFF))
      assert values['ChestnutLoading'] is True
      assert 'ChestnutActive' not in values
      assert not logged
      return
    success = scenario in ('ready', 'late_link', 'parked_late_link')
    # every Chestnut start records the outcome, so a failure raises Big Model Failed at once
    assert values['ChestnutActive'] is success
    if scenario == 'cable_only':
      assert calls == ['enumerate', 'small']
      assert clock[0] < 11
      assert not logged
      return
    end, reason = WAIT_END[scenario]
    # the wait ends at the poll that sees the link or the car leave Park, and the models load straight after
    assert clock[0] == end
    assert logged == [('chestnut link wait ended', {'link': reason == 'link up', 'waited': end, 'reason': reason, 'error': True})]
    # the car is checked at every poll while the link is down, so a carState means one since the last check
    assert polls == list(range(end if reason == 'link up' else end + 1))
    if scenario == 'parked_late_link':
      assert [request for t, request in requests if t >= modeld.BIG_MODEL_TIMEOUT] == [False] * (end - modeld.BIG_MODEL_TIMEOUT + 1)
    if scenario == 'carstate_error':
      # a read that raises is logged and counts as not parked: inside the first 60 s the wait goes on, after them it ends
      assert errors == ['chestnut link wait: carState read failed'] * 11
    if reason == 'link up':
      assert calls.index('link') < calls.index('loader')
      if scenario == 'late_link':
        assert calls.count('link') == 3
      if success:
        assert calls[-2:] == ['warm_big', 'small']
      else:
        assert calls[-1] == 'small'
    else:
      assert 'loader' not in calls
      assert calls[-1] == 'small'
