
from openpilot.common.test import OpenpilotTestCase
from openpilot.common.params import Params
from openpilot.system.hardware.power_monitoring import PowerMonitoring, CAR_BATTERY_CAPACITY_uWh, \
                                                CAR_CHARGING_RATE_W, VBATT_PAUSE_CHARGING, DELAY_SHUTDOWN_TIME_S, \
                                                MAX_OWN_DRAW_CORRECTION_MV, own_draw_correction_mV

# Create fake time
ssb = 0.
def mock_time_monotonic():
  global ssb
  ssb += 1.
  return ssb

def set_mock_time(value):
  global ssb
  ssb = value

TEST_DURATION_S = 50
GOOD_VOLTAGE = 12 * 1e3
VOLTAGE_BELOW_PAUSE_CHARGING = (VBATT_PAUSE_CHARGING - 1) * 1e3

def pm_patch(mocker, name, value, constant=False):
  if constant:
    mocker.patch(f"openpilot.system.hardware.power_monitoring.{name}", value)
  else:
    mocker.patch(f"openpilot.system.hardware.power_monitoring.{name}", return_value=value)


class TestPowerMonitoring(OpenpilotTestCase):
  def setup_method(self):
    self._fixture("mocker").patch("time.monotonic", mock_time_monotonic)
    self.params = Params()

  # Test to see that it doesn't do anything when pandaState is None
  def test_panda_state_present(self):
    pm = PowerMonitoring()
    for _ in range(10):
      pm.calculate(None, False)
    assert pm.get_power_used() == 0
    assert pm.get_car_battery_capacity() == (CAR_BATTERY_CAPACITY_uWh / 10)

  # Test to see that it doesn't integrate offroad when ignition is True
  def test_offroad_ignition(self):
    pm = PowerMonitoring()
    for _ in range(10):
      pm.calculate(GOOD_VOLTAGE, True)
    assert pm.get_power_used() == 0

  # Test to see that it integrates with discharging battery
  def test_offroad_integration_discharging(self, mocker):
    POWER_DRAW = 4
    pm_patch(mocker, "HARDWARE.get_current_power_draw", POWER_DRAW)
    pm = PowerMonitoring()
    for _ in range(TEST_DURATION_S + 1):
      pm.calculate(GOOD_VOLTAGE, False)
    expected_power_usage = ((TEST_DURATION_S/3600) * POWER_DRAW * 1e6)
    assert abs(pm.get_power_used() - expected_power_usage) < 10

  # Test to check positive integration of car_battery_capacity
  def test_car_battery_integration_onroad(self, mocker):
    POWER_DRAW = 4
    pm_patch(mocker, "HARDWARE.get_current_power_draw", POWER_DRAW)
    pm = PowerMonitoring()
    pm.car_battery_capacity_uWh = 0
    for _ in range(TEST_DURATION_S + 1):
      pm.calculate(GOOD_VOLTAGE, True)
    expected_capacity = ((TEST_DURATION_S/3600) * CAR_CHARGING_RATE_W * 1e6)
    assert abs(pm.get_car_battery_capacity() - expected_capacity) < 10

  # Test to check positive integration upper limit
  def test_car_battery_integration_upper_limit(self, mocker):
    POWER_DRAW = 4
    pm_patch(mocker, "HARDWARE.get_current_power_draw", POWER_DRAW)
    pm = PowerMonitoring()
    pm.car_battery_capacity_uWh = CAR_BATTERY_CAPACITY_uWh - 1000
    for _ in range(TEST_DURATION_S + 1):
      pm.calculate(GOOD_VOLTAGE, True)
    estimated_capacity = CAR_BATTERY_CAPACITY_uWh + (CAR_CHARGING_RATE_W / 3600 * 1e6)
    assert abs(pm.get_car_battery_capacity() - estimated_capacity) < 10

  # Test to check negative integration of car_battery_capacity
  def test_car_battery_integration_offroad(self, mocker):
    POWER_DRAW = 4
    pm_patch(mocker, "HARDWARE.get_current_power_draw", POWER_DRAW)
    pm = PowerMonitoring()
    pm.car_battery_capacity_uWh = CAR_BATTERY_CAPACITY_uWh
    for _ in range(TEST_DURATION_S + 1):
      pm.calculate(GOOD_VOLTAGE, False)
    expected_capacity = CAR_BATTERY_CAPACITY_uWh - ((TEST_DURATION_S/3600) * POWER_DRAW * 1e6)
    assert abs(pm.get_car_battery_capacity() - expected_capacity) < 10

  # Test to check negative integration lower limit
  def test_car_battery_integration_lower_limit(self, mocker):
    POWER_DRAW = 4
    pm_patch(mocker, "HARDWARE.get_current_power_draw", POWER_DRAW)
    pm = PowerMonitoring()
    pm.car_battery_capacity_uWh = 1000
    for _ in range(TEST_DURATION_S + 1):
      pm.calculate(GOOD_VOLTAGE, False)
    estimated_capacity = 0 - ((1/3600) * POWER_DRAW * 1e6)
    assert abs(pm.get_car_battery_capacity() - estimated_capacity) < 10

  # Test to check policy of stopping charging after MAX_TIME_OFFROAD_S
  def test_max_time_offroad(self, mocker):
    MOCKED_MAX_OFFROAD_TIME = 3600
    POWER_DRAW = 0 # To stop shutting down for other reasons
    pm_patch(mocker, "MAX_TIME_OFFROAD_S", MOCKED_MAX_OFFROAD_TIME, constant=True)
    pm_patch(mocker, "HARDWARE.get_current_power_draw", POWER_DRAW)
    pm = PowerMonitoring()
    pm.car_battery_capacity_uWh = CAR_BATTERY_CAPACITY_uWh
    start_time = ssb
    ignition = False
    set_mock_time(start_time + MOCKED_MAX_OFFROAD_TIME - 1)
    assert not pm.should_shutdown(ignition, True, start_time, False)
    set_mock_time(start_time + MOCKED_MAX_OFFROAD_TIME)
    assert pm.should_shutdown(ignition, True, start_time, False)

  def test_car_voltage(self, mocker):
    POWER_DRAW = 0 # To stop shutting down for other reasons
    TEST_TIME = 350
    VOLTAGE_SHUTDOWN_MIN_OFFROAD_TIME_S = 50
    pm_patch(mocker, "VOLTAGE_SHUTDOWN_MIN_OFFROAD_TIME_S", VOLTAGE_SHUTDOWN_MIN_OFFROAD_TIME_S, constant=True)
    pm_patch(mocker, "HARDWARE.get_current_power_draw", POWER_DRAW)
    pm = PowerMonitoring()
    pm.car_battery_capacity_uWh = CAR_BATTERY_CAPACITY_uWh
    ignition = False
    start_time = ssb
    for i in range(TEST_TIME):
      pm.calculate(VOLTAGE_BELOW_PAUSE_CHARGING, ignition)
      if i % 10 == 0:
        assert pm.should_shutdown(ignition, True, start_time, True) == \
                          (pm.car_voltage_mV < VBATT_PAUSE_CHARGING * 1e3 and \
                          (ssb - start_time) > VOLTAGE_SHUTDOWN_MIN_OFFROAD_TIME_S and \
                            (ssb - start_time) > DELAY_SHUTDOWN_TIME_S)
    assert pm.should_shutdown(ignition, True, start_time, True)

  # The correction for the device's own draw: the whole drop from zero draw, bounded on bad input
  def test_own_draw_correction(self):
    assert own_draw_correction_mV(12100, None) == 0
    assert own_draw_correction_mV(12100, 0) == 0
    assert own_draw_correction_mV(12100, -5.) == 0
    assert own_draw_correction_mV(0, 9.0) == 0                       # the first reading after a boot is 0 V
    assert own_draw_correction_mV(12100, float('nan')) == 0
    assert own_draw_correction_mV(float('nan'), 9.0) == 0
    assert 290 < own_draw_correction_mV(12100, 3.6) < 305            # parked and idle: 0.3 A
    assert 760 < own_draw_correction_mV(11750, 9.0) < 770            # copying: 0.77 A
    assert own_draw_correction_mV(11750, 100.) == MAX_OWN_DRAW_CORRECTION_MV == 1000
    assert own_draw_correction_mV(11750, float('inf')) == 0

  def _parked(self, mocker, voltage, power_draw, seconds=600):
    pm_patch(mocker, "HARDWARE.get_current_power_draw", power_draw)
    pm = PowerMonitoring()
    pm.car_battery_capacity_uWh = CAR_BATTERY_CAPACITY_uWh
    start_time = ssb
    for _ in range(seconds):
      pm.calculate(voltage, False)
    return pm, pm.should_shutdown(False, True, start_time, True)

  # The 2026-12-20 case: the device read 11.49 V while it copied its drives at 8.8 W, the battery was at about 12.3 V
  def test_car_voltage_own_draw_does_not_shut_down(self, mocker):
    pm, shutdown = self._parked(mocker, 11490, 8.8)
    assert not shutdown
    assert pm.car_voltage_instant_mV == 11490                        # the raw reading is kept as it is
    assert 12200 < pm.car_voltage_mV < 12300

  # The lowest idle reading of 2026-12-19 to 12-24: 11.81 V at 3.6 W is a battery at about 12.1 V
  def test_car_voltage_lowest_idle_reading_does_not_shut_down(self, mocker):
    pm, shutdown = self._parked(mocker, 11810, 3.6)
    assert not shutdown
    assert 12100 < pm.car_voltage_mV < 12130

  # An idle reading of 11.65 V is a battery under 12.0 V
  def test_car_voltage_low_at_idle_shuts_down(self, mocker):
    pm, shutdown = self._parked(mocker, 11650, 3.6)
    assert shutdown
    assert 11900 < pm.car_voltage_mV < VBATT_PAUSE_CHARGING * 1e3

  # A battery under 12.0 V shuts the device down under load too
  def test_car_voltage_low_under_load_shuts_down(self, mocker):
    pm, shutdown = self._parked(mocker, 11100, 9.0)
    assert shutdown
    assert 11900 < pm.car_voltage_mV < VBATT_PAUSE_CHARGING * 1e3

  # A wrong power reading moves the filtered voltage by the cap at most
  def test_car_voltage_correction_is_bounded(self, mocker):
    pm, shutdown = self._parked(mocker, 10900, 1e6)
    assert abs(pm.car_voltage_mV - 11900) < 1
    assert shutdown

  # The parked budget is 60 Wh: at the 3.6 W idle draw the device stays on for 16 hours and is off within 17
  def test_parked_budget_lasts_sixteen_hours_at_idle(self, mocker):
    pm_patch(mocker, "HARDWARE.get_current_power_draw", 3.6)
    pm = PowerMonitoring()
    pm.car_battery_capacity_uWh = CAR_BATTERY_CAPACITY_uWh
    start_time = ssb
    pm.calculate(12400, False)
    set_mock_time(start_time + 16 * 3600)
    pm.calculate(12400, False)
    assert not pm.should_shutdown(False, True, start_time, True)
    assert 2e6 < pm.get_car_battery_capacity() < 3e6
    set_mock_time(start_time + 17 * 3600)
    pm.calculate(12400, False)
    assert pm.should_shutdown(False, True, start_time, True)

  # The correction applies with the ignition on too. After a blocked start (ignition on, device still offroad, 11.79 V
  # raw with the engine off) the filter holds the corrected value and the device stays on when the ignition goes off
  def test_blocked_start_does_not_shut_down(self, mocker):
    pm_patch(mocker, "HARDWARE.get_current_power_draw", 5.0)
    pm = PowerMonitoring()
    pm.car_battery_capacity_uWh = CAR_BATTERY_CAPACITY_uWh
    start_time = ssb
    for _ in range(600):
      pm.calculate(11790, True)
    assert 12200 < pm.car_voltage_mV < 12230
    pm.calculate(11790, False)
    assert not pm.should_shutdown(False, True, start_time, True)

  # After a drive the filter starts high: a low battery still shuts the device down once the five minutes have passed
  def test_car_voltage_low_after_a_drive_shuts_down(self, mocker):
    pm_patch(mocker, "HARDWARE.get_current_power_draw", 9.0)
    pm = PowerMonitoring()
    pm.car_battery_capacity_uWh = CAR_BATTERY_CAPACITY_uWh
    for _ in range(600):
      pm.calculate(13400, True)
    assert pm.car_voltage_mV > 14000
    start_time = ssb
    for _ in range(600):                                             # 300 s at the device's 2 Hz
      pm.calculate(11100, False)
    assert pm.car_voltage_mV < VBATT_PAUSE_CHARGING * 1e3
    assert pm.should_shutdown(False, True, start_time, True)

  # A failed power read comes back as 0 W on the device: nothing is added back and the raw reading meets the limit
  def test_power_draw_zero_reading(self, mocker):
    pm, shutdown = self._parked(mocker, 11900, 0)
    assert abs(pm.car_voltage_mV - 11900) < 1
    assert shutdown
    _, shutdown = self._parked(mocker, 12100, 0)
    assert not shutdown

  # A failing power reading leaves the voltage filter running without a correction
  def test_power_draw_read_failure(self, mocker):
    mocker.patch("openpilot.system.hardware.power_monitoring.HARDWARE.get_current_power_draw", side_effect=OSError)
    pm = PowerMonitoring()
    pm.car_battery_capacity_uWh = CAR_BATTERY_CAPACITY_uWh
    start_time = ssb
    for _ in range(600):
      pm.calculate(11900, False)
    assert abs(pm.car_voltage_mV - 11900) < 1                        # the raw reading meets the limit: off sooner
    assert pm.get_power_used() == 0
    assert pm.should_shutdown(False, True, start_time, True)

  # Test to check policy of not stopping charging when DisablePowerDown is set
  def test_disable_power_down(self, mocker):
    POWER_DRAW = 0 # To stop shutting down for other reasons
    TEST_TIME = 100
    self.params.put_bool("DisablePowerDown", True, block=True)
    pm_patch(mocker, "HARDWARE.get_current_power_draw", POWER_DRAW)
    pm = PowerMonitoring()
    pm.car_battery_capacity_uWh = CAR_BATTERY_CAPACITY_uWh
    ignition = False
    for i in range(TEST_TIME):
      pm.calculate(VOLTAGE_BELOW_PAUSE_CHARGING, ignition)
      if i % 10 == 0:
        assert not pm.should_shutdown(ignition, True, ssb, False)
    assert not pm.should_shutdown(ignition, True, ssb, False)

  # Test to check policy of not stopping charging when ignition
  def test_ignition(self, mocker):
    POWER_DRAW = 0 # To stop shutting down for other reasons
    TEST_TIME = 100
    pm_patch(mocker, "HARDWARE.get_current_power_draw", POWER_DRAW)
    pm = PowerMonitoring()
    pm.car_battery_capacity_uWh = CAR_BATTERY_CAPACITY_uWh
    ignition = True
    for i in range(TEST_TIME):
      pm.calculate(VOLTAGE_BELOW_PAUSE_CHARGING, ignition)
      if i % 10 == 0:
        assert not pm.should_shutdown(ignition, True, ssb, False)
    assert not pm.should_shutdown(ignition, True, ssb, False)

  # Test to check policy of not stopping charging when harness is not connected
  def test_harness_connection(self, mocker):
    POWER_DRAW = 0 # To stop shutting down for other reasons
    TEST_TIME = 100
    pm_patch(mocker, "HARDWARE.get_current_power_draw", POWER_DRAW)
    pm = PowerMonitoring()
    pm.car_battery_capacity_uWh = CAR_BATTERY_CAPACITY_uWh

    ignition = False
    for i in range(TEST_TIME):
      pm.calculate(VOLTAGE_BELOW_PAUSE_CHARGING, ignition)
      if i % 10 == 0:
        assert not pm.should_shutdown(ignition, False, ssb, False)
    assert not pm.should_shutdown(ignition, False, ssb, False)

  def test_delay_shutdown_time(self):
    pm = PowerMonitoring()
    pm.car_battery_capacity_uWh = 0
    ignition = False
    in_car = True
    offroad_timestamp = ssb
    started_seen = True
    pm.calculate(VOLTAGE_BELOW_PAUSE_CHARGING, ignition)

    set_mock_time(offroad_timestamp + DELAY_SHUTDOWN_TIME_S - 1)
    assert not pm.should_shutdown(ignition, in_car, offroad_timestamp, started_seen), \
                     f"Should not shutdown before {DELAY_SHUTDOWN_TIME_S} seconds offroad time"
    set_mock_time(offroad_timestamp + DELAY_SHUTDOWN_TIME_S)
    assert pm.should_shutdown(ignition, in_car,
                                       offroad_timestamp,
                                       started_seen), \
                    f"Should shutdown after {DELAY_SHUTDOWN_TIME_S} seconds offroad time"
