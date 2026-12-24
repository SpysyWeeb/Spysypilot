import math
import time
import threading

from openpilot.common.params import Params
from openpilot.common.hardware import HARDWARE
from openpilot.common.swaglog import cloudlog

CAR_VOLTAGE_LOW_PASS_K = 0.011 # LPF gain for 45s tau (dt/tau / (dt/tau + 1))

# While driving, a battery charges completely in about 30-60 minutes
# Spysypilot: 60 Wh, twice upstream's 30 Wh (owner's call 2026-12-24), up to about 16 hours parked and idle at 3.6 W.
# The charging rate is upstream's, so a full refill takes 80 minutes of driving
CAR_BATTERY_CAPACITY_uWh = 60e6
CAR_CHARGING_RATE_W = 45

# Spysypilot: 12.0 V on the reading plus the device's own drop (upstream: 11.8 V on the raw reading), see below
VBATT_PAUSE_CHARGING = 12.0           # Lower limit on the LPF car battery voltage
MAX_TIME_OFFROAD_S = 30*3600
MIN_ON_TIME_S = 3600
DELAY_SHUTDOWN_TIME_S = 300 # Wait at least DELAY_SHUTDOWN_TIME_S seconds after offroad_time to shutdown.
VOLTAGE_SHUTDOWN_MIN_OFFROAD_TIME_S = 60

# The panda reads the car's voltage at the end of the harness, and on the owner's Palisade that reading falls by about
# 1 V for each amp the device itself draws (fits over parked stretches 2026-12-19 to 12-24: 0.85 to 1.3 V/A; idle is
# 0.3 A, a copy of the drives over Wi-Fi 0.8 A). Against upstream's 11.8 V limit on the raw reading the device often
# shut down within minutes of parking when it was busy, and the idle reading rested 0.01-0.6 V above the limit. Add the
# whole drop back, so that VBATT_PAUSE_CHARGING is a limit on the car's voltage before the device's own drop: a raw
# reading of 11.7 V at idle and 11.2 V at 9 W. If the real resistance is the lowest one fitted, the device still shuts
# down before that voltage falls under 11.85 V; a higher one only shuts it down sooner under load. Measure again if
# the wiring to the device changes.
SUPPLY_RESISTANCE_OHM = 1.0
MAX_OWN_DRAW_CORRECTION_MV = 1000     # bounds the effect of a wrong power reading; 12 W parked reaches it


def own_draw_correction_mV(voltage_mV: float, power_W: float | None) -> float:
  if power_W is None or not math.isfinite(power_W) or not math.isfinite(voltage_mV) or voltage_mV <= 0:
    return 0.
  current_A = power_W / (voltage_mV / 1e3)
  return min(max(current_A, 0.) * SUPPLY_RESISTANCE_OHM * 1e3, MAX_OWN_DRAW_CORRECTION_MV)


class PowerMonitoring:
  def __init__(self):
    self.params = Params()
    self.last_measurement_time = None           # Used for integration delta
    self.last_save_time = 0                     # Used for saving current value in a param
    self.power_used_uWh = 0                     # Integrated power usage in uWh since going into offroad
    self.next_pulsed_measurement_time = None
    self.car_voltage_mV = 12e3                  # Low-passed version of peripheralState voltage
    self.car_voltage_instant_mV = 12e3          # Last value of peripheralState voltage
    self.integration_lock = threading.Lock()

    car_battery_capacity_uWh = self.params.get("CarBatteryCapacity") or 0

    # Reset capacity if it's low
    self.car_battery_capacity_uWh = max((CAR_BATTERY_CAPACITY_uWh / 10), car_battery_capacity_uWh)

  # Calculation tick
  def calculate(self, voltage: float | None, ignition: bool):
    try:
      now = time.monotonic()

      # If peripheralState is None, we're probably not in a car, so we don't care
      if voltage is None:
        with self.integration_lock:
          self.last_measurement_time = None
          self.next_pulsed_measurement_time = None
          self.power_used_uWh = 0
        return

      # The device's own draw pulls the reading down: read the draw to correct for it, with the ignition on too, so
      # that the filter holds the same quantity when the device parks without having gone onroad (a blocked start).
      # A failed read comes back as 0 W: nothing is added and the raw reading meets the limit
      current_power = None
      try:
        current_power = HARDWARE.get_current_power_draw()
      except Exception:
        cloudlog.exception("Power draw read failed")

      # Low-pass battery voltage
      self.car_voltage_instant_mV = voltage
      corrected_voltage = voltage + own_draw_correction_mV(voltage, current_power)
      self.car_voltage_mV = ((corrected_voltage * CAR_VOLTAGE_LOW_PASS_K) + (self.car_voltage_mV * (1 - CAR_VOLTAGE_LOW_PASS_K)))

      # Cap the car battery power and save it in a param every 10-ish seconds
      self.car_battery_capacity_uWh = max(self.car_battery_capacity_uWh, 0)
      self.car_battery_capacity_uWh = min(self.car_battery_capacity_uWh, CAR_BATTERY_CAPACITY_uWh)
      if now - self.last_save_time >= 10:
        self.params.put("CarBatteryCapacity", int(self.car_battery_capacity_uWh))
        self.last_save_time = now

      # First measurement, set integration time
      with self.integration_lock:
        if self.last_measurement_time is None:
          self.last_measurement_time = now
          return

      if ignition:
        # If there is ignition, we integrate the charging rate of the car
        with self.integration_lock:
          self.power_used_uWh = 0
          integration_time_h = (now - self.last_measurement_time) / 3600
          if integration_time_h < 0:
            raise ValueError(f"Negative integration time: {integration_time_h}h")
          self.car_battery_capacity_uWh += (CAR_CHARGING_RATE_W * 1e6 * integration_time_h)
          self.last_measurement_time = now
      elif current_power is not None:
        # Do the integration
        self._perform_integration(now, current_power)
    except Exception:
      cloudlog.exception("Power monitoring calculation failed")

  def _perform_integration(self, t: float, current_power: float) -> None:
    with self.integration_lock:
      try:
        if self.last_measurement_time:
          integration_time_h = (t - self.last_measurement_time) / 3600
          power_used = (current_power * 1000000) * integration_time_h
          if power_used < 0:
            raise ValueError(f"Negative power used! Integration time: {integration_time_h} h Current Power: {power_used} uWh")
          self.power_used_uWh += power_used
          self.car_battery_capacity_uWh -= power_used
          self.last_measurement_time = t
      except Exception:
        cloudlog.exception("Integration failed")

  # Get the power usage
  def get_power_used(self) -> int:
    return int(self.power_used_uWh)

  def get_car_battery_capacity(self) -> int:
    return int(self.car_battery_capacity_uWh)

  # See if we need to shutdown
  def should_shutdown(self, ignition: bool, in_car: bool, offroad_timestamp: float | None, started_seen: bool):
    if offroad_timestamp is None:
      return False

    now = time.monotonic()
    should_shutdown = False
    offroad_time = (now - offroad_timestamp)
    low_voltage_shutdown = (self.car_voltage_mV < (VBATT_PAUSE_CHARGING * 1e3) and
                            offroad_time > VOLTAGE_SHUTDOWN_MIN_OFFROAD_TIME_S)
    should_shutdown |= offroad_time > MAX_TIME_OFFROAD_S
    should_shutdown |= low_voltage_shutdown
    should_shutdown |= (self.car_battery_capacity_uWh <= 0)
    should_shutdown &= not ignition
    should_shutdown &= (not self.params.get_bool("DisablePowerDown"))
    should_shutdown &= in_car
    should_shutdown &= offroad_time > DELAY_SHUTDOWN_TIME_S
    should_shutdown |= self.params.get_bool("ForcePowerDown")
    should_shutdown &= started_seen or (now > MIN_ON_TIME_S)
    return should_shutdown
