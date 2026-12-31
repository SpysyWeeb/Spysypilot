import time

from openpilot.selfdrive.modeld.parallax.mapinput import COURSE_ACCURACY_M, COURSE_SPEED

GPS_DELAY_S = .22  # a fix of the comma is published this long after the moment it measures, as in training
MAX_AGE_S = 2.


def latest_gps_source(sm) -> str | None:
  """The service with the position to use, or None. The phone's comes first: the USB 3 of the Chestnut disturbs the GPS of the comma. A weak one of the
  phone counts only while the comma has none."""
  now = time.monotonic()
  sources = [s for s in ('gpsLocation', 'gpsLocationExternal')
             if sm.valid[s] and sm[s].hasFix and 0 <= now - sm.recv_time[s] < MAX_AGE_S]
  own = max(sources, key=lambda s: sm.logMonoTime[s]) if sources else None
  if sm.valid.get('phoneFix') and 0 <= now - sm.recv_time['phoneFix'] < MAX_AGE_S:
    fix = sm['phoneFix']
    if fix.age < MAX_AGE_S and (fix.hasBearing or fix.speed <= COURSE_SPEED) and (fix.horizontalAccuracy <= COURSE_ACCURACY_M or own is None):
      return 'phoneFix'
  return own


def measured_at(sm, source: str) -> float:
  """The monotonic time of the moment that the fix of a source measures"""
  return sm.recv_time[source] - (sm[source].age if source == 'phoneFix' else GPS_DELAY_S)
