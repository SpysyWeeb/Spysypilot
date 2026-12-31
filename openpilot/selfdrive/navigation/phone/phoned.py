#!/usr/bin/env python3
"""The link to Beamline on the driver's phone, see PROTOCOL.md: the route for mapsd and the model, and the phone's own position for the log."""
import select
import time
import traceback

import openpilot.cereal.messaging as messaging
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.navigation.phone.bluetooth import WINDOW_SECONDS, Bluetooth
from openpilot.selfdrive.navigation.phone.receiver import Receiver

ROUTE_RESEND_SECONDS = 10  # a restarted mapsd gets the route within this
STATUS_SECONDS = .5
CONFIRM_SECONDS = 30  # to compare the digits and to confirm on the phone


class RoutePublisher:
  """mapsd dedupes repeats, so a periodic resend is how a restarted mapsd gets the route."""
  def __init__(self, pm):
    self.pm = pm
    self.route: dict | None = None
    self.sent_at = float('-inf')

  def update(self, route: dict | None):
    if route is self.route and time.monotonic() - self.sent_at < ROUTE_RESEND_SECONDS:
      return
    self.route, self.sent_at = route, time.monotonic()
    msg = messaging.new_message('navRoute', valid=True)
    if route is not None:
      msg.navRoute = route
    self.pm.send('navRoute', msg)


class PhoneD:
  def __init__(self, params=None):
    self.params = params if params is not None else Params()
    self.pm = messaging.PubMaster(['navRoute', 'phoneFix', 'phonePairing'])
    self.route = RoutePublisher(self.pm)
    self.receiver = Receiver()
    self.bluetooth = Bluetooth(self.connect)
    self.phone = None  # the connected one
    self.window_asked: float | None = None
    self.window_end: float | None = None
    self.phones_before = 0
    self.status_at = 0.

  def connect(self, phone, sock) -> bool:
    """One phone at a time. The same one again: its last connection broke and nobody noticed yet."""
    if self.receiver.link is not None and phone != self.phone:
      sock.close()
      return False
    self.phone = phone
    self.receiver.connect(sock)
    return True

  def pairing_window(self) -> bool:
    """Open from the button in the settings until a phone is paired, the time is over, the page is closed or the car starts."""
    if not self.params.get_bool("PhonePairing"):
      self.window_asked = self.window_end = None
      return False
    phones, now = len(self.bluetooth.phones), time.monotonic()
    if self.window_asked is None:
      self.window_asked = now
    if self.window_end is None:
      if self.bluetooth.bluez is None:  # it opens when Bluetooth is there: the paired phones are not known before
        if now > self.window_asked + WINDOW_SECONDS:  # but not much later, when nobody may be there any more
          self.params.remove("PhonePairing")
          self.window_asked = None
        return False
      self.window_end, self.phones_before = now + WINDOW_SECONDS, phones
    end = self.window_end
    if self.bluetooth.known_at is not None:
      end = min(end, self.bluetooth.known_at + CONFIRM_SECONDS)
    if now < end and phones <= self.phones_before and self.params.get_bool("IsOffroad"):
      return True
    self.params.remove("PhonePairing")
    self.window_asked = self.window_end = None
    return False

  def update(self):
    link, bus = self.receiver.link, self.bluetooth.bus
    sockets = [connection.sock for connection in (link, bus) if connection is not None]
    select.select(sockets, [link.sock] if link is not None and link.unsent else [], [], .5 if link is None else .1)

    self.bluetooth.update(self.pairing_window())
    if self.params.get_bool("PhoneForget") and self.bluetooth.forget():
      self.params.remove("PhoneForget")
    self.receiver.update()

    self.route.update(self.receiver.route)
    if self.receiver.fix is not None:
      msg = messaging.new_message('phoneFix', valid=True)
      msg.phoneFix = self.receiver.fix
      self.pm.send('phoneFix', msg)
    if time.monotonic() - self.status_at > STATUS_SECONDS:
      self.status_at = time.monotonic()
      msg = messaging.new_message('phonePairing', valid=self.bluetooth.bluez is not None)
      msg.phonePairing = {'open': self.window_end is not None, 'code': self.bluetooth.code, 'phones': len(self.bluetooth.phones),
                          'known': self.bluetooth.known_at is not None}
      self.pm.send('phonePairing', msg)


def main():
  phoned = PhoneD()
  while True:
    try:
      phoned.update()
    except Exception as e:  # its text can have a place
      at = traceback.extract_tb(e.__traceback__)[-1]
      cloudlog.error(f"phoned: {type(e).__name__} at {at.filename}:{at.lineno}")
      time.sleep(1)


if __name__ == "__main__":
  main()
