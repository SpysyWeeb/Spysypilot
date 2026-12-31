import os
import queue
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from unittest.mock import patch

from jeepney import DBusAddress, HeaderFields, MessageFlag, MessageType, message_bus, new_error, new_method_call, new_method_return
from jeepney.io.blocking import open_dbus_connection

import openpilot.cereal.messaging as messaging
from openpilot.common.params import Params
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.selfdrive.navigation.phone import bluetooth, phoned, tiles
from openpilot.selfdrive.navigation.phone.bluetooth import AGENT_PATH, PROFILE_PATH, SERVICE_UUID, Bluetooth
from openpilot.selfdrive.navigation.phone.phoned import PhoneD
from openpilot.selfdrive.navigation.phone.tests.stand_in import made_up_route
from openpilot.selfdrive.navigation.phone.tests.test_link import HELLO_FRAME, route_frame

BUS = """<busconfig><type>custom</type><listen>unix:path=%s</listen>
<policy context="default"><allow user="*"/><allow own="*"/><allow send_type="*"/><allow receive_type="*"/></policy></busconfig>"""
ADAPTER = '/org/bluez/hci0'
AGENT, PROFILE = (AGENT_PATH, 'org.bluez.Agent1'), (PROFILE_PATH, 'org.bluez.Profile1')


class StandInBluez(threading.Thread):
  """The part of BlueZ that phoned uses. Its adapter was left open, as a crash in the pairing window would leave it."""
  def __init__(self, phones=(), adapter=True):
    super().__init__(daemon=True)
    self.settings = {'Powered': ('b', False), 'Alias': ('s', 'tizi'), 'Discoverable': ('b', True), 'Pairable': ('b', True)}
    self.phones = dict.fromkeys(phones, True)  # path -> it is paired
    self.adapter = adapter
    self.requests: list[tuple] = []
    self.client = ''  # who registered the agent
    self.questions: queue.Queue = queue.Queue()
    self.stop = threading.Event()
    self.bus = open_dbus_connection('SYSTEM', enable_fds=True)
    self.bus.send_and_get_reply(message_bus.RequestName('org.bluez'))
    self.start()

  def ask(self, target, member, signature=None, body=()):
    answer: Future = Future()
    self.questions.put((target, member, signature, body, answer))
    return answer

  def run(self):
    waiting = {}
    while not self.stop.is_set():
      while not self.questions.empty():
        (path, interface), member, signature, body, answer = self.questions.get()
        serial = next(self.bus.outgoing_serial)
        waiting[serial] = answer
        self.bus.send(new_method_call(DBusAddress(path, self.client, interface), member, signature, body), serial=serial)
      try:
        message = self.bus.receive(timeout=.01)
      except TimeoutError:
        continue
      if message.header.message_type == MessageType.method_call:
        self.bus.send(self.reply(message))
      elif (serial := message.header.fields.get(HeaderFields.reply_serial)) in waiting:
        waiting.pop(serial).set_result(message.header.fields.get(HeaderFields.error_name, 'yes'))
    self.bus.close()

  def reply(self, message):
    member, body = message.header.fields[HeaderFields.member], message.body
    assert message.header.flags & MessageFlag.no_auto_start
    if member == 'GetManagedObjects':
      objects = {'/org/bluez': {'org.bluez.AgentManager1': {}}}
      if self.adapter:
        objects[ADAPTER] = {'org.bluez.Adapter1': self.settings}
      objects |= {path: {'org.bluez.Device1': {'Paired': ('b', paired)}} for path, paired in self.phones.items()}
      return new_method_return(message, 'a{oa{sa{sv}}}', (objects,))
    self.requests.append((member, body))
    if member == 'Set':
      if not self.settings['Powered'][1] and body[1] in ('Discoverable', 'Pairable'):
        return new_error(message, 'org.bluez.Error.NotReady')
      self.settings[body[1]] = body[2]
    elif member == 'RegisterAgent':
      self.client = message.header.fields[HeaderFields.sender]
    elif member == 'RemoveDevice':
      del self.phones[body[0]]
    return new_method_return(message)

  def close(self):
    self.stop.set()
    self.join()


@unittest.skipUnless(shutil.which('dbus-daemon'), 'no dbus-daemon')
class BluezCase(unittest.TestCase):
  """A bus of its own: never the one of this computer, and no radio unit is started."""
  def setUp(self):
    home = self.enterContext(tempfile.TemporaryDirectory())
    address = os.path.join(home, 'bus')
    with open(os.path.join(home, 'bus.conf'), 'w') as f:
      f.write(BUS % address)
    daemon = subprocess.Popen(['dbus-daemon', f'--config-file={f.name}', '--nofork', '--print-address'], stdout=subprocess.PIPE)
    self.addCleanup(daemon.wait)
    self.addCleanup(daemon.terminate)
    assert daemon.stdout is not None
    daemon.stdout.readline()
    daemon.stdout.close()
    self.enterContext(patch.dict(os.environ, DBUS_SYSTEM_BUS_ADDRESS=f'unix:path={address}'))
    self.radio = self.enterContext(patch.object(bluetooth.subprocess, 'run'))
    self.enterContext(patch.object(tiles.Paths, 'comma_home', return_value=home))
    self.enterContext(patch.object(tiles, 'PC', True))

  def bluez(self, *args, **kwargs):
    bluez = StandInBluez(*args, **kwargs)
    self.addCleanup(bluez.close)
    return bluez


class TestBluetooth(BluezCase):
  def setUp(self):
    super().setUp()
    self.connected: list[tuple] = []
    self.window = False
    self.bluetooth = Bluetooth(lambda phone, sock: self.connected.append((phone, sock)) or True)
    self.addCleanup(self.bluetooth.close)

  def answer(self, question):
    give_up = time.monotonic() + 5
    while not question.done():
      self.assertLess(time.monotonic(), give_up)
      self.bluetooth.update(self.window)
    return question.result()

  def test_service(self):
    bluez = self.bluez()
    self.bluetooth.update(False)
    self.assertEqual({name: value for name, (_, value) in bluez.settings.items()},
                     {'Powered': True, 'Alias': 'comma', 'Discoverable': False, 'Pairable': False, 'DiscoverableTimeout': 120, 'PairableTimeout': 120})
    requests = dict(bluez.requests)
    self.assertEqual(requests['RegisterAgent'], (AGENT_PATH, 'DisplayYesNo'))
    path, uuid, options = requests['RegisterProfile']
    self.assertEqual((path, uuid), (PROFILE_PATH, SERVICE_UUID))
    self.assertEqual((options['RequireAuthentication'], options['Role']), (('b', True), ('s', 'server')))
    count = len(bluez.requests)
    self.bluetooth.next_check = 0.
    self.bluetooth.update(False)
    self.assertEqual(len(bluez.requests), count)  # nothing to do again
    self.radio.assert_not_called()

  def test_pairing_window(self):
    bluez, phone = self.bluez(), ADAPTER + '/dev_1'
    self.bluetooth.update(False)
    confirm = (AGENT, 'RequestConfirmation', 'ou', (phone, 4711))
    rejected = 'org.bluez.Error.Rejected'
    self.assertEqual(self.answer(bluez.ask(*confirm)), rejected)
    self.assertEqual(self.bluetooth.code, '')

    self.window = True
    self.bluetooth.update(True)
    self.assertEqual((bluez.settings['Discoverable'], bluez.settings['Pairable']), (('b', True), ('b', True)))
    self.assertEqual(self.answer(bluez.ask(*confirm)), 'yes')
    self.assertEqual(self.bluetooth.code, '004711')
    # ways to pair without the same digits on both screens, and services that are not ours
    for member, signature, body in (('RequestPinCode', 'o', (phone,)), ('RequestPasskey', 'o', (phone,)), ('RequestAuthorization', 'o', (phone,)),
                                    ('AuthorizeService', 'os', (phone, '0000110a-0000-1000-8000-00805f9b34fb'))):
      self.assertEqual(self.answer(bluez.ask(AGENT, member, signature, body)), rejected, member)
    self.assertEqual(self.answer(bluez.ask(AGENT, 'Cancel')), 'yes')
    self.assertEqual(self.bluetooth.code, '')
    self.answer(bluez.ask(*confirm))

    self.window = False
    self.bluetooth.update(False)
    self.assertEqual((bluez.settings['Discoverable'], bluez.settings['Pairable'], self.bluetooth.code), (('b', False), ('b', False), ''))
    self.assertEqual(self.answer(bluez.ask(*confirm)), rejected)

  def test_only_paired_phones_connect(self):
    known, unknown = ADAPTER + '/dev_1', ADAPTER + '/dev_2'
    bluez = self.bluez([known])
    bluez.phones[unknown] = False
    self.bluetooth.update(False)
    for phone, answer in ((known, 'yes'), (unknown, 'org.bluez.Error.Rejected')):
      ours, theirs = socket.socketpair()
      with ours, theirs:
        self.assertEqual(self.answer(bluez.ask(PROFILE, 'NewConnection', 'oha{sv}', (phone, ours, {}))), answer)
        ours.close()
        if answer != 'yes':
          self.assertEqual(theirs.recv(1), b'')  # closed
    (phone, sock), = self.connected
    sock.close()
    self.assertEqual(phone, known)

  def test_only_bluez_is_answered(self):
    bluez = self.bluez()
    self.bluetooth.update(True)
    somebody = StandInBluez.__new__(StandInBluez)  # another program on the bus
    with patch.object(message_bus, 'RequestName', return_value=message_bus.GetId()):
      somebody.__init__()
    self.addCleanup(somebody.close)
    somebody.client, self.window = bluez.client, True
    self.assertEqual(self.answer(somebody.ask(AGENT, 'RequestConfirmation', 'ou', (ADAPTER + '/dev_1', 4711))), 'org.bluez.Error.Rejected')

  def test_restart_and_no_adapter(self):
    self.bluetooth.update(False)  # no BlueZ at all
    self.assertEqual(self.radio.call_args.args[0][-1], 'starpilot-bluetooth-radio.service')
    for _ in range(100):
      self.bluetooth.update(False)
    self.radio.assert_called_once()  # no busy loop
    for adapter in (False, True, True):
      bluez = self.bluez(adapter=adapter)
      calls = self.radio.call_count
      self.bluetooth.next_check = 0.
      self.bluetooth.update(False)
      self.assertEqual(self.radio.call_count, calls + (not adapter))
      self.assertEqual('RegisterProfile' in dict(bluez.requests), adapter)
      self.assertEqual(self.bluetooth.bluez is not None, adapter)
      bluez.close()
    self.bluetooth.next_check = 0.
    self.bluetooth.update(False)
    self.assertIsNone(self.bluetooth.bluez)

  def test_forget(self):
    bluez = self.bluez([ADAPTER + '/dev_1', ADAPTER + '/dev_2'])
    self.assertFalse(self.bluetooth.forget())  # not yet
    self.bluetooth.update(False)
    self.assertEqual(len(self.bluetooth.phones), 2)
    self.assertTrue(self.bluetooth.forget())
    self.assertEqual((bluez.phones, self.bluetooth.phones), ({}, []))


class TestPhoneD(BluezCase):
  def setUp(self):
    super().setUp()
    self.enterContext(OpenpilotPrefix())
    self.enterContext(patch.object(phoned.select, 'select'))  # no waiting
    self.params = Params()
    self.params.put_bool("IsOffroad", True, block=True)
    self.phone = ADAPTER + '/dev_1'
    self.stand_in = self.bluez([self.phone])
    self.phoned = PhoneD()
    self.sm = messaging.SubMaster(['navRoute', 'phoneFix', 'phonePairing'])
    self.addCleanup(self.phoned.bluetooth.close)
    self.addCleanup(self.phoned.receiver.disconnect)

  def open_window(self):
    self.phoned.update()  # Bluetooth is there
    self.params.put_bool("PhonePairing", True, block=True)
    self.phoned.status_at = 0.
    self.phoned.update()
    self.assertTrue(self.phoned.bluetooth.window)
    self.assertEqual(self.stand_in.settings['Discoverable'], ('b', True))

  def assert_closed(self):
    self.phoned.update()
    self.assertFalse(self.phoned.bluetooth.window or self.params.get_bool("PhonePairing"))
    self.assertEqual(self.stand_in.settings['Discoverable'], ('b', False))

  def test_window_ends(self):
    self.phoned.update()
    self.assertFalse(self.phoned.bluetooth.window)

    self.open_window()
    self.phoned.window_end = time.monotonic()  # 2 minutes later
    self.assert_closed()

    self.open_window()
    self.params.put_bool("IsOffroad", False, block=True)  # the car starts
    self.assert_closed()
    self.params.put_bool("PhonePairing", True, block=True)
    self.assert_closed()  # and it does not open while it is on
    self.params.put_bool("IsOffroad", True, block=True)

    self.open_window()
    self.params.remove("PhonePairing")  # the page is closed
    self.assert_closed()

    self.open_window()
    self.stand_in.phones[ADAPTER + '/dev_2'] = True  # a new phone is paired
    self.phoned.bluetooth.next_check = 0.
    self.phoned.update()
    self.assert_closed()
    self.assertEqual(len(self.phoned.bluetooth.phones), 2)

  def test_window_waits_for_bluetooth(self):
    """The phone that was paired before is not taken for a new one, and the 2 minutes are not over before a phone can find the comma."""
    self.stand_in.close()
    self.params.put_bool("PhonePairing", True, block=True)
    self.phoned.update()
    self.sm.update(0)
    self.assertFalse(self.sm['phonePairing'].open or self.sm.valid['phonePairing'])

    self.stand_in = self.bluez([self.phone])
    self.phoned.bluetooth.next_check = 0.
    self.phoned.update()
    for _ in range(2):
      self.phoned.status_at = self.phoned.bluetooth.next_check = 0.
      self.phoned.update()
      self.sm.update(0)
      self.assertTrue(self.phoned.bluetooth.window and self.sm['phonePairing'].open)
      self.assertEqual(self.sm['phonePairing'].phones, 1)

  def test_window_does_not_open_much_later(self):
    """Bluetooth comes back when nobody is at the screen any more."""
    self.stand_in.close()
    self.params.put_bool("PhonePairing", True, block=True)
    self.phoned.update()
    self.assertTrue(self.params.get_bool("PhonePairing"))
    assert self.phoned.window_asked is not None
    self.phoned.window_asked -= phoned.WINDOW_SECONDS + 1
    self.phoned.update()
    self.assertFalse(self.params.get_bool("PhonePairing"))
    self.stand_in = self.bluez([self.phone])
    self.phoned.bluetooth.next_check = 0.
    for _ in range(2):
      self.phoned.update()
    self.assertIsNotNone(self.phoned.bluetooth.bluez)
    self.assertFalse(self.phoned.bluetooth.window)

  def test_a_phone_that_was_paired_before(self):
    """It lost the comma and pairs again: BlueZ has it as paired all the time, so nothing tells when it has confirmed."""
    self.open_window()
    for phone, known in ((self.phone, True), (ADAPTER + '/dev_2', False), (self.phone, True)):
      question = self.stand_in.ask(AGENT, 'RequestConfirmation', 'ou', (phone, 4711))
      give_up = time.monotonic() + 5
      while not question.done():
        self.assertLess(time.monotonic(), give_up)
        self.phoned.update()
      self.assertEqual(question.result(), 'yes')
      self.phoned.status_at = 0.
      self.phoned.update()
      self.sm.update(0)
      status = self.sm['phonePairing']
      self.assertEqual((status.open, status.code, status.known), (True, '004711', known))
    assert self.phoned.window_end is not None and self.phoned.bluetooth.known_at is not None
    self.assertGreater(self.phoned.window_end, time.monotonic() + phoned.CONFIRM_SECONDS)  # there is time for another try
    self.phoned.bluetooth.known_at -= phoned.CONFIRM_SECONDS
    self.assert_closed()
    self.open_window()  # with its full time again

  def test_status_and_forget(self):
    self.open_window()
    self.sm.update(0)
    self.assertTrue(self.sm.valid['phonePairing'] and self.sm['phonePairing'].open)
    self.assertEqual(self.sm['phonePairing'].phones, 1)
    self.params.put_bool("PhoneForget", True, block=True)
    self.phoned.update()
    self.assertFalse(self.params.get_bool("PhoneForget") or self.stand_in.phones)

  def test_one_phone_with_a_route(self):
    self.phoned.update()
    theirs, ours = socket.socketpair()
    self.addCleanup(theirs.close)
    self.assertTrue(self.phoned.connect(self.phone, ours))
    theirs.sendall(HELLO_FRAME + route_frame(made_up_route()))
    self.phoned.update()
    self.sm.update(0)
    self.assertEqual(len(self.sm['navRoute'].coordinates), len(made_up_route()['points']))

    other = socket.socketpair()
    self.assertFalse(self.phoned.connect(ADAPTER + '/dev_2', other[0]))
    self.assertEqual(other[1].recv(1), b'')
    other[1].close()
    self.assertIsNotNone(self.phoned.receiver.route)
    # the same phone again: the connection before is dead
    again = socket.socketpair()
    self.addCleanup(again[1].close)
    self.assertTrue(self.phoned.connect(self.phone, again[0]))


if __name__ == '__main__':
  unittest.main()
