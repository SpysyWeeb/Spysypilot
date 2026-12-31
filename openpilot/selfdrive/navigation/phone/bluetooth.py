"""The comma's side of Bluetooth, over the D-Bus interface of BlueZ: the service that a paired phone connects to, and the pairing window."""
import subprocess
import time
from collections import deque

from jeepney import DBusAddress, HeaderFields, MatchRule, MessageFlag, Properties, new_error, new_method_call, new_method_return
from jeepney.io.blocking import open_dbus_connection
from jeepney.wrappers import DBusErrorResponse, unwrap_msg

from openpilot.common.swaglog import cloudlog

SERVICE_UUID = 'c18fc18c-03da-4acc-864a-5fe75c3e3313'
NAME = 'comma'  # Beamline looks for a name that starts with it
WINDOW_SECONDS = 120
RADIO_UNIT = 'starpilot-bluetooth-radio.service'  # of the system in agnos.json
BLUEZ = 'org.bluez'
AGENT_PATH, PROFILE_PATH = '/ai/comma/phone/agent', '/ai/comma/phone/profile'
CHECK_SECONDS = 2
RETRY_SECONDS = 15  # without a radio, or without BlueZ
CALL_SECONDS = 2


class Bluetooth:
  def __init__(self, connect):
    self.connect = connect  # called with the device's D-Bus path and the socket of a paired phone
    self.bus = None
    self.calls: deque = deque()  # from BlueZ to the agent and to the profile
    self.bluez = None  # the unique name of the BlueZ that knows the agent and the profile: another one after a restart
    self.adapter = None
    self.phones: list[str] = []  # the paired ones
    self.window = False  # a new phone can find the comma and pair with it
    self.code = ''  # the 6 digits that the phone shows too
    self.known_at: float | None = None  # when they came, for a phone that is paired already: BlueZ does not tell when that one has confirmed
    self.next_check = 0.
    self.failed = False

  def update(self, window: bool):
    changed, self.window = window != self.window, window
    if not window:
      self.code, self.known_at = '', None
    try:
      if changed or time.monotonic() >= self.next_check:
        self.check()
        self.next_check = time.monotonic() + CHECK_SECONDS
        self.failed = False
      if self.bus is not None:
        self.answer_calls()
    except Exception as e:  # BlueZ is restarted, or the radio is not there
      if not self.failed:
        cloudlog.warning(f"phoned: no Bluetooth: {e.name if isinstance(e, DBusErrorResponse) else type(e).__name__}")
      self.failed = True
      self.close()
      self.next_check = time.monotonic() + RETRY_SECONDS
      # it does nothing when the unit runs already
      subprocess.run(['sudo', 'systemctl', 'start', '--no-block', RADIO_UNIT], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

  def close(self):
    if self.bus is not None:
      self.bus.close()
    self.bus = self.bluez = self.adapter = None
    self.calls.clear()
    self.phones = []
    self.code = ''

  def call(self, path, interface, method, signature=None, body=()):
    return self.send(new_method_call(DBusAddress(path, BLUEZ, interface), method, signature, body))

  def send(self, message):
    assert self.bus is not None
    message.header.flags |= MessageFlag.no_auto_start  # BlueZ is started by the radio unit
    reply = self.bus.send_and_get_reply(message, timeout=CALL_SECONDS)
    unwrap_msg(reply)
    return reply

  def check(self):
    if self.bus is None:
      self.bus = open_dbus_connection('SYSTEM', enable_fds=True)
      self.bus.filter(MatchRule(type='method_call'), queue=self.calls)
    bluez, settings = self.look()
    if bluez != self.bluez:
      self.register()
      self.bluez = bluez
    # the timeouts end the window also when phoned does not run any more
    wanted = {'Powered': ('b', True), 'Alias': ('s', NAME), 'DiscoverableTimeout': ('u', WINDOW_SECONDS), 'PairableTimeout': ('u', WINDOW_SECONDS),
              'Discoverable': ('b', self.window), 'Pairable': ('b', self.window)}
    for name, value in wanted.items():
      if settings.get(name) != value:
        self.send(Properties(DBusAddress(self.adapter, BLUEZ, 'org.bluez.Adapter1')).set(name, *value))

  def look(self):
    """Finds the adapter and the paired phones. (the unique name of BlueZ, the adapter's settings), a LookupError without an adapter"""
    reply = self.call('/', 'org.freedesktop.DBus.ObjectManager', 'GetManagedObjects')
    objects = reply.body[0]
    self.adapter = min((path for path, interfaces in objects.items() if 'org.bluez.Adapter1' in interfaces), default=None)
    if self.adapter is None:
      raise LookupError
    self.phones = [path for path, interfaces in objects.items() if interfaces.get('org.bluez.Device1', {}).get('Paired') == ('b', True)]
    return reply.header.fields[HeaderFields.sender], objects[self.adapter]['org.bluez.Adapter1']

  def register(self):
    self.call('/org/bluez', 'org.bluez.AgentManager1', 'RegisterAgent', 'os', (AGENT_PATH, 'DisplayYesNo'))
    self.call('/org/bluez', 'org.bluez.AgentManager1', 'RequestDefaultAgent', 'o', (AGENT_PATH,))
    self.call('/org/bluez', 'org.bluez.ProfileManager1', 'RegisterProfile', 'osa{sv}', (PROFILE_PATH, SERVICE_UUID, {
      'Name': ('s', 'Beamline'), 'Role': ('s', 'server'), 'Channel': ('q', 0),  # 0: a free one, the phone reads it from the service record
      'RequireAuthentication': ('b', True), 'RequireAuthorization': ('b', False)}))
    cloudlog.warning("phoned: Bluetooth is ready for a phone")

  def forget(self) -> bool:
    """Forgets all paired phones. False when that is not possible now."""
    if self.adapter is None:
      return False
    try:
      self.look()
      for phone in self.phones:
        self.call(self.adapter, 'org.bluez.Adapter1', 'RemoveDevice', 'o', (phone,))
      self.phones = []
      return True
    except Exception:
      return False

  def answer_calls(self):
    assert self.bus is not None
    try:
      while True:
        self.bus.recv_messages(timeout=0)
    except TimeoutError:
      pass
    while self.calls:
      call = self.calls.popleft()
      if call.header.fields.get(HeaderFields.sender) == self.bluez and self.answer(call):
        reply = new_method_return(call)
      else:
        reply = new_error(call, 'org.bluez.Error.Rejected')
      if not call.header.flags & MessageFlag.no_reply_expected:
        self.bus.send(reply)

  def answer(self, call) -> bool:
    """Everything else that BlueZ can ask is refused: other ways to pair, and other services."""
    member = call.header.fields[HeaderFields.member]
    if member == 'RequestConfirmation':  # the user compares the digits and confirms on the phone
      if self.window:
        phone, digits = call.body
        self.code, self.known_at = f'{digits:06d}', time.monotonic() if phone in self.phones else None
      return self.window
    if member == 'NewConnection':
      phone, fd, _ = call.body
      sock = fd.to_socket()
      self.look()
      if phone in self.phones:
        return self.connect(phone, sock)
      sock.close()
      return False
    if member == 'Cancel':
      self.code, self.known_at = '', None
    return member in ('Cancel', 'Release', 'RequestDisconnection')
