import errno
import gzip
import json
import os
import socket
import struct
import tempfile
import threading
import time
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import openpilot.cereal.messaging as messaging
from openpilot.common.prefix import OpenpilotPrefix
from openpilot.selfdrive.modeld.parallax import mapinput, navinput
from openpilot.selfdrive.navigation.phone import link, receiver, tiles
from openpilot.selfdrive.navigation.phone.link import HELLO, ROUTE, ROUTE_OK, STATE, TILE, TILES_WANTED, frame, frames, json_frame, unpack
from openpilot.selfdrive.navigation.phone.phoned import RoutePublisher
from openpilot.selfdrive.navigation.phone.receiver import MANEUVERS, Receiver, nav_route
from openpilot.selfdrive.navigation.phone.tests.stand_in import made_up_route, roads_of
from openpilot.selfdrive.navigation.phone.tiles import PhoneTiles, TileStore, tiles_path
from openpilot.selfdrive.navigation.tiles import ArchiveChanged, NoNetwork

VECTORS = json.loads((Path(__file__).parent / 'comma-link-vectors.json').read_text())
FRAMES = {entry['name']: entry for entry in VECTORS['frames']}
HELLO_FRAME = bytes.fromhex(FRAMES['hello of the phone']['hex'])


def route_frame(route):
  return frame(ROUTE, zlib.compress(json.dumps(route).encode()))


def tile(x, y, roads=b'', status=0):
  return frame(TILE, struct.pack('>IIB', x, y, status) + (gzip.compress(roads) if status == 0 else b''))


class PhoneCase(unittest.TestCase):
  """The receiver on one end of a socket, and what a phone sends on the other."""
  def setUp(self):
    home = self.enterContext(tempfile.TemporaryDirectory())
    self.enterContext(patch.object(tiles.Paths, 'comma_home', return_value=home))
    self.enterContext(patch.object(tiles, 'PC', True))  # also on a device: never its own files
    self.receiver = Receiver()
    self.phone = self.connect()

  def connect(self):
    phone, ours = socket.socketpair()
    phone.setblocking(False)
    self.addCleanup(phone.close)
    self.receiver.connect(ours)
    self.addCleanup(self.receiver.disconnect)
    return phone

  def made_up_clock(self):
    clock = self.enterContext(patch.object(receiver, 'time'))
    self.enterContext(patch.object(link, 'time', clock))
    clock.monotonic.return_value = time.monotonic()
    return clock.monotonic

  def send(self, *data):
    for part in data:
      self.phone.sendall(part)
    self.receiver.update()

  def answers(self):
    try:
      received = bytearray(self.phone.recv(1 << 20))
    except BlockingIOError:
      return []
    return [(kind, json.loads(payload)) for kind, payload in frames(received)]


class TestVectors(PhoneCase):
  def test_frames(self):
    for entry in VECTORS['frames']:
      with self.subTest(entry['name']):
        data = bytes.fromhex(entry['hex'])
        received = bytearray(data[:-1])
        self.assertEqual(list(frames(received)), [])  # not complete
        received += data[-1:]
        (kind, payload), = frames(received)
        self.assertEqual((kind, bytes(received)), (entry['type'], b''))
        if kind == ROUTE:
          self.assertEqual(json.loads(unpack(payload, link.ZLIB)), entry['json'])
        elif kind == TILE:
          self.assertEqual(struct.unpack_from('>IIB', payload), (entry['x'], entry['y'], entry['status']))
          self.assertEqual(unpack(payload[9:], link.GZIP).hex() if entry['status'] == 0 else '', entry['roads_hex'])
        else:
          self.assertEqual(json.loads(payload), entry['json'])
          self.assertEqual(json_frame(kind, entry['json']), data)

  def test_bad_streams(self):
    for entry in VECTORS['bad_streams']:
      with self.subTest(entry['name']):
        self.phone = self.connect()
        self.send(bytes.fromhex(entry['hex']))
        self.assertIsNone(self.receiver.link)
        self.assertIsNone(self.receiver.route)
        if entry['name'] == 'other version':
          self.assertEqual(self.answers(), [(HELLO, {'v': 1, 'app': 'comma'})])  # the phone can say why there is no link

  def test_roads_of_the_stand_in(self):
    for entry in VECTORS['roads_of_a_tile']:
      with self.subTest(entry['name']):
        made = b''.join(roads_of(bytes.fromhex(data)) for data in entry.get('tiles_hex', [entry.get('tile_hex')]))
        self.assertEqual(made.hex(), entry['roads_hex'])


class TestManeuvers(unittest.TestCase):
  def test_table(self):
    """What the model's map makes of every Valhalla type, over the words of navRoute"""
    expected = {4: ('arrive', 0), 5: ('arrive', 0), 6: ('arrive', 0), 9: ('slight', 1), 10: ('turn', 1), 11: ('turn', 1), 12: ('uturn', 1), 13: ('uturn', -1),
                14: ('turn', -1), 15: ('turn', -1), 16: ('slight', -1), 17: ('ramp', 0), 18: ('ramp', 1), 19: ('ramp', -1), 20: ('exit', 1), 21: ('exit', -1),
                23: ('keep', 1), 24: ('keep', -1), 25: ('merge', 0), 26: ('roundabout', 0), 37: ('merge', 1), 38: ('merge', -1)}
    for kind in range(44):
      with self.subTest(kind):
        for module in (mapinput, navinput):  # of the newer and of the older heads
          self.assertEqual(module.mapbox_kind(*MANEUVERS[kind]) if kind in MANEUVERS else None, expected.get(kind))


class TestReceiver(PhoneCase):
  def test_route(self):
    self.send(HELLO_FRAME)
    self.assertEqual(self.answers(), [(HELLO, {'v': 1, 'app': 'comma'})])
    self.assertIsNone(self.receiver.route)
    data = bytes.fromhex(FRAMES['route']['hex'])
    self.send(data[:20])
    self.assertIsNone(self.receiver.route)
    self.send(data[20:], bytes.fromhex(FRAMES['state with a position']['hex']))
    self.assertEqual(self.answers(), [(ROUTE_OK, {'id': 7})])
    route = self.receiver.route
    assert route is not None
    self.assertEqual(route['coordinates'][0], {'longitude': -79.998112, 'latitude': 40.441703})
    self.assertEqual([(m['index'], m['type'], m['modifier']) for m in route['maneuvers']], [(1, 'turn', 'right'), (3, 'arrive', '')])
    self.assertEqual(route['speedLimits'], [40, 0, 56, 0])  # one for every point, as mapsd wants them
    self.assertEqual(self.receiver.fix, {'longitude': -79.998112, 'latitude': 40.441703, 'speed': 13.4, 'bearingDeg': 90.5, 'hasBearing': True,
                                         'horizontalAccuracy': 4.8, 'age': .12})
    self.send(frame(99, b'something new'))  # skipped
    self.assertIsNotNone(self.receiver.link)
    self.assertIsNone(self.receiver.fix)  # each one is logged once

  def test_which_route(self):
    old, new = made_up_route(7), made_up_route(8, steps=3)
    self.send(HELLO_FRAME, route_frame(old), json_frame(STATE, {'route': 7, 'fix': None}))
    self.assertEqual(self.receiver.route, nav_route(old))
    self.send(json_frame(STATE, {'route': 8, 'fix': None}))  # not here yet: none
    self.assertIsNone(self.receiver.route)
    self.send(route_frame(new))
    self.assertEqual(self.receiver.route, nav_route(new))
    self.send(json_frame(STATE, {'route': 7, 'fix': None}))  # sent just before the new route was used
    self.assertIsNone(self.receiver.route)
    self.send(json_frame(STATE, {'route': 8, 'fix': None}))
    self.assertEqual(self.receiver.route, nav_route(new))
    self.send(json_frame(STATE, {'route': None, 'fix': None}))  # the trip is over
    self.assertIsNone(self.receiver.route)
    self.send(json_frame(STATE, {'route': 8, 'fix': None}))  # forgotten
    self.assertIsNone(self.receiver.route)

  def test_silence(self):
    clock = self.made_up_clock()
    start = clock.return_value
    self.send(HELLO_FRAME, route_frame(made_up_route()))
    clock.return_value = start + 9.9
    self.receiver.update()
    self.assertIsNotNone(self.receiver.route)
    self.phone.close()  # the phone is out of reach
    self.receiver.update()
    self.assertIsNone(self.receiver.link)
    self.assertIsNotNone(self.receiver.route)  # it can be back at once
    clock.return_value = start + 10.1
    self.receiver.update()
    self.assertIsNone(self.receiver.route)
    # a connection without a word ends too, so that another one can come
    self.phone = self.connect()
    clock.return_value = start + 20.2
    self.receiver.update()
    self.assertIsNone(self.receiver.link)

  def test_connections_without_a_word(self):
    """They do not keep the route: only a frame is a sign of the phone that guides it."""
    clock = self.made_up_clock()
    start = clock.return_value
    self.send(HELLO_FRAME, route_frame(made_up_route()))
    for seconds, there in ((9, True), (18, False)):
      clock.return_value = start + seconds
      self.phone = self.connect()
      self.receiver.update()
      self.assertEqual(self.receiver.route is not None, there)
      self.assertIsNotNone(self.receiver.link)  # this one has its own 10 s

  def test_a_slow_tile_costs_the_route_only_for_a_moment(self):
    """The phone sends a route once, so the comma has to know it again when the phone still guides it."""
    clock = self.made_up_clock()
    self.send(HELLO_FRAME, route_frame(made_up_route()))
    route, data = self.receiver.route, tile(1, 2, os.urandom(1000))
    for k, there in ((0, True), (300, False), (600, False)):
      clock.return_value += 6
      self.send(data[k:k + 300])
      self.assertEqual(self.receiver.route is not None, there)
    self.send(data[900:], json_frame(STATE, {'route': 7, 'fix': None}))
    self.assertIs(self.receiver.route, route)
    self.assertIsNotNone(route)

  def test_a_route_that_arrives_slowly(self):
    """A very long one over a weak connection: the bytes that come are a sign of life, though no frame is whole."""
    clock = self.made_up_clock()
    self.send(HELLO_FRAME)
    data = route_frame(made_up_route())
    for part in (data[:50], data[50:100], data[100:]):
      clock.return_value += 9
      self.send(part)
    self.assertIsNotNone(self.receiver.route)

  def test_no_route_after_an_unreadable_one(self):
    """The phone guides another route now, so the one before is wrong."""
    self.send(HELLO_FRAME, route_frame(made_up_route(7)))
    self.assertIsNotNone(self.receiver.route)
    self.send(route_frame({**made_up_route(8), 'limits': [40]}))
    self.assertIsNone(self.receiver.link)
    self.assertIsNone(self.receiver.route)

  def test_the_phone_sees_the_end(self):
    """BlueZ keeps a copy of the socket that it gave to phoned, and closes it only when the connection ends."""
    assert self.receiver.link is not None
    copy = self.receiver.link.sock.dup()
    self.addCleanup(copy.close)
    self.send(frame(STATE, b'{}'))  # before the first HELLO
    self.assertIsNone(self.receiver.link)
    self.assertEqual(self.phone.recv(1), b'')

  def test_unreadable(self):
    good = made_up_route()
    for name, data in {
      'not packed': frame(ROUTE, b'abc'),
      'cut off': frame(ROUTE, zlib.compress(json.dumps(good).encode())[:-5]),
      'one point': route_frame({**good, 'points': good['points'][:1], 'limits': []}),
      'not on earth': route_frame({**good, 'points': [[-79998112, 91000000]] * len(good['points'])}),
      'limits of another route': route_frame({**good, 'limits': [40]}),
      'a turn behind the end': route_frame({**good, 'turns': [[len(good['points']), 10]]}),
      'state without a route': json_frame(STATE, {'fix': None}),
      'a position without a place': json_frame(STATE, {'route': 7, 'fix': {'speed': 0}}),
      'tile of another kind': tile(1, 2, status=2),
      'tile not packed': frame(TILE, struct.pack('>IIB', 1, 2, 0) + b'abc'),
      'tile without a place': frame(TILE, b'abc'),
    }.items():
      with self.subTest(name):
        self.phone = self.connect()
        with patch.object(receiver.cloudlog, 'warning') as warning:
          self.send(HELLO_FRAME, data)
        self.assertIsNone(self.receiver.link)
        self.assertIsNone(self.receiver.route)
        self.assertRegex(warning.call_args.args[0], r'^phoned: the connection ended: a payload cannot be read \(\w+\)$')  # nothing of what came

  def test_too_much(self):
    with patch.object(link, 'MAX_UNPACKED', 100):
      self.send(HELLO_FRAME, tile(1, 2, bytes(1000)))
    self.assertIsNone(self.receiver.link)

  def test_a_slow_phone(self):
    """What the phone does not take now is kept, and nothing waits for it."""
    self.send(HELLO_FRAME)
    self.answers()
    ours = self.receiver.link
    assert ours is not None
    ours.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4096)
    wanted = [[x, 6172] for x in range(1000)]
    for _ in range(20):
      ours.send(json_frame(TILES_WANTED, {'tiles': wanted}))
    self.assertTrue(ours.unsent)
    received, answers = bytearray(), []
    while len(answers) < 20:
      self.receiver.update()
      received += self.phone.recv(1 << 20)
      answers += frames(received)
    self.assertEqual([json.loads(payload)['tiles'] for _, payload in answers], [wanted] * 20)


class TestTiles(PhoneCase):
  ZOOM = 14

  def test_from_phone_to_map(self):
    with self.assertRaisesRegex(NoNetwork, 'no phone'):
      PhoneTiles()
    self.send(HELLO_FRAME)
    self.answers()
    archive = PhoneTiles()
    self.assertEqual((archive.min_zoom, archive.max_zoom), (14, 14))
    with self.assertRaisesRegex(NoNetwork, r'^a map tile is not there$'):  # no place in it
      archive.get(14, 1, 2)
    loading = threading.Thread(target=archive.prefetch, args=({(14, 1, 2), (14, 3, 4), (14, 5, 6)},))
    loading.start()
    while not (wanted := self.answers()):
      self.receiver.update()
    self.assertEqual(wanted, [(TILES_WANTED, {'tiles': [[1, 2], [3, 4], [5, 6]]})])
    self.receiver.update()
    self.assertEqual(self.answers(), [])  # asked once
    self.send(tile(1, 2, b'roads'), tile(3, 4))
    self.assertTrue(loading.is_alive())
    self.send(tile(5, 6, status=1))
    loading.join(5)
    self.assertFalse(loading.is_alive())
    self.assertEqual([archive.get(14, *place) for place in ((1, 2), (3, 4), (5, 6))], [b'roads', b'', None])

    # a tile that a power cut emptied is asked for again; the phone gets only what is missing
    (tiles_path() / archive.maps / '1-2').write_bytes(b'')
    loading = threading.Thread(target=archive.prefetch, args=({(14, 1, 2), (14, 3, 4)},))
    loading.start()
    while not (wanted := self.answers()):
      self.receiver.update()
    self.assertEqual(wanted, [(TILES_WANTED, {'tiles': [[1, 2]]})])
    self.send(tile(1, 2, b'roads'))
    loading.join(5)

    # the next connection of the same phone finds them again, one with other maps does not
    self.phone = self.connect()
    self.send(HELLO_FRAME)
    self.assertEqual(PhoneTiles().get(14, 1, 2), b'roads')
    archive.prefetch({(14, 1, 2)})  # nothing to wait for
    self.send(json_frame(HELLO, {'v': 1, 'app': 'beamline', 'build': 52, 'maps': 'abc', 'zoom': 14}))
    with self.assertRaises(NoNetwork):
      PhoneTiles().get(14, 1, 2)
    with self.assertRaises(ArchiveChanged):  # the loader starts over with a new reader
      archive.prefetch({(14, 1, 2)})
    with self.assertRaises(ArchiveChanged):  # also when it needs no other tile now
      archive.check()
    self.assertEqual(sorted(path.name for path in tiles_path().iterdir()), ['14-abc', 'current', 'wanted'])

  def test_no_phone(self):
    self.send(HELLO_FRAME)
    with patch.object(tiles, 'WAIT_SECONDS', .1), self.assertRaisesRegex(NoNetwork, 'sends no map tiles'):
      PhoneTiles().prefetch({(14, 1, 2)})
    # it is asked when it is there again
    self.answers()
    self.phone = self.connect()
    self.send(HELLO_FRAME)
    self.assertEqual(self.answers()[-1], (TILES_WANTED, {'tiles': [[1, 2]]}))

  def test_a_list_that_a_power_cut_emptied(self):
    tiles_path().mkdir(parents=True)
    (tiles_path() / 'wanted').write_bytes(b'')
    self.send(HELLO_FRAME, route_frame(made_up_route()))
    self.assertIsNotNone(self.receiver.route)
    self.assertEqual([kind for kind, _ in self.answers()], [HELLO, ROUTE_OK])
    with patch.object(tiles, 'WAIT_SECONDS', .1), self.assertRaises(NoNetwork):
      PhoneTiles().prefetch({(14, 1, 2)})
    self.receiver.update()
    self.assertEqual(self.answers(), [(TILES_WANTED, {'tiles': [[1, 2]]})])

  def test_full_disk(self):
    """It costs the tiles, not the route, and only until there is space again."""
    full = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), 'navigation/phone/14-3f9a00/1-2')
    with patch.object(tiles, 'atomic_write', side_effect=full), patch.object(receiver.cloudlog, 'warning') as warning:
      self.send(HELLO_FRAME, route_frame(made_up_route()))
      self.send(tile(1, 2), tile(3, 4))
      self.assertIsNotNone(self.receiver.link)
      self.assertIsNotNone(self.receiver.route)
      about_disk = [call.args[0] for call in warning.call_args_list if 'disk' in call.args[0]]
      self.assertEqual(about_disk, ['phoned: the map tiles cannot be kept on the disk: No space left on device'])  # once, and no place in it
    with self.assertRaisesRegex(NoNetwork, 'no phone'):
      PhoneTiles()
    self.receiver.update()
    self.send(tile(1, 2, b'roads'))
    self.assertEqual(PhoneTiles().get(14, 1, 2), b'roads')

  def test_long_list(self):
    self.send(HELLO_FRAME)
    self.answers()
    wanted = {(14, x, 7) for x in range(1500)}
    loading = threading.Thread(target=PhoneTiles().prefetch, args=(wanted,))
    loading.start()
    lists = []
    while loading.is_alive():
      self.receiver.update()
      for _, answer in self.answers():
        lists.append(len(answer['tiles']))
        for x, y in answer['tiles']:
          self.send(tile(x, y))
    self.assertEqual(lists, [1000, 500])

  def test_bounded(self):
    store = TileStore()
    store.open('ab', 14)
    self.assertEqual(store.wanted(), [])
    for x in range(8):
      store.put(x, 0, b'\x00' + gzip.compress(b'%d' % x))
      os.utime(tiles_path() / '14-ab' / f'{x}-0', (x, x))
    self.assertEqual(PhoneTiles().get(14, 0, 0), b'0')  # in use, so it stays
    with patch.object(tiles, 'CACHE_LIMIT', 8 * tiles.BLOCK):
      store.put(8, 0, b'\x01')
    self.assertEqual(sorted(path.name for path in (tiles_path() / '14-ab').iterdir()), ['0-0', '4-0', '5-0', '6-0', '7-0', '8-0'])
    self.assertEqual(store.size, 6 * tiles.BLOCK)

  def test_maps_are_a_name(self):
    bad: list[tuple] = [('../..', 14), ('AB', 14), ('a' * 65, 14), ('ab', 27), ('ab', '14')]
    for maps, zoom in bad:
      with self.subTest(maps=maps), self.assertRaises((ValueError, TypeError)):
        TileStore().open(maps, zoom)
    self.assertFalse(tiles_path().exists())


class TestRoutePublisher(unittest.TestCase):
  def test_resend(self):
    with OpenpilotPrefix():
      pm, sm = messaging.PubMaster(['navRoute']), messaging.SubMaster(['navRoute'])
      publisher = RoutePublisher(pm)
      long_route = {'id': 1, 'points': [[-80000000 + k, 40440000] for k in range(200_000)], 'turns': [[5, 10]], 'limits': [40] * 199_999}
      route = nav_route(long_route)
      for sent, update in ((route, True), (route, False), (None, True), (None, False)):
        publisher.update(sent)
        sm.update(0)
        self.assertEqual(sm.updated['navRoute'], update)
        self.assertEqual(len(sm['navRoute'].coordinates), 200_000 if sent is not None else 0)
      publisher.sent_at -= 10
      publisher.update(None)
      sm.update(0)
      self.assertTrue(sm.updated['navRoute'])


if __name__ == '__main__':
  unittest.main()
