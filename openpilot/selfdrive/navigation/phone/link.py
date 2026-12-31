"""One connection to the phone and its frames, see PROTOCOL.md."""
import contextlib
import json
import socket
import struct
import time
import zlib

VERSION = 1
MAX_LENGTH = 4 << 20  # of a frame, without its first 4 bytes
MAX_UNPACKED = 64 << 20  # of a compressed part: a long route is 6 MB
HELLO, ROUTE, STATE, TILES_WANTED, TILE, ROUTE_OK = range(1, 7)
ZLIB, GZIP = 15, 31  # zlib's names for the two wrappings


class LinkError(Exception):
  """The other side does not keep to the format. The texts have nothing of what it sent."""


def frame(kind: int, payload: bytes) -> bytes:
  return struct.pack('>IB', len(payload) + 1, kind) + payload


def json_frame(kind: int, value) -> bytes:
  return frame(kind, json.dumps(value, separators=(',', ':')).encode())


def unpack(data: bytes, wrapping: int) -> bytes:
  unpacker = zlib.decompressobj(wrapping)
  out = unpacker.decompress(data, MAX_UNPACKED)
  if not unpacker.eof:
    raise ValueError("cut off, or too large")
  return out


def frames(received: bytearray):
  """Takes the complete frames, (type, payload), from the start of what was received."""
  while len(received) >= 4:
    length = int.from_bytes(received[:4])
    if not 1 <= length <= MAX_LENGTH:
      raise LinkError("a frame's length is out of range")
    if len(received) < 4 + length:
      return
    kind, payload = received[4], bytes(received[5:4 + length])
    del received[:4 + length]
    yield kind, payload


class Link:
  """Never waits: what cannot be sent now is kept for the next call."""
  def __init__(self, sock):
    self.sock = sock
    self.sock.setblocking(False)
    self.received = bytearray()
    self.unsent = bytearray()
    self.heard = time.monotonic()  # when the last bytes came: a long route takes a weak connection more than a few seconds

  def send(self, data: bytes = b''):
    self.unsent += data
    try:
      while self.unsent:
        del self.unsent[:self.sock.send(self.unsent)]
    except BlockingIOError:
      pass

  def receive(self):
    """The frames that are there now. An OSError when the connection is gone."""
    try:
      while data := self.sock.recv(1 << 16):
        self.heard = time.monotonic()
        self.received += data
        yield from frames(self.received)
      raise ConnectionResetError
    except BlockingIOError:
      pass

  def close(self):
    with contextlib.suppress(OSError):  # it is gone already
      self.sock.shutdown(socket.SHUT_RDWR)  # BlueZ has a copy of the socket: close() alone would leave the phone connected
    self.sock.close()
