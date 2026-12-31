# The link to a comma device: format, version 1

Beamline can send the route it is guiding to a comma device over Bluetooth. The comma has its own cameras; it uses the
route, the phone's position and the roads around it as an input for its driving model. The phone stays the screen.
The setting is off until the user turns it on. Nothing is sent to any server.

## Who does what

- The phone opens the connection, and only while a real trip is guided (never for a simulated drive). It sends the
  route, sends a new one after every change (re-route, a stop added or removed), and a small state message with
  each new position.
- The comma accepts one phone at a time. It asks for the map tiles it needs; the phone answers from its installed maps.
- The comma forgets the route when the phone says that there is none, and when it has heard nothing for 10 seconds.

## The connection

- Bluetooth Classic, RFCOMM, a secure (authenticated and encrypted) socket between two paired devices.
- Service UUID: `c18fc18c-03da-4acc-864a-5fe75c3e3313`. The comma registers it; the phone connects to it.
- The comma's Bluetooth name starts with `comma`.
- Pairing: the comma can be found and paired only while its pairing window is open (2 minutes, started on the comma's
  own screen, only while parked). Both show the same 6 digits; the user compares them and confirms on the phone.
  Outside the window the comma accepts connections from already paired phones only.

## Frames

The stream is a row of frames in both directions:

    length   4 bytes, unsigned, big-endian: the number of bytes that follow (type + payload), 1 to 4,194,304
    type     1 byte
    payload  length - 1 bytes

A length outside the range, a payload that cannot be read, or a frame before the first HELLO closes the connection.
An unknown type is skipped. JSON is UTF-8; unknown keys are ignored; whole numbers are used throughout.

| type | name | direction | payload |
|---|---|---|---|
| 1 | HELLO | both | JSON |
| 2 | ROUTE | phone to comma | zlib-compressed JSON |
| 3 | STATE | phone to comma | JSON |
| 4 | TILES_WANTED | comma to phone | JSON |
| 5 | TILE | phone to comma | binary |
| 6 | ROUTE_OK | comma to phone | JSON |

### 1 HELLO

The phone sends it first, the comma answers with its own.

    phone  {"v":1,"app":"beamline","build":51,"maps":"3f9a...","zoom":14}
    comma  {"v":1,"app":"comma"}

- `v`: the format's version. If the two differ, each side closes the connection after sending its own HELLO.
- `maps`: at most 64 characters from `0-9a-f`; it changes when the installed maps change. Tiles the comma kept are used
  again only under the same value.
- `zoom`: the zoom level of the tiles, the highest one in the installed maps.

### 2 ROUTE

    {"id":7,
     "points":[[-79998112,40441703],[-79997540,40441812], ...],
     "turns":[[0,1],[14,10],[52,4]],
     "limits":[40,40,0, ...]}

- `id`: 1 or higher, a new one for every route that is sent while the app runs.
- `points`: [longitude, latitude] in millionths of a degree, the whole route in driving order, 2 to 200,000 points.
  Two points in a row can be equal (where the legs of a trip meet).
- `turns`: [index into `points` where the turn begins, Valhalla maneuver type 0 to 43], in driving order.
- `limits`: the posted speed limit from each point to the next one in km/h, 0 = not known. One number fewer than
  `points`, or an empty list when no limit is known.

The route is the whole one, also when a part of it is already driven. The comma answers ROUTE_OK `{"id":7}` when it uses it,
and keeps using the route before until then.

### 3 STATE

At once with every new position of the phone and after a change, and at least once a second:

    {"route":7,"fix":{"lon":-79998112,"lat":40441703,"speed":1340,"course":9050,"accuracy":480,"age":120}}

- `route`: the id of the route being guided, `null` = none (the trip ended or was stopped): the comma forgets its route.
  While a re-route is being worked out the id stays the old one. An id that the comma does not have yet counts as none
  until its ROUTE arrives.
- `fix`: the phone's own position or `null`: millionths of a degree, cm/s, hundredths of a degree clockwise from north
  (`null` when not known), cm, and its age in milliseconds. The comma places the car with it, and with its own GPS when it
  is `null`, old or weak.

### 4 TILES_WANTED

    {"tiles":[[4550,6172],[4551,6172], ...]}

[x, y] at the zoom level of the phone's HELLO, the most urgent first, at most 1000. A new list replaces what was not
answered yet. The phone answers every tile of the list with one TILE. STATE and ROUTE go out between two tiles, never after
the whole list.

### 5 TILE

    x       4 bytes, unsigned, big-endian
    y       4 bytes, unsigned, big-endian
    status  1 byte: 0 = the roads follow, 1 = no installed map has this tile (nothing follows)
    roads   gzip: the `roads` layer of the vector tile, byte for byte as the map has it (field 3 of the tile, with its
            tag and length). Where two installed maps have the tile, their `roads` layers one after the other. Empty before
            the compression when the tile has no roads.

### 6 ROUTE_OK

    {"id":7}
