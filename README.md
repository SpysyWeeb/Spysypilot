# beamline-bridge

Test branch of [Spysypilot](https://github.com/SpysyWeeb/Spysypilot); see the [`daily`](https://github.com/SpysyWeeb/Spysypilot/tree/daily) branch for the one in use. This fork is entirely vibe-coded, is a personal project, and is **not meant for others to use**. Anyone is welcome to try it at their own risk.

> ⚠️ In progress. The steering awaits its first drive on a comma 3X. **The comma only steers: the driver controls the speed, with the pedals or with the car's own cruise control, and no setting changes that.** Hands on the wheel, eyes on the road: the driver slows down for every turn and takes over whenever the model is wrong.

## What it does

[Beamline](https://github.com/SpysyWeeb/beamline) is an offline navigation app for Android. While it guides a trip, it sends the route over Bluetooth to the comma, and the Parallax driving model reads that route and the roads around it. No Mapbox, no map on the comma's screen, nothing to do for the driver after pairing once.

The comma then steers along the route by Sometimes-On-Lateral (SOL), the way of the `daily` branch: with or without cruise control.

## Driving with it

| | |
|---|---|
| Steering on or off | the main button of the cruise control, or the lane keeping button, which changes only the steering |
| Brake, gas | the steering stays on |
| Standstill, open door, parking brake | the steering pauses and goes on afterwards |
| Reverse, park | the steering goes off, until the next press |
| Speed | the driver, or the car's own cruise control. The comma does not brake for a turn, a light or a stop sign, and does not start off by itself |
| Border of the screen | blue: it steers. Green: it steers and the car's cruise control is on. Gray: the driver steers with it. Dark: it does not steer |

- With a blinker on, the model decides about the lane change or the turn itself. The blind spot monitor of the car only gives a warning, it does not hold the model back.
- The big model loads for a while after the start. A press before that does nothing: press again when it is there.
- After a remote start the Chestnut gets its power only when the driver gets in with the key and closes the door. The comma waits for it as long as the car is parked, the way of the `daily` branch (not yet proven in the car). After "Big Model Failed" the small model steers, without the route.
- Hands on the wheel or the foot on the gas count as watching the road.
- The lockout after too many ignored attention alerts ends the steering at once, with a warning.
- The car's own lane keeping does not work on this branch, as with every openpilot. Its emergency braking stays as it is.
- Only Hyundai, Kia and Genesis cars of the older CAN kind that keep their own cruise control are steered. It is made for a 2021 Palisade. Every other car is only recorded.

## How it works

- It starts from comma's `parallax` branch: Parallax V4.4.7 on top of the Springbock big model. Parallax reads the route and decides the steering. The small model knows nothing of the route.
- `phoned` takes the place of `navd`. It holds the Bluetooth connection, turns the route of the phone into `navRoute` and gets the map tiles that `mapsd` asks for from the phone's own maps. The format is in [PROTOCOL.md](openpilot/selfdrive/navigation/phone/PROTOCOL.md).
- The position comes from the phone (`phoneFix`), because the USB 3 of the Chestnut disturbs the GPS of the comma. Without a good one of the phone the comma uses its own GPS. Both are recorded.
- Without a word from the phone for 10 seconds the route is dropped.
- Parked, the comma shuts down by the rule of the `daily` branch: 12.0 V, corrected for what the comma itself draws, and 60 Wh. With the stock rule a copy of the drives over Wi-Fi switched it off within minutes.
- "Route received" shows for 4 seconds, once a trip, as soon as no other alert is on the screen.
- `STEER_ONLY` in `openpilot/selfdrive/car/__init__.py` leaves the speed to the car: openpilot's speed control stays off whatever the settings say.
- SOL is in `openpilot/spysypilot/aol`. The panda allows the steering by itself, in `opendbc/safety/aol.h`: it wants to see the driver's button and the word of openpilot, and it keeps the limits of openpilot for the strength of the steering. The car's cruise control alone is no permission.
- Bluetooth needs a system with it: AGNOS 20.8.4, made and published by [StarPilot](https://gitlab.com/StarPilotHQ/starpilot).

## Setting it up on a comma 3X

1. `op switch beamline-bridge`. Answer yes to the new system and no to the reboot.
2. `cd /data/openpilot && tools/lfs.sh pull`, then `sudo reboot`. From a branch with stock Git LFS the switch alone leaves the large model files out.
3. With the car off and the Chestnut on, once: `cd /data/openpilot && PYTHONPATH=$PWD openpilot/selfdrive/modeld/parallax/vision/make_window.py`. It makes the file for the fast way of the pictures for the camera of the comma 3X. comma's branch has it only for the comma four.
4. On the comma: Settings, Device, Pair Phone. In Beamline: Settings, Send route to comma.

What the model planned is in the full log (rlog) only: `modelV2.parallaxPlan`, `navModelInput`, `navRoute` and `phoneFix`.
