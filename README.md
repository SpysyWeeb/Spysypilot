# beamline-bridge

Test branch of [Spysypilot](https://github.com/SpysyWeeb/Spysypilot); see the [`daily`](https://github.com/SpysyWeeb/Spysypilot/tree/daily) branch for the one in use. This fork is entirely vibe-coded, is a personal project, and is **not meant for others to use**. Anyone is welcome to try it at their own risk.

> ⚠️ In progress, awaiting its first test on a comma 3X. **This branch only records: the comma cannot engage.** The driver drives, and no setting changes that.

## What it does

[Beamline](https://github.com/SpysyWeeb/beamline) is an offline navigation app for Android. While it guides a trip, it sends the route over Bluetooth to the comma, and the Parallax driving model reads that route and the roads around it. No Mapbox, no map on the comma's screen, nothing to do for the driver after pairing once. The recording then shows what the model would have planned with the route.

## How it works

- It starts from comma's `parallax` branch (Parallax V4.4.7).
- `phoned` takes the place of `navd`. It holds the Bluetooth connection, turns the route of the phone into `navRoute` and gets the map tiles that `mapsd` asks for from the phone's own maps. The format is in [PROTOCOL.md](openpilot/selfdrive/navigation/phone/PROTOCOL.md).
- The position comes from the phone (`phoneFix`), because the USB 3 of the Chestnut disturbs the GPS of the comma. Without a good one of the phone the comma uses its own GPS. Both are recorded.
- Without a word from the phone for 10 seconds the route is dropped.
- Parked, the comma shuts down by the rule of the `daily` branch: 12.0 V, corrected for what the comma itself draws, and 60 Wh. With the stock rule a copy of the drives over Wi-Fi switched it off within minutes.
- "Route received" shows for 4 seconds, once a trip, as soon as nothing but "Dashcam Mode" is on the screen.
- `RECORD_ONLY` in `openpilot/selfdrive/car/__init__.py` makes every car passive: the panda gets the mode without output, and `selfdrived` never engages.
- Bluetooth needs a system with it: AGNOS 20.8.4, made and published by [StarPilot](https://gitlab.com/StarPilotHQ/starpilot).

## Setting it up on a comma 3X

1. `op switch beamline-bridge`. Answer yes to the new system and no to the reboot.
2. `cd /data/openpilot && tools/lfs.sh pull`, then `sudo reboot`. From a branch with stock Git LFS the switch alone leaves the large model files out.
3. With the car off and the Chestnut on, once: `cd /data/openpilot && PYTHONPATH=$PWD openpilot/selfdrive/modeld/parallax/vision/make_window.py`. It makes the file for the fast way of the pictures for the camera of the comma 3X. comma's branch has it only for the comma four.
4. On the comma: Settings, Device, Pair Phone. In Beamline: Settings, Send route to comma.

What the model planned is in the full log (rlog) only: `modelV2.parallaxPlan`, `navModelInput`, `navRoute` and `phoneFix`.
