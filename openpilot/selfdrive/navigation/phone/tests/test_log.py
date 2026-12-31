import unittest
from collections import defaultdict
from pathlib import Path

import openpilot.cereal.messaging as messaging
from openpilot.common.basedir import BASEDIR
from openpilot.common.hardware.hw import Paths
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.modeld.parallax.mapinput import FEATURE
from openpilot.selfdrive.navigation.phone.receiver import nav_route, phone_fix
from openpilot.selfdrive.navigation.phone.tests.stand_in import made_up_route
from openpilot.system.manager.process_config import managed_processes
from openpilot.tools.lib.logreader import LogReader

SERVICES = ['modelV2', 'navModelInput', 'navRoute', 'phoneFix', 'phonePairing']


@unittest.skipUnless(Path(BASEDIR, 'openpilot/system/loggerd/loggerd').exists(), 'loggerd is not built')
class TestLog(OpenpilotTestCase):
  def test_a_drive_is_recorded(self):
    """What a later comparison needs is in the full log. Route and places are not in the short one, which is uploaded without being asked for"""
    route = made_up_route()
    pm = messaging.PubMaster(SERVICES)
    loggerd = managed_processes['loggerd']
    loggerd.start()
    self.addCleanup(loggerd.stop)
    for name in SERVICES:
      if name != 'phonePairing':
        self.assertTrue(pm.wait_for_readers_to_update(name, timeout=5, dt=.001))
    messages = {name: messaging.new_message(name, valid=True) for name in SERVICES}
    model = messages['modelV2'].modelV2
    model.parallaxHead, model.parallaxNav = 'V4', True
    model.parallaxPlan = {'t': [0., 1.], 'x': [0., 20.], 'y': [0., .5], 'speed': [20., 21.], 'accel': [0., 1.], 'heading': [0., 2.]}
    messages['navModelInput'].navModelInput.feature = [.5] * FEATURE
    messages['navRoute'].navRoute = nav_route(route)
    messages['phoneFix'].phoneFix = phone_fix(
      {'lon': -79_995_900, 'lat': 40_440_600, 'speed': 1200, 'course': 9000, 'accuracy': 400, 'age': 200})
    messages['phonePairing'].phonePairing.code = '004711'
    for name, message in messages.items():
      pm.send(name, message)
    for name in SERVICES:
      if name != 'phonePairing':
        self.assertTrue(pm.wait_for_readers_to_update(name, timeout=5, dt=.001))
    loggerd.stop()

    folder, = (path.parent for path in Path(Paths.log_root()).glob('*/rlog.zst'))
    logged = defaultdict(list)
    for message in LogReader(str(folder / 'rlog.zst')):
      logged[message.which()].append(message)
    self.assertEqual({name: len(logged[name]) for name in SERVICES}, dict.fromkeys(SERVICES, 1) | {'phonePairing': 0})
    recorded = logged['modelV2'][0].modelV2
    self.assertEqual((recorded.parallaxHead, recorded.parallaxNav, list(recorded.parallaxPlan.x)), ('V4', True, [0., 20.]))
    self.assertEqual(len(logged['navModelInput'][0].navModelInput.feature), FEATURE)
    self.assertEqual(len(logged['navRoute'][0].navRoute.coordinates), len(route['points']))
    self.assertAlmostEqual(logged['phoneFix'][0].phoneFix.latitude, 40.4406)
    short = {message.which() for message in LogReader(str(folder / 'qlog.zst'))}
    self.assertFalse(short & set(SERVICES))


if __name__ == '__main__':
  unittest.main()
