from types import SimpleNamespace

from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui.widgets import phone_dialog


class TestPhoneDialog(OpenpilotTestCase):
  def test_window(self, monkeypatch):
    """The comma is open for a new phone only while the page is shown"""
    params, popped = Params(), []
    pairing = SimpleNamespace(open=False, code='', phones=1)
    state = SimpleNamespace(sm={'phonePairing': pairing}, is_offroad=lambda: offroad)
    app = SimpleNamespace(texture=lambda *_: None, pop_widget=lambda: popped.append(1))
    timeouts: list = []
    monkeypatch.setattr(phone_dialog, 'ui_state', state)
    monkeypatch.setattr(phone_dialog, 'gui_app', app)
    monkeypatch.setattr(phone_dialog, 'IconButton', lambda _: SimpleNamespace(set_click_callback=lambda _: None))
    monkeypatch.setattr(phone_dialog, 'device', SimpleNamespace(set_override_interactive_timeout=timeouts.append))

    def shown():
      dialog = phone_dialog.PhoneDialog()
      dialog.show_event()
      self.assertTrue(params.get_bool("PhonePairing", block=True))
      dialog._update_state()  # phoned has not opened the window yet
      pairing.open = True
      dialog._update_state()
      self.assertEqual(popped, [])
      return dialog

    offroad = True
    dialog = shown()
    pairing.open = False  # the 2 minutes are over
    dialog._update_state()
    self.assertEqual(len(popped), 1)
    dialog.hide_event()
    self.assertIsNone(params.get("PhonePairing"))
    self.assertEqual(timeouts, [phone_dialog.WINDOW_SECONDS + 30, None])

    popped.clear()
    dialog = shown()
    pairing.open, pairing.phones = False, 2  # a phone is paired: the page says so until it is closed
    dialog._update_state()
    self.assertEqual((popped, dialog._paired), ([], True))
    offroad = False  # the car starts
    dialog._update_state()
    self.assertEqual(len(popped), 1)

    popped.clear()
    pairing.open, offroad = False, True
    dialog = phone_dialog.PhoneDialog()
    dialog.show_event()
    dialog._update_state()
    self.assertEqual(popped, [])
    params.remove("PhonePairing")  # Bluetooth did not start in time, phoned waits no longer
    dialog._update_state()
    self.assertEqual(len(popped), 1)
