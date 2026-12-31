import raylib_nb as rl

from openpilot.common.params import Params
from openpilot.selfdrive.navigation.phone.bluetooth import WINDOW_SECONDS
from openpilot.selfdrive.ui.ui_state import device, ui_state
from openpilot.system.ui.lib.application import FontWeight, gui_app
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.lib.wrap_text import wrap_text
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.button import IconButton

CODE_SIZE = 230


class PhoneDialog(Widget):
  """Pairing of a phone with Beamline. phoned keeps the comma open for a new phone while this page is shown, 2 minutes at most."""

  def __init__(self):
    super().__init__()
    self._params = Params()
    self._phones: int | None = None  # paired ones when the window opened
    self._paired = False
    self._close_btn = IconButton(gui_app.texture("icons/close.png", 80, 80))
    self._close_btn.set_click_callback(gui_app.pop_widget)

  def show_event(self):
    super().show_event()
    self._params.put_bool("PhonePairing", True, block=True)
    device.set_override_interactive_timeout(WINDOW_SECONDS + 30)

  def hide_event(self):
    super().hide_event()
    self._params.remove("PhonePairing")
    device.set_override_interactive_timeout(None)

  def _update_state(self):
    pairing = ui_state.sm['phonePairing']
    if self._phones is None:
      if pairing.open:
        self._phones = pairing.phones
      elif not self._params.get_bool("PhonePairing"):  # Bluetooth did not start in time
        gui_app.pop_widget()
        return
    elif pairing.phones > self._phones:
      self._paired = True
    if not ui_state.is_offroad() or (self._phones is not None and not pairing.open and not self._paired):
      gui_app.pop_widget()

  def _render(self, rect: rl.Rectangle) -> int:
    rl.clear_background(rl.Color(224, 224, 224, 255))

    margin = 70
    content_rect = rl.Rectangle(rect.x + margin, rect.y + margin, rect.width - 2 * margin, rect.height - 2 * margin)
    y = content_rect.y

    # Close button
    close_size = 80
    pad = 20
    self._close_btn.render(rl.Rectangle(content_rect.x - pad, y - pad, close_size + pad * 2, close_size + pad * 2))
    y += close_size + 40

    y = self._text(tr("Pair your phone with Beamline"), FontWeight.NORMAL, 75, content_rect, y) + 40

    pairing = ui_state.sm['phonePairing']
    if self._paired:
      self._text(tr("Your phone is paired. Beamline connects by itself from now on."), FontWeight.BOLD, 60, content_rect, y)
    elif not (ui_state.sm.alive['phonePairing'] and ui_state.sm.valid['phonePairing']):
      self._text(tr("Bluetooth is starting..."), FontWeight.BOLD, 60, content_rect, y)
    elif pairing.code:
      y = self._text(tr("Does your phone show the same digits? Then confirm there."), FontWeight.BOLD, 60, content_rect, y)
      if pairing.known:
        y = self._text(tr("This phone was paired before. After you confirm, it works again and you can close this page."), FontWeight.NORMAL, 60,
                       content_rect, y + 20)
      code = f"{pairing.code[:3]} {pairing.code[3:]}"
      font = gui_app.font(FontWeight.BOLD)
      size = measure_text_cached(font, code, CODE_SIZE)
      bottom = content_rect.y + content_rect.height
      rl.draw_text_ex(font, code, rl.Vector2(int(rect.x + (rect.width - size.x) / 2), int((y + bottom - size.y) / 2)), CODE_SIZE, 0, rl.BLACK)
    else:
      for step in (tr("1. Open the settings of Beamline on your phone"),
                   tr("2. Turn on \"Send route to comma\" and choose \"comma\""),
                   tr("3. Compare the 6 digits on both screens")):
        y = self._text(step, FontWeight.BOLD, 60, content_rect, y) + 40
    return -1

  @staticmethod
  def _text(text: str, weight: FontWeight, size: int, rect: rl.Rectangle, y: float) -> float:
    font = gui_app.font(weight)
    lines = wrap_text(font, text, size, int(rect.width))
    rl.draw_text_ex(font, "\n".join(lines), rl.Vector2(rect.x, y), size, 0.0, rl.BLACK)
    return y + len(lines) * size
