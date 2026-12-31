"""The notice that the phone's route has arrived: once a trip. A re-route replaces the route without a gap and is not said again."""


class RouteNotice:
  def __init__(self):
    self.has_route = False
    self.due = False

  def update(self, has_route: bool, screen_free: bool) -> bool:
    """True once, when the notice begins. It waits for a free screen, where no other alert hides it."""
    self.due = has_route and (self.due or not self.has_route)
    self.has_route = has_route
    begins = self.due and screen_free
    if begins:
      self.due = False
    return begins
