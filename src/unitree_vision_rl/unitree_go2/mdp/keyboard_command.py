"""Velocity command that can be driven with WASD in the viser viewer.

Training is unaffected: the controls only exist once a viewer calls `create_gui`.

viser reports key presses but not releases, and its camera also moves on WASD. So a small
script in the page watches the keys, hides them from the camera, and forwards each press
and release to the commands registered below.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import viser
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg

# key: (joystick slider, direction, name). sliders are lin_vel_x, lin_vel_y, ang_vel_z
KEYS = {
  "W": (0, 1.0, "forward"),
  "S": (0, -1.0, "backward"),
  "A": (2, 1.0, "turn left"),
  "D": (2, -1.0, "turn right"),
  "Q": (1, 1.0, "step left"),
  "E": (1, -1.0, "step right"),
}
PRESS = "alt+shift"
RELEASE = "cmd/ctrl+alt+shift"

# an <img> that fails to load is how to run a script from viser's HTML element
KEY_LISTENER = """
<img src="data:," style="display:none" onerror="
  if (!window.wasdDriving) {
    window.wasdDriving = true;
    const held = new Set();
    const send = (code, release) => document.documentElement.dispatchEvent(
      new KeyboardEvent('keydown', {
        key: code.slice(3).toLowerCase(), altKey: true, shiftKey: true, ctrlKey: release
      }));
    const releaseAll = () => { held.forEach((code) => send(code, true)); held.clear(); };
    window.addEventListener('keydown', (e) => {
      const typing = e.target.closest && e.target.closest('input, textarea, select');
      if (!/^Key[WASDQE]$/.test(e.code) || typing) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      e.stopImmediatePropagation();
      if (!held.has(e.code)) { held.add(e.code); send(e.code, false); }
    }, true);
    window.addEventListener('keyup', (e) => {
      if (held.delete(e.code)) { e.stopImmediatePropagation(); send(e.code, true); }
    }, true);
    window.addEventListener('blur', releaseAll);
  }">
"""


class KeyboardVelocityCommand(UniformVelocityCommand):
  def create_gui(
    self,
    name: str,
    server: viser.ViserServer,
    get_env_idx: Callable[[], int],
    on_change: Callable[[], None] | None = None,
    request_action: Callable[[str, Any], None] | None = None,
  ) -> None:
    super().create_gui(name, server, get_env_idx, on_change, request_action)
    held: set[str] = set()

    def update() -> None:
      """Set the joystick sliders from the held keys. Opposite keys cancel out."""
      assert self._joystick_enabled is not None
      self._joystick_enabled.value = True
      for axis, slider in enumerate(self._joystick_sliders):
        direction = sum(KEYS[key][1] for key in held if KEYS[key][0] == axis)
        slider.value = direction * slider.max

    def register(key: str, action: str) -> None:
      # async, so viser runs these one at a time and in order
      @server.gui.add_command(f"Drive: {action}", hotkey=key, modifier=PRESS).on_trigger
      async def _(_) -> None:
        held.add(key)
        update()

      @server.gui.add_command(
        f"Drive: stop {action}", hotkey=key, modifier=RELEASE
      ).on_trigger
      async def _(_) -> None:
        held.discard(key)
        update()

    for key, (_, _, action) in KEYS.items():
      register(key, action)

    @server.on_client_disconnect
    async def _(_) -> None:
      if held:  # the tab closed mid-press, so its release never arrives
        held.clear()
        update()

    server.gui.add_markdown(
      "**W/S** forward/back, **A/D** turn, **Q/E** step sideways. "
      "Click the 3D view first. Speeds follow the Max sliders."
    )
    server.gui.add_html(KEY_LISTENER)


@dataclass(kw_only=True)
class KeyboardVelocityCommandCfg(UniformVelocityCommandCfg):
  def build(self, env: ManagerBasedRlEnv) -> KeyboardVelocityCommand:
    return KeyboardVelocityCommand(self, env)
