"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from opendbc.car import structs
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.selfdrive.selfdrived.events import Events

EventName = log.OnroadEvent.EventName
ButtonType = structs.CarState.ButtonEvent.Type

# below this, main cruise only turns cruise on, as before; engaging at a stop or crawling would
# set the initial cruise speed and drive off
MAIN_ENGAGE_MIN_SPEED = 20 * CV.MPH_TO_MS
V_CRUISE_UNSET = 255  # km/h, as in selfdrive/car/cruise.py


class StockCruiseButtons:
  """
  Hyundai openpilot longitudinal with a toggleable main cruise, made to act like stock:
  - main cruise turning on engages at the current speed
  - cancel (pause/resume) pressed while disengaged resumes at the remembered set speed on release

  The panda safety enters controls on the same edges (hyundai_common_cruise_buttons_check).
  """

  def __init__(self, CP: structs.CarParams, CP_SP: structs.CarParamsSP):
    self.active = CP.brand == 'hyundai' and CP.openpilotLongitudinalControl and not CP.pcmCruise and \
                  bool(CP_SP.flags & HyundaiFlagsSP.LONGITUDINAL_MAIN_CRUISE_TOGGLEABLE)
    self.available_prev = False
    self.cancel_resume = False

  def update(self, CS: structs.CarState, events: Events, enabled: bool) -> None:
    if not self.active:
      return

    main_on = CS.cruiseState.available and not self.available_prev and \
              any(be.type == ButtonType.mainCruise and be.pressed for be in CS.buttonEvents)
    if main_on and CS.vEgo >= MAIN_ENGAGE_MIN_SPEED:
      events.add(EventName.buttonEnable)

    for be in CS.buttonEvents:
      if be.type != ButtonType.cancel:
        continue
      if be.pressed:
        self.cancel_resume = not enabled
      elif self.cancel_resume and CS.cruiseState.available and 0 < CS.vCruise < V_CRUISE_UNSET:
        # the release would otherwise also cancel
        events.remove(EventName.buttonCancel)
        events.add(EventName.buttonEnable)

    self.available_prev = CS.cruiseState.available
