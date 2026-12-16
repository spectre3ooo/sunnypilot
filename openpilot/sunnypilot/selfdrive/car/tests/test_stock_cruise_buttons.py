from opendbc.car.structs import car
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from openpilot.cereal import custom, log
from openpilot.common.constants import CV
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.cruise import VCruiseHelper, V_CRUISE_INITIAL
from openpilot.selfdrive.selfdrived.events import Events
from openpilot.sunnypilot.selfdrive.car.stock_cruise_buttons import StockCruiseButtons, MAIN_ENGAGE_MIN_SPEED

EventName = log.OnroadEvent.EventName
ButtonEvent = car.CarState.ButtonEvent
ButtonType = car.CarState.ButtonEvent.Type

SPEED = 30 * CV.MPH_TO_MS
V_CRUISE_60 = 60 * CV.MPH_TO_KPH


def make_cp(brand='hyundai', long=True, pcm_cruise=False, toggleable=True):
  CP = car.CarParams(brand=brand, openpilotLongitudinalControl=long, pcmCruise=pcm_cruise)
  CP_SP = custom.CarParamsSP(flags=HyundaiFlagsSP.LONGITUDINAL_MAIN_CRUISE_TOGGLEABLE.value if toggleable else 0)
  return CP, CP_SP


def make_cs(buttons=(), available=True, v_ego=SPEED, v_cruise=255.):
  return car.CarState(vEgo=v_ego, vCruise=v_cruise, cruiseState={"available": available},
                      buttonEvents=[ButtonEvent(type=t, pressed=p) for t, p in buttons])


def car_events(CS):
  # what car_events.py adds for openpilot longitudinal: cancel cancels on both edges
  events = Events()
  if any(b.type == ButtonType.cancel for b in CS.buttonEvents):
    events.add(EventName.buttonCancel)
  return events


class TestStockCruiseButtons(OpenpilotTestCase):
  def step(self, scb, CS, enabled):
    events = car_events(CS)
    scb.update(CS, events, enabled)
    return events

  def test_main_on_engages(self):
    scb = StockCruiseButtons(*make_cp())
    assert not self.step(scb, make_cs(available=False), False).has(EventName.buttonEnable)
    events = self.step(scb, make_cs([(ButtonType.mainCruise, True)]), False)
    assert events.has(EventName.buttonEnable)
    # release and later frames don't engage again
    assert not self.step(scb, make_cs([(ButtonType.mainCruise, False)]), False).has(EventName.buttonEnable)
    assert not self.step(scb, make_cs(), False).has(EventName.buttonEnable)

  def test_main_off_does_not_engage(self):
    scb = StockCruiseButtons(*make_cp())
    self.step(scb, make_cs(), True)
    events = self.step(scb, make_cs([(ButtonType.mainCruise, True)], available=False), True)
    assert not events.has(EventName.buttonEnable)

  def test_main_on_below_min_speed_only_arms(self):
    for v_ego, engages in ((0., False), (MAIN_ENGAGE_MIN_SPEED - 0.1, False), (MAIN_ENGAGE_MIN_SPEED + 0.01, True)):
      scb = StockCruiseButtons(*make_cp())
      self.step(scb, make_cs(available=False, v_ego=v_ego), False)
      events = self.step(scb, make_cs([(ButtonType.mainCruise, True)], v_ego=v_ego), False)
      assert events.has(EventName.buttonEnable) == engages

  def test_cancel_while_engaged_pauses(self):
    scb = StockCruiseButtons(*make_cp())
    events = self.step(scb, make_cs([(ButtonType.cancel, True)], v_cruise=V_CRUISE_60), True)
    assert events.has(EventName.buttonCancel) and not events.has(EventName.buttonEnable)
    # selfdrived is disengaged by the time the button is released
    events = self.step(scb, make_cs([(ButtonType.cancel, False)], v_cruise=V_CRUISE_60), False)
    assert events.has(EventName.buttonCancel) and not events.has(EventName.buttonEnable)

  def test_cancel_while_paused_resumes(self):
    scb = StockCruiseButtons(*make_cp())
    events = self.step(scb, make_cs([(ButtonType.cancel, True)], v_cruise=V_CRUISE_60), False)
    assert not events.has(EventName.buttonEnable)
    events = self.step(scb, make_cs([(ButtonType.cancel, False)], v_cruise=V_CRUISE_60), False)
    assert events.has(EventName.buttonEnable)
    assert not events.has(EventName.buttonCancel)

  def test_cancel_needs_remembered_speed_and_main(self):
    for available, v_cruise in ((True, 255.), (False, V_CRUISE_60), (True, 0.)):
      scb = StockCruiseButtons(*make_cp())
      self.step(scb, make_cs([(ButtonType.cancel, True)], available=available, v_cruise=v_cruise), False)
      events = self.step(scb, make_cs([(ButtonType.cancel, False)], available=available, v_cruise=v_cruise), False)
      assert not events.has(EventName.buttonEnable)
      assert events.has(EventName.buttonCancel)

  def test_inactive_configs(self):
    for cp in (make_cp(brand='toyota'), make_cp(long=False), make_cp(pcm_cruise=True), make_cp(toggleable=False)):
      scb = StockCruiseButtons(*cp)
      assert not scb.active
      self.step(scb, make_cs(available=False), False)
      assert not self.step(scb, make_cs([(ButtonType.mainCruise, True)]), False).has(EventName.buttonEnable)
      self.step(scb, make_cs([(ButtonType.cancel, True)], v_cruise=V_CRUISE_60), False)
      assert not self.step(scb, make_cs([(ButtonType.cancel, False)], v_cruise=V_CRUISE_60), False).has(EventName.buttonEnable)


class TestCancelResumeSetSpeed(OpenpilotTestCase):
  def setup_method(self):
    self.v_cruise_helper = VCruiseHelper(car.CarParams(pcmCruise=False), custom.CarParamsSP(pcmCruiseSpeed=True))

  def test_cancel_resumes_remembered_speed(self):
    vch = self.v_cruise_helper
    vch.update_v_cruise(car.CarState(cruiseState={"available": True}), enabled=False, is_metric=False)
    vch.initialize_v_cruise(car.CarState(vEgo=60 * CV.MPH_TO_MS), V_CRUISE_INITIAL)
    remembered = vch.v_cruise_kph

    # paused, then resumed with cancel at a lower speed
    vch.update_v_cruise(car.CarState(cruiseState={"available": True}), enabled=False, is_metric=False)
    assert vch.v_cruise_kph == remembered
    vch.initialize_v_cruise(car.CarState(vEgo=40 * CV.MPH_TO_MS, buttonEvents=[ButtonEvent(type=ButtonType.cancel, pressed=False)]),
                            V_CRUISE_INITIAL)
    assert vch.v_cruise_kph == remembered

  def test_main_on_sets_current_speed(self):
    vch = self.v_cruise_helper
    vch.update_v_cruise(car.CarState(cruiseState={"available": True}), enabled=False, is_metric=False)
    vch.initialize_v_cruise(car.CarState(vEgo=45 * CV.MPH_TO_MS, buttonEvents=[ButtonEvent(type=ButtonType.mainCruise, pressed=True)]),
                            V_CRUISE_INITIAL)
    assert vch.v_cruise_kph == round(45 * CV.MPH_TO_KPH)
