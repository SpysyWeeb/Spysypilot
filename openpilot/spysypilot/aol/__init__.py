from opendbc.car.structs import car


def aol_supported(CP) -> bool:
  return CP.brand == 'hyundai' and not CP.openpilotLongitudinalControl and \
         [c.safetyModel for c in CP.safetyConfigs] == [car.CarParams.SafetyModel.hyundai]
