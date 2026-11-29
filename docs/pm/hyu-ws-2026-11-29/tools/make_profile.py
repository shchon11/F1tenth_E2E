"""The validation car: `f1sim/profiles/comp_car_map08x23.yaml` (the competition car on the IFAC venue, identified from
the 08-26 bags in the dynamics model's own structure) with its speed channel replaced by the 11-29 real-car speed
response (docs/pm/realcar-2026-11-29/REPORT.md; learn/configs/exec_response_la2_curr.json): dead time 0.06 s, ramp
3.4 m/s^2 up / 3.3 down, two 0.056 s lags. In the dynamics model the speed channel is cmd_delay + motor_delay, a
first-order loop (motor_tau) whose drive side is capped by motor_ramp, braking capped by a_brake: so motor_delay =
0.06 - cmd_delay, motor_tau = 0.112 (two 0.056 s lags, same mean delay), motor_ramp 3.4, a_brake 3.3.
  python make_profile.py OUT.yaml"""
import os
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "..", "..", "f1sim", "f1sim", "profiles", "comp_car_map08x23.yaml")


def main(out):
    p = yaml.safe_load(open(SRC))
    p["_meta"]["name"] = "comp_car_map08x23_resp1129"
    p["_meta"]["note"] = ("comp_car_map08x23 + the 11-29 real-car speed response (dead time 0.06, ramp 3.4 / 3.3, "
                          "lags 0.056 x2), HYU_WS validation only")
    cmd = float(p["actuator"]["cmd_delay"]["value"])
    ref = "docs/pm/realcar-2026-11-29/REPORT.md"

    def put(grp, k, v, unit, how):
        p.setdefault(grp, {})[k] = {"value": float(v), "unit": unit, "source": "measured", "status": "measured",
                                    "tier": "car", "how": how, "note": ref}
    put("actuator", "motor_delay", max(0.06 - cmd, 0.0), "s", f"speed dead time 0.06 s minus cmd_delay {cmd}")
    put("actuator", "motor_tau", 0.112, "s", "two 0.056 s loop lags as one first-order lag")
    put("actuator", "motor_ramp", 3.4, "m/s^2", "ground fit ramp up 3.43")
    put("vehicle", "a_brake", 3.3, "m/s^2", "ground fit ramp down 3.19-3.32")
    yaml.safe_dump(p, open(out, "w"), allow_unicode=True, sort_keys=False)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
