"""The app's qualifier session (server.quali.QualiSession, the path the race-setup screen starts) with HYU_WS 5398fba on
IFAC 2026: the driver is in the catalogue, can be picked for the default car, and drives a session with boxes.
  python app_smoke.py [seconds] [course]"""
import sys
import time

from f1sim.server.library import Library
from f1sim.server.quali import QualiSession


def main():
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
    course = sys.argv[2] if len(sys.argv) > 2 else "kr26-hall"
    lib = Library()
    spec = {"course": course, "driver": "hyu-ws-5398fba", "rules": lib.default("rules")["id"], "exec": "real",
            "duration_s": secs, "boxes": {"source": "random", "count": 3, "seed": 3}, "remove_at_s": secs / 2}
    t0 = time.time()
    q = QualiSession(lib, spec, "cuda")
    print(f"session built in {time.time() - t0:.1f} s; boxes {len(q.layout['boxes'])}; driver "
          f"{type(q.engine.env.external_drivers[0]).__name__}", flush=True)
    laps, contacts = [], []
    while not q.done:
        for ev in q.step():
            if ev["type"] == "lap":
                laps.append(round(ev["time"], 2))
            elif ev["type"] == "contact":
                contacts.append((round(ev["t"], 1), ev.get("kind"), ev.get("hard")))
            elif ev["type"] in ("boxes_removed", "session_end"):
                print(ev, flush=True)
    print("laps", laps, "contacts", contacts, flush=True)
    print("result", {k: v for k, v in q.result().items() if k in ("best_lap", "laps", "best_streak", "dnf")}, flush=True)
    q.close()


if __name__ == "__main__":
    main()
