# flight-sim

Vehicle flight simulation for WISP rockets. Formerly `Flight-Calculator`.

Currently a 1D vertical flight model (`Main_Flight_Calculator.py`): layered ISA atmosphere,
Mach- and altitude-dependent drag, constant thrust and mass flow during the burn, and sweeps of
apogee vs burn time, thrust and dry mass. A 6DOF model is planned.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe Main_Flight_Calculator.py
```

No rocketcea is needed here (it left with the engine scripts), so any recent Python 3 works.

## Where did the engine scripts go?

The engine and system-pressure scripts that used to live here (`FlamingoModel.py`,
`HB engine CEA.py`, `HB engine CoolProp (documentation).py`, `Spaceshot engine CEA.py`) moved to
the [system-model](https://github.com/wisconsinspaceprogram/system-model) repo:

- verbatim copies are in `legacy/flight_calculator/`;
- their functionality is ported to `physics/engine_performance.py` / `run_engine.py`, and the
  nodal fluids model replaces `FlamingoModel.py`.

They are also still in this repo's git history, up to commit `cc6cd52`.

system-model also has a port of this 1D flight model (`flight/`) that flies the blowdown
thrust curve, so fluids and vehicle performance can run together. Its `outputs/blowdown.csv`
gives thrust and mass flow vs time, which this repo can use as a thrust curve.
