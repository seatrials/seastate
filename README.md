# seastate

The wind, sea, current and sky shared by the seatrials environments, so that a squall in one is the same squall in another.

- [sailrl](https://github.com/seatrials/sailrl) races sailboats in it.
- [pelorus](https://github.com/seatrials/pelorus) navigates a powerboat through it.

```python
import numpy as np
from seastate import Day

day = Day(wind="analytical", waves="spectral", current="tidal", weather="random")
day.reset(np.random.default_rng(0))

for _ in range(600):
    day.advance(0.05)                       # the air and the water move
    day.step(0.05)                          # the sky changes, and may bring a squall
    u, v = day.wind_at(10.0, 200.0)         # m/s, east and north
    sea = day.waves.sample(10.0, 200.0)     # height, slope and the water's own motion
    print(day.conditions.describe())
```

`weather` is `"random"`, a preset, or your own `Conditions`. The presets are `clear`, `morning`, `golden`, `dusk`, `night`,
`hazy`, `overcast`, `fog`, `rain` and `squall`.

## What acts on what

| | effect |
|---|---|
| wind → sea | the waves are sized from the wind and the distance it has blown over, and never steeper than waves can be |
| wind → clouds | they drift downwind, half as fast again as the wind at the surface |
| wind → sky | windier days tend to be darker, hazier and wetter, with plenty of exceptions |
| stormy day → sea, wind | a bigger, older sea, often with a swell; stronger puffs |
| cloud → rain | rain falls only from a dark, nearly full cover |
| rain → visibility | the harder it rains, the less far you see |
| rain → sea | flattens the short waves |
| squall → everything | dark cloud, a gust front, stronger wind and a shift, and then the rain |

`tests/test_couplings.py` checks each of these, against published relations where there is one.

With `coupled=False` the sky does not affect the wind, and rain does not affect the sea.

## The parts

| module | what |
|---|---|
| `day.py` | `Day`: the parts together, and how they affect one another |
| `wind.py` | puffs, shifts and gust fronts; gridded fields from CFD; any function; the wind shadow of sails |
| `waves.py` | a JONSWAP sea, swell, and boats' wakes |
| `current.py` | none, uniform, tidal, or any function |
| `weather.py` | sun, cloud, visibility and rain; presets, random days, and how a day drifts; colours for renderers |
| `cfd_wind.py` | converts OpenFOAM, VTK, CSV and HDF5 fields to a wind file |

Axes are x east, y north, in metres. Angles are counter-clockwise from east. Wind directions are where it comes from;
wave and current directions are where they go.

## Using it

Depend on a fixed commit, so a change here never changes an environment by surprise:

```toml
dependencies = ["seastate @ git+https://github.com/seatrials/seastate@<commit>"]
```

What the weather does to a boat stays in each environment. Boats themselves are in
[onedesign](https://github.com/seatrials/onedesign).

These modules came from sailrl at commit `56c9b1a`. Their earlier history is there, and `sailrl#32` in a comment means that issue.
