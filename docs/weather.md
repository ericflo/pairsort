# Weather: rank tomorrow before it happens

> **Ground truth:** what actually happens at each city's main airport on the target day: the highest air temperature
> in the routine METAR weather reports, and the number of hourly reports mentioning rain, drizzle, showers or
> thunderstorms (aviationweather.gov). The judges' predictions are **committed to git before the day starts in any
> time zone**, so the commit timestamp proves they came first.

This eval repeats every day. The judges see each of ~35 cities with its most recent *observed* day (never a
forecast) and rank them by tomorrow's high and tomorrow's rain. Two baselines are scored the same way but never
shown to judges: a numerical weather model (Open-Meteo) and "tomorrow = today".

## Results (2026-09-24, 35 cities)

Predictions were committed on **2026-09-23 at 05:26 UTC** and resolved against airport METAR reports on
**2026-09-25 at 13:38 UTC** (`examples/data/weather/2026-09-24/resolved.json`):

![Weather eval 2026-09-24](figures/weather_eval.png)

| judge / baseline | tomorrow's high (τ / pairs right) | tomorrow's rain (τ / pairs right) |
|---|---|---|
| *baseline: Open-Meteo numerical forecast* | **+0.864** (93.8%) | **+0.671** (88.9%) |
| *baseline: persistence (tomorrow = today)* | +0.739 (87.7%) | +0.198 (64.0%) |
| **Gemma 4 31B** | +0.727 (86.9%) | +0.319 (69.5%) |
| **Jev (`typesafe/jev-1.13`)** | +0.717 (86.4%) | +0.298 (68.3%) |
| **DeepSeek V4.1 Flash** | +0.704 (85.7%) | +0.277 (67.0%) |
| **Nemotron 3.5 Lightning** | +0.690 (85.0%) | +0.208 (62.7%) |

Every judge beat the persistence baseline on tomorrow's rain (+0.21 to +0.32 vs +0.20) using only yesterday's observed weather, while trailing the physical Open-Meteo numerical forecast model as expected.

## Run a new round

```bash
python examples/weather_eval.py predict --date YYYY-MM-DD   # at least a day ahead; then commit immediately
python examples/weather_eval.py resolve                     # after the day ends everywhere (the Action does this)
python examples/weather_eval.py plots
```

---

← [Cross-lingual](crosslingual.md) · [Evaluation](evaluation.md) → · [All docs](guide.md)
