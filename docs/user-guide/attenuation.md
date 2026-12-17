---
icon: lucide/trending-down
---

# Attenuation

Soft tissue absorbs ultrasound: the amplitude drops by `α₀·f^y` dB per cm of path, so
the loss grows with depth and with frequency, and the high frequencies of a pulse fade
first. eSDIva multiplies the lossless spectrum by a causal power-law transfer function
(absorption plus its dispersion phase, referenced so the speed at `fc` is your `c`). It
works the same in `Emission` and `Reception`, with every SIR method.

| Parameter | Meaning |
|-----------|---------|
| `alpha0` | `α₀` in dB/(MHz`^y`·cm); `None` (default) = water, no loss |
| `freq_power` | Exponent `y` (default 1.0; soft tissue 1.0–1.3) |
| `fast_attenuation` | Emission only: path from the transducer centre (`True`, default) or from each element (`False`, better in the near field) |

## Emission

The path runs from the transducer to each field point.

```python
from esdiva.emission import Emission

sim = Emission(tx, fs=100e6, excitation=pulse, alpha0=0.5, freq_power=1.0)
p, coords = sim(field_points)
```

## Reception

The echo goes out and back: the path is transducer centre → scatterer → each receive
element. Deep echoes come back weaker and lower in frequency, which is why scanners
apply time-gain compensation.

```python
from esdiva.reception import Reception

sim = Reception(tx, rx, fs=100e6, excitation=pulse, alpha0=0.5, freq_power=1.0)
rf, coords = sim.pulse_echo_rf(scatterer_pos_mm, scatterer_amp)
```

## Example

[Learn 14](../examples/learn/14_attenuation.md) compares the on-axis peak of a focused
pulse in water and in tissue. The loss follows the line `−α₀·fc^y·z`, and deep down a
little less: the surviving pulse is centred below `fc`.

![On-axis peak pressure, water vs tissue](../examples/expected/learn/14_attenuation_1.png)

Full signatures: [API → Emission](../api/emission.md) ·
[API → Reception](../api/reception.md).
