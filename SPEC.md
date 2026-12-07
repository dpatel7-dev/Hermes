# Hermes: the exact specification

## The pilot (one per skill)

A plain network: what it sees → 64 → 64 → a score per action (ReLU between, no biases: the last thing it sees
is always 1, which gives the first layer its bias). It does the action with the highest score; the shield
then has the last word.

| Skill | Sees | Layers | Weights | Multiply-adds per decision | Decides | A world lasts |
|---|---|---|---|---|---|---|
| `home` | 12 | 12 → 64 → 64 → 5 | 5,184 | 5,184 | every 5 min | 288 decisions (a day) |
| `battery` | 12 | 12 → 64 → 64 → 5 | 5,184 | 5,184 | every 15 min | 96 (a day) |
| `robot` | 20 | 20 → 64 → 64 → 9 | 5,952 | 5,952 | every 0.1 s | 300 (30 s) |
| `sorting` | 11 | 11 → 64 → 64 → 5 | 5,120 | 5,120 | every parcel | 200 (a shift) |
| `lander` | 9 | 9 → 32 → 32 → 4 | 1,440 | 1,440 | every 0.05 s | 320 |

What each one sees (all scaled to about -1..1):

- **home**: inside °C, outside °C, how far below 20 °C and above 24 °C (only counted when someone's home),
  someone's home, time until someone's back, price now, price over the next 2 hours, time of day (sin, cos),
  inside minus outside, 1.
- **battery**: how full, solar now, house now, price now, price over the next 4 h, sell price, solar over the
  next 3 h, time of day (sin, cos), highest price left today, house over the next 3 h, 1.
- **robot**: to the goal (x, y, distance), the 3 nearest people (where, how they're moving), the table (where,
  how big), 1.
- **sorting**: the label (one of three, or none), how sure the reader is, no label, weight, weight against
  what's declared, dent sensor, fragile, how busy the person checking is, 1.
- **lander**: position, speed, angle, spin, how high, how far from the pad, 1.

## The shields (always win)

| Skill | Never |
|---|---|
| home | below 12 °C (pipes) or above 31 °C; with someone home, more than 2 °C outside 20-24 without heating or cooling |
| battery | below the 10% backup reserve; charging when full |
| robot | any move that would bring it within 0.75 m of a person in the next 0.4 s (it takes the safe move nearest the goal) |
| sorting | anything fragile down chute C |
| lander | falling fast near the ground without the main engine |

## How each world is scored (higher is better)

- **home**: −(dollars spent) − $0.60 for every degree-hour outside 20-24 °C with someone home.
  Heat pump: 2 or 4 kW, COP 3; prices $0.13, peak (4-9 pm) $0.28-0.42.
- **battery**: −(the bill) − $0.02 per kWh through the battery (wear) − $0.20 per kWh below 30% at midnight
  (empty by morning). 13.5 kWh, 5 kW, 95% each way, 10% reserve; prices $0.11 / $0.20 / $0.38 (night / day / peak).
- **robot**: +100 for reaching the goal, −150 for touching anyone, −0.2 a step, −0.05 a step stopped;
  not there after 30 s: −30 − 5 per metre left. Room 10 × 10 m, 6 people at 0.3-1.1 m/s, robot 1 m/s.
- **sorting**: +1 right bin; −2 wrong bin, −3 if it was damaged; reject: +0.8 if damaged, −1 if not; to a
  person: +0.2, less when the person is swamped (more than 30% of the last 20 parcels).
- **lander**: as in Hermes's first version: landing on the pad, slowly and upright, with fuel left.

## Learning

1. **Copy the rule** (`hermes/imitate.py`): watch the rule in 128 worlds (with 10% random moves, so it sees
   mistakes), then 2 more rounds flying itself while the rule says what it would have done (DAgger).
   Each round: 1,500 steps of Adam, batch 256, learning rate 0.003, cross-entropy, in float64 on the CPU.
   Then the last layer is scaled down until its chosen move has about 80% of the probability (the same
   choices; more trying-out while it learns). A few seconds per skill; it agrees with the rule on 96-99.9%
   of moves.
2. **Evolution strategies** (`hermes/es.py`): each generation, 16 pairs of pilots (each the current pilot
   plus or minus 0.05 × random noise) fly the same 24 worlds; scores become ranks; the step is
   Adam (learning rate 0.03) on the ranked noise. Only forward passes, so every multiply can be Hyperion's.

| | Generations | Pilots × worlds | Multiply-adds a generation (home) | Where | Time |
|---|---|---|---|---|---|
| Base | 600 | 32 × 24 | 1.15 G | a computer (numpy, Hyperion's exact int8 maths) | about 3 s a generation on one core: about 30-60 min |
| Specialise | +100 to +300 | 16 × 8 (`--pairs 8 --worlds 8`) | 0.19 G | the Arty (`--backend board --like your.json`) | about 3.5 min a generation: overnight |

(The Arty's numbers are the engine's own estimate for the USB link: about 1 million multiply-adds a second
when the weights go down the wire with every batch.)

## int8, on Hyperion

`export()` flies 256 worlds with the trained pilot to measure how big the numbers get, then gives: int8
weights per layer, how to turn what it sees into int8, and the shift after each layer (Hyperion's READ does
ReLU, then rounds and shifts back into int8). `fly.py --chip` runs the whole pilot that way; `--export` saves
it as JSON. One decision on the Arty over USB: about 90 ms for home/robot (so 10 a second just fits), 40 ms for
the lander.

## Files a run makes (never committed)

- `runs/hermes/SKILL.npz`: the best pilot (`w0`, `w1`, `w2` float32, `__sizes__`, `__extra__` JSON)
- `runs/hermes/SKILL-last.npz` and `SKILL-last.npz.es.npz`: where it got to, and the optimiser's state, for `--resume`
- From `hyperion-model-training`: `hermes-SKILL.npz` (the same format), read by `--resume`
