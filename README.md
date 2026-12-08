# Hermes

Hermes is Hyperion's model for **quick decisions in real life**: the same small choice made again and again,
every few seconds or every few minutes, where an ordinary rule does all right and something that has
learned does better. Each job is a **skill**:

| Skill | What Hermes decides | How often | The ordinary rule it has to beat |
|---|---|---|---|
| `home` | heating and cooling: off, heat or cool, low or high | every 5 minutes | a thermostat: 20-24 °C when someone's home, 16-28 °C when not |
| `battery` | a home battery with solar panels: hold, store the sun, charge from the grid, power the house, sell | every 15 minutes | store spare sun, use the battery when the house needs more than the sun gives |
| `robot` | a robot (or drone) crossing a busy room, round a table, to its goal: stop or one of 8 directions | 10 times a second | straight at the goal |
| `sorting` | a sorting line: each parcel to bin A, B, chute C, reject it, or a person | every parcel | trust the label; reject if the dent sensor says so |
| `lander` | landing a little spaceship on a pad (Hermes's first skill) | 20 times a second | a hand-tuned controller |
| `ev` (new with Nyx) | charging an electric car by the time it leaves: wait, charge slow, charge fast | every 15 minutes | an off-peak timer: full speed from 11 pm to 7 am |
| `building` (new with Nyx) | an office building's heating and cooling, four zones on one plant, with a charge for the day's highest draw: off, fans, heat or cool, normal or strong | every 5 minutes | a building thermostat: 20.5-23.5 °C while people are in, full power |

The same skills serve a person and a company: one house or one car, or a whole building (and, through the API,
a fleet of batteries or cars at once: every decision is one row of a batch).

Every skill has a **safety shield**: plain rules, written as code, that always win over Hermes. It can't let a
home freeze or bake, run the battery below its backup reserve, drive closer than 0.75 m to a person, or send
anything fragile down the chute. The shield counts every time it had to step in.

## How Hermes is different

- **It starts as the ordinary rule.** A new pilot first copies the rule (a few seconds of ordinary training on
  your computer), so it's as good as the rule on day one, and learning only has to find where to do better.
- **It's scored in real life's units**: dollars and uncomfortable degree-hours for a home, the bill and what's
  left for the morning for a battery, % reached and % bumped for a robot, parcels handled right and damaged
  parcels sent on for a sorting line. You can see exactly what you'd gain.
- **Safety is rules, not learning.** The shield isn't learned, so it can't be learned away.
- **It runs entirely on Hyperion, in int8**: three multiplies with Hyperion's own ReLU and rounding between
  them, with no floats and no operating system (`fly.py --chip`).
- **It keeps learning on your desk.** It learns with forward passes only (evolution strategies), which is exactly
  what Hyperion does, so it can carry on learning on the Arty, in worlds made like your own home, your own
  battery, your own line (`--like`). Your settings never leave your desk.

On worlds they never trained on (128 of each), after a short run on this computer:

| Skill | The ordinary rule | Hermes |
|---|---|---|
| `home` | $2.92 a day, 5.8 uncomfortable degree-hours | $2.40 a day (18% less), 5.3 degree-hours |
| `sorting` | 76% handled right, 3.9 damaged parcels sent on per 200 | 78% right, 1.2 damaged sent on (70% fewer) |
| `robot` | reaches the goal 18% of the time (stuck behind the table) | reaches it 74% of the time (after 50 generations), touching nobody in 97% |
| `battery` | score -1.0 (empties the battery by night) | score -0.7 (keeps some for the morning) |

## Step by step

You need Python 3.9 or newer, and numpy.

1. **Get it.** In Terminal (Mac) or PowerShell (Windows):
   ```
   git clone https://github.com/dpatel7-dev/Hermes
   cd Hermes
   python3 -m pip install numpy
   ```
   (On Windows, type `py` instead of `python3`, here and below.)
2. **Check it works** (the tests, about a minute):
   ```
   python3 -m unittest discover -s tests -v
   ```
   Every line should end in `ok`. One says `skipped`: that's the pretend board (step 8).
3. **Train a skill**, with Hyperion's maths on this computer:
   ```
   python3 train.py --skill home
   ```
   First it copies the ordinary rule (`agrees on 96% of moves`), then every 25 generations it prints the
   pilot's score next to the rule's, in dollars and degrees. Stop it with Ctrl+C; carry on with
   `python3 train.py --skill home --resume`. It saves to `runs/hermes/home.npz`. The others: `--skill battery`,
   `--skill robot`, `--skill sorting`, `--skill lander`.
4. **See how it does**, against the rule, on worlds it never saw:
   ```
   python3 fly.py --skill home
   python3 fly.py --skill robot --ahead 20
   ```
   `--ahead 20` makes it think 20 steps ahead before every move (slower; never worse).
5. **Make it like yours.** Copy `examples/my-home.json` and put in your own numbers (how fast your home cools,
   when you leave and get back, your peak price; `[low, high]` means "somewhere in between"). Then:
   ```
   python3 fly.py --skill home --like my-home.json
   python3 train.py --skill home --resume --like my-home.json --generations 700
   ```
   There's `examples/my-battery.json` and `examples/my-sorting-line.json` too.
6. **Use it for real.** For a home or a battery, `hermes/live.py` turns today's readings into a decision (and
   why), for Home Assistant or a little script:
   ```python
   from hermes.live import Home
   home = Home('runs/hermes/home.npz')
   print(home.decide(inside=19.2, outside=3.0, someone_home=True, minutes_until_home=0,
                     price=0.13, price_soon=0.36, hour=17.5))
   ```
   It says what to do, whether the shield changed it, and the scores of every choice.
7. **All on Hyperion, in int8.**
   ```
   python3 fly.py --skill home --chip
   python3 fly.py --skill home --chip --backend board
   python3 fly.py --skill home --export home-int8.json
   ```
8. **The pretend board and the real one.** Put `hyperion-hardware` next to this folder, then
   `--backend fake` (the pretend board) or `--backend board` (the Arty, over USB) work for any command here.
9. **Train the base somewhere faster, then specialise on the Arty.** `hyperion-model-training` trains every
   skill on a faster computer (a mini PC or a RunPod CPU pod) and gives you `hermes-home.npz`. Put it in
   `runs/hermes/` and carry on, on the Arty, in homes like yours:
   ```
   python3 train.py --skill home --resume --backend board --like my-home.json --pairs 8 --worlds 8 --generations 700
   ```

## Where the multiplies happen

| `--backend` | What does the multiplies |
|---|---|
| `numpy` (the default) | Hyperion's maths on this computer: int8 in, int32 out, **exactly** what the chip gives |
| `fake` | the real command stream, answered by the pretend board in `hyperion-hardware/host` |
| `board` | the real Arty A7-100T, over USB |
| `float` | no Hyperion: ordinary float maths, to compare against |

`numpy`, `fake` and `board` give the same numbers bit for bit, so a run can start on one and carry on on
another with `--resume`. Every run ends by saying how long the same multiplies would take on the Arty.

## The files

- `hermes/skills.py`: the worlds (home, battery, robot, sorting, lander, ev, building), their shields and their rules
- `hermes/imitate.py`: copying the rule first
- `hermes/es.py`: evolution strategies (learning with forward passes only)
- `hermes/policy.py`: the pilot, and its int8 version for Hyperion
- `hermes/plan.py`: thinking ahead
- `hermes/live.py`: real readings in, a decision out
- `train.py`, `fly.py`: training a skill, and seeing how it does
- `examples/`: settings to make the worlds like yours
- `SPEC.md`: the exact sizes, numbers and costs
- `hyperion_engine.py`: where the multiplies go (the same file is in Kepler, Orion and Phaethon)
