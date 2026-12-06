# Hermes

Hermes is Hyperion's model for **fast decisions**: a pilot that lands a little spaceship on a pad. Every
step it looks at where the lander is and how it's moving, and picks one of four things: nothing, the main
engine, turn left, or turn right. A good landing is on the pad, slow, and upright.

It's written to **train on Hyperion**. The pilot is three matrix multiplies with ReLU between them, and
it learns by **evolution strategies**: each generation, a crowd of slightly different pilots fly the
same landers, and the pilot moves towards the ones that did best. That needs no backpropagation, only the
pilot looking at landers, which is exactly Hyperion's job (one multiply per layer for a whole batch of landers).

When it's trained, the whole pilot can run **on Hyperion by itself**: int8 weights, and Hyperion's own
ReLU and rounding between the layers (`fly.py --chip`).

## Where the multiplies happen

| `--backend` | What does the multiplies | Speed |
|---|---|---|
| `numpy` (the default) | Hyperion's maths on this computer: int8 in, int32 out, **exactly** what the chip gives | fast |
| `fake` | the real command stream, answered by the pretend board in `hyperion-hardware/host` | slow |
| `board` | the real Arty A7-100T, over USB | the USB link is the slow part |
| `float` | no Hyperion: ordinary float maths, to compare against | fast |

`numpy`, `fake` and `board` give the same numbers bit for bit (the tests check it), so a run can start
on one and carry on on another with `--resume`. At the end of every run it says how long the same
multiplies would take on the Arty.

## Step by step

You need Python 3.9 or newer, and numpy.

1. **Get it.** In Terminal (Mac) or PowerShell (Windows):
   ```
   git clone https://github.com/dpatel7-dev/Hermes
   cd Hermes
   ```
2. **Get numpy**, once:
   ```
   python3 -m pip install numpy
   ```
   (On Windows, type `py` instead of `python3`, here and below.)
3. **Check it works** (the tests, about 10 seconds):
   ```
   python3 -m unittest discover -s tests -v
   ```
   Every line should end in `ok`. The one that says `skipped` is the pretend board: step 7 turns it on.
4. **Train it**, with Hyperion's maths on this computer:
   ```
   python3 train.py
   ```
   Every 50 generations it prints the crowd's average score, the pilot's score, and how many of 128 new
   landers it landed. It usually lands every one of them after 200 to 300 generations (a few minutes).
   It saves to `runs/hermes/` as it goes. Stop it with Ctrl+C; carry on with `python3 train.py --resume`.
5. **Watch it fly:**
   ```
   python3 fly.py
   python3 fly.py --draw landings.svg
   ```
   Open `landings.svg` in a browser: each line is a lander's path, green if it landed.
6. **Harder: wind.** Train with gusts (`python3 train.py --wind 0.3`), or let it think ahead:
   ```
   python3 fly.py --wind 0.8
   python3 fly.py --wind 0.8 --ahead 60
   ```
   Thinking ahead tries all four moves before every step and plays each one forward with the pilot, so
   it's never worse than the pilot alone, and it saves landings the pilot would lose.
7. **The pretend board.** Put `hyperion-hardware` next to this folder:
   ```
   cd ..
   git clone https://github.com/dpatel7-dev/hyperion-hardware
   cd Hermes
   python3 train.py --backend fake --generations 2 --every 1 --out runs/fake
   ```
8. **All on Hyperion, in int8.** This makes the int8 pilot and flies with nothing but Hyperion's maths:
   ```
   python3 fly.py --chip
   python3 fly.py --chip --backend board
   python3 fly.py --export hermes-int8.json
   ```
   `hermes-int8.json` is the int8 pilot: its weights, and the shift after each layer.

## Options

`python3 train.py --help` lists them all. The useful ones:

- `--generations 2000`: how long
- `--pairs 16 --landers 24`: how big the crowd is, and how many landers each one flies
- `--sigma 0.1 --lr 0.03`: how far the crowd is spread, and how far the pilot moves each generation
- `--wind 0.3`: gusts

## The files

- `hyperion_engine.py`: where the multiplies go (the same file is in Kepler and Orion)
- `hermes/lander.py`: the lander, many at once
- `hermes/policy.py`: the pilot, and its int8 version for Hyperion
- `hermes/es.py`: evolution strategies
- `hermes/plan.py`: thinking ahead
- `train.py`, `fly.py`: training it, and watching it
- `tests/`: the checks (`.github/workflows/tests.yml` runs them on GitHub after every push)
