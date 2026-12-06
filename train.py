"""Train Hermes's pilot to land, with every one of the pilot's multiplies on Hyperion.

    python3 train.py                                  # Hyperion's maths on this computer (numpy): the quick way
    python3 train.py --backend fake --generations 3   # a few generations through the pretend board
    python3 train.py --backend board --resume         # carry on, on the real Arty
    python3 train.py --wind 0.3                       # with gusts of wind (harder)

It saves to runs/hermes/ (last.npz, and best.npz whenever more of its landers land), and prints how it's going.
"""
import argparse
import os
import time

import numpy as np

import hyperion_engine
from hermes.es import ES
from hermes.lander import fly
from hermes.policy import Pilot


def check(pilot, eng, n=128, wind=0.0, seed=10 ** 6):
    env = fly(lambda obs, env: pilot.act(eng, obs), n=n, seed=seed, wind=wind)
    return float(env.result().mean()), float(env.landed.mean())


def main(argv=None):
    ap = hyperion_engine.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('--generations', type=int, default=2000)
    ap.add_argument('--pairs', type=int, default=16, help='pilots in each generation, in pairs (16 pairs = 32 pilots)')
    ap.add_argument('--landers', type=int, default=24, help='landers each pilot flies, each generation')
    ap.add_argument('--sigma', type=float, default=0.1, help='how far the pilots are nudged')
    ap.add_argument('--lr', type=float, default=0.03, help='how far the pilot moves towards the good nudges')
    ap.add_argument('--wind', type=float, default=0.0)
    ap.add_argument('--every', type=int, default=50, help='check and save every this many generations')
    ap.add_argument('--out', default='runs/hermes')
    ap.add_argument('--resume', action='store_true', help='carry on from OUT/last.npz')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    eng = hyperion_engine.from_args(args, seed=args.seed)
    last = os.path.join(args.out, 'last.npz')
    pilot, start, best = Pilot(seed=args.seed), 0, -1.0
    es = ES(pilot, args.pairs, args.sigma, args.lr, seed=args.seed)
    if args.resume and os.path.exists(last):
        pilot, extra = Pilot.load(last)
        es = ES(pilot, args.pairs, args.sigma, args.lr, seed=args.seed + extra.get('generation', 0))
        if os.path.exists(last + '.es.npz'):
            es.load_state(np.load(last + '.es.npz'))
        start, best = extra.get('generation', 0), extra.get('best', -1.0)
        print('carrying on from generation %d' % start)
    print('Hermes: a pilot with %d weights, %d pilots a generation, %d landers each; on %s'
          % (pilot.flat().size, 2 * args.pairs, args.landers, args.backend))
    t0, seen = time.time(), []
    for g in range(start, args.generations):
        seen.append(es.generation(eng, args.landers, seed=args.seed * 100003 + g, wind=args.wind))
        if (g + 1) % args.every == 0 or g + 1 == args.generations:
            score, landed = check(pilot, eng, wind=args.wind)
            print('generation %5d  crowd %6.1f  pilot %6.1f  lands %3d%%  (%.0fs)' % (
                g + 1, float(np.mean([s for s, _ in seen])), score, round(landed * 100), time.time() - t0), flush=True)
            seen = []
            extra = {'generation': g + 1, 'best': max(best, landed), 'backend': args.backend, 'wind': args.wind}
            pilot.save(last, extra)
            np.savez(last + '.es.npz', **es.state())
            if landed > best:
                best = landed
                pilot.save(os.path.join(args.out, 'best.npz'), extra)
    print(eng.report())
    eng.close()


if __name__ == '__main__':
    main()
