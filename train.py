"""Train one of Hermes's skills, with every one of the pilot's multiplies on Hyperion.

    python3 train.py --skill home                      # heating and cooling a home
    python3 train.py --skill battery                   # a home battery with solar panels
    python3 train.py --skill robot                     # a robot crossing a room of moving people
    python3 train.py --skill sorting                   # a sorting line of parcels
    python3 train.py --skill lander                    # landing a spaceship
    python3 train.py --skill home --backend board      # on the real Arty
    python3 train.py --skill home --resume             # carry on (from a run here, or from RunPod's hermes-home.npz)
    python3 train.py --skill home --resume --like examples/my-home.json --backend board --generations 700
                                                       # specialise: carry on, on the Arty, in homes like yours

A new pilot first copies the skill's ordinary rule (a few seconds of ordinary training on this computer), so
it starts as good as the rule; then evolution (only forward passes: Hyperion's multiplies) finds where it
can do better. It saves to runs/hermes/ (SKILL.npz, the best so far, and SKILL-last.npz), and prints how it's
going: the crowd's score, the pilot's, and the ordinary rule's on the same worlds (to beat), with what they mean.
"""
import argparse
import os
import time

import numpy as np

import hyperion_engine
from hermes.es import ES
from hermes.imitate import imitate
from hermes.policy import Pilot
from hermes import skills
from hermes.skills import SKILLS, run, sizes


def check(pilot, eng, skill, n=128, wind=0.0, seed=10 ** 6):
    env = run(skill, lambda obs, env: pilot.act(eng, obs), n=n, seed=seed, wind=wind)
    return float(env.result().mean()), env.report()


def main(argv=None):
    ap = hyperion_engine.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('--skill', choices=sorted(SKILLS), default='home')
    ap.add_argument('--like', metavar='JSON', help='make every world like yours (see examples/my-home.json): specialise to it')
    ap.add_argument('--generations', type=int, default=600)
    ap.add_argument('--pairs', type=int, default=16, help='pilots in each generation, in pairs (16 pairs = 32 pilots)')
    ap.add_argument('--worlds', '--landers', type=int, default=24, dest='worlds', help='worlds each pilot tries, each generation')
    ap.add_argument('--sigma', type=float, default=0.05, help='how far the pilots are nudged')
    ap.add_argument('--blank', action='store_true', help="don't copy the ordinary rule first: start from random")
    ap.add_argument('--lr', type=float, default=0.03, help='how far the pilot moves towards the good nudges')
    ap.add_argument('--wind', type=float, default=0.0, help='gusts (the lander)')
    ap.add_argument('--every', type=int, default=25, help='check and save every this many generations')
    ap.add_argument('--out', default='runs/hermes')
    ap.add_argument('--resume', action='store_true', help='carry on from OUT/SKILL-last.npz (or OUT/hermes-SKILL.npz from RunPod)')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args(argv)
    if args.like:
        import json
        skills.set_like(json.load(open(args.like)))

    os.makedirs(args.out, exist_ok=True)
    eng = hyperion_engine.from_args(args, seed=args.seed)
    last, best_path = os.path.join(args.out, args.skill + '-last.npz'), os.path.join(args.out, args.skill + '.npz')
    pilot, start, best = Pilot(sizes(args.skill), seed=args.seed), 0, -np.inf
    es = ES(pilot, args.pairs, args.sigma, args.lr, seed=args.seed, skill=args.skill)
    resumed = False
    if args.resume:
        src = next((p for p in (last, os.path.join(args.out, 'hermes-%s.npz' % args.skill)) if os.path.exists(p)), None)
        if src:
            resumed = True
            pilot, extra = Pilot.load(src)
            es = ES(pilot, args.pairs, args.sigma, args.lr, seed=args.seed + extra.get('generation', 0), skill=args.skill)
            if os.path.exists(src + '.es.npz'):
                es.load_state(np.load(src + '.es.npz'))
            start, best = extra.get('generation', 0), extra.get('best', -np.inf)
            print('carrying on from %s (generation %d)' % (src, start))
    if resumed and args.like:
        # worlds like yours are a new test: the best so far is how it does in them now
        best, rep = check(pilot, eng, args.skill, wind=args.wind)
        pilot.save(best_path, {'generation': start, 'best': best, 'backend': args.backend, 'skill': args.skill, 'like': skills.LIKE})
        print('in worlds like yours it starts at %.1f: %s' % (best, ', '.join('%s %.2f' % kv for kv in rep.items())))
    if not resumed and not args.blank:
        imitate(pilot, args.skill, seed=args.seed, wind=args.wind)
        es = ES(pilot, args.pairs, args.sigma, args.lr, seed=args.seed, skill=args.skill)
        score, rep = check(pilot, eng, args.skill, wind=args.wind)
        best = score
        pilot.save(best_path, {'generation': 0, 'best': score, 'backend': args.backend, 'skill': args.skill})
        print('the copy scores %.1f: %s' % (score, ', '.join('%s %.2f' % kv for kv in rep.items())))
    env = run(args.skill, SKILLS[args.skill].rule, n=128, seed=10 ** 6, wind=args.wind)
    rule_score, rule_rep = float(env.result().mean()), env.report()
    print('Hermes, %s: a pilot with %d weights, %d pilots a generation, %d worlds each; on %s' % (
        args.skill, pilot.flat().size, 2 * args.pairs, args.worlds, args.backend))
    print('the ordinary rule scores %.1f: %s' % (rule_score, ', '.join('%s %.2f' % kv for kv in rule_rep.items())))
    t0, seen = time.time(), []
    for g in range(start, args.generations):
        seen.append(es.generation(eng, args.worlds, seed=args.seed * 100003 + g, wind=args.wind))
        if (g + 1) % args.every == 0 or g + 1 == args.generations:
            score, rep = check(pilot, eng, args.skill, wind=args.wind)
            print('generation %5d  crowd %7.1f  pilot %7.1f  (rule %.1f)  %s  (%.0fs)' % (
                g + 1, float(np.mean([s for s, _ in seen])), score, rule_score, ', '.join('%s %.2f' % kv for kv in rep.items()), time.time() - t0), flush=True)
            seen = []
            extra = {'generation': g + 1, 'best': max(best, score), 'backend': args.backend, 'skill': args.skill, 'rule': rule_score}
            pilot.save(last, extra)
            np.savez(last + '.es.npz', **es.state())
            if score > best:
                best = score
                pilot.save(best_path, extra)
    print(eng.report())
    eng.close()


if __name__ == '__main__':
    main()
