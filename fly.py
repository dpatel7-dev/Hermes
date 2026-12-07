"""See how Hermes does at a skill, against the ordinary rule, on worlds it never trained on.

    python3 fly.py --skill home                   # heating and cooling: dollars spent, degrees off
    python3 fly.py --skill battery                # the battery and solar: the day's bill
    python3 fly.py --skill robot --ahead 20       # thinking 20 steps ahead before every move (slower, safer)
    python3 fly.py --skill sorting --chip         # the pilot in int8: every multiply, ReLU and rounding on Hyperion
    python3 fly.py --skill lander --draw landings.svg
    python3 fly.py --skill home --export home-int8.json    # the int8 pilot, to run on the board by itself
"""
import argparse
import json
import os

import hyperion_engine
from hermes.lander import PAD
from hermes.plan import plan_act
from hermes.policy import Pilot, chip_act, export
from hermes import skills
from hermes.skills import SKILLS, run


def draw(paths, landed, path):
    """An SVG of landers' flights: the ground, the pad, and each path (green if it landed)."""
    W, H, sx, sy = 900, 520, 180, 200

    def pt(x, y):
        return '%.1f,%.1f' % (W / 2 + x * sx, H - 40 - y * sy)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" style="background:#0b0d18">' % (W, H),
           '<line x1="0" y1="%d" x2="%d" y2="%d" stroke="#56565e" stroke-width="2"/>' % (H - 40, W, H - 40),
           '<rect x="%.1f" y="%d" width="%.1f" height="6" fill="#f2c14e"/>' % (W / 2 - PAD * sx, H - 40, 2 * PAD * sx)]
    for i in range(len(paths[0])):
        pts = ' '.join(pt(p[i][0], max(p[i][1], 0)) for p in paths)
        out.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2" stroke-opacity=".85"/>' % (pts, '#5fe3c0' if landed[i] else '#ff7aa8'))
    out.append('</svg>')
    open(path, 'w').write('\n'.join(out))


def main(argv=None):
    ap = hyperion_engine.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('--skill', choices=sorted(SKILLS), default='home')
    ap.add_argument('--like', metavar='JSON', help='make every world like yours (see examples/my-home.json): specialise to it')
    ap.add_argument('--model', help='the pilot (runs/hermes/SKILL.npz if left out)')
    ap.add_argument('-n', type=int, default=200, help='how many worlds')
    ap.add_argument('--ahead', type=int, default=0, help='think this many steps ahead before every move')
    ap.add_argument('--chip', action='store_true', help='the int8 pilot: everything on Hyperion')
    ap.add_argument('--wind', type=float, default=0.0)
    ap.add_argument('--draw', metavar='SVG', help='(the lander) a picture of 12 of the flights')
    ap.add_argument('--export', metavar='JSON')
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args(argv)
    if args.like:
        import json
        skills.set_like(json.load(open(args.like)))
    path = args.model or os.path.join('runs', 'hermes', args.skill + '.npz')
    if not os.path.exists(path):
        raise SystemExit('There\'s no %s yet. Train it first: python3 train.py --skill %s' % (path, args.skill))
    pilot, extra = Pilot.load(path)
    eng = hyperion_engine.from_args(args)
    print('Hermes, %s, from generation %s (trained on %s)' % (args.skill, extra.get('generation', '?'), extra.get('backend', '?')))
    chip = export(pilot, hyperion_engine.Engine('numpy'), skill=args.skill) if (args.chip or args.export) else None
    if args.export:
        json.dump(dict(chip, skill=args.skill), open(args.export, 'w'))
        print('saved the int8 pilot to %s (shifts %s)' % (args.export, [l['shift'] for l in chip['layers']]))
    if args.chip:
        how, decide = 'Hermes, int8, all on Hyperion', lambda obs, env: chip_act(eng, chip, obs)
    elif args.ahead:
        how, decide = 'Hermes, thinking %d steps ahead' % args.ahead, lambda obs, env: plan_act(pilot, eng, env, args.ahead)
    else:
        how, decide = 'Hermes', lambda obs, env: pilot.act(eng, obs)
    paths = []

    def keep(obs, env):
        if args.draw:
            paths.append(env.s[:12, :2].copy())
        return decide(obs, env)
    mine = run(args.skill, keep, n=args.n, seed=args.seed, wind=args.wind)
    rule = run(args.skill, SKILLS[args.skill].rule, n=args.n, seed=args.seed, wind=args.wind)
    for name, env in ((how, mine), ('the ordinary rule', rule)):
        print('  %-34s score %7.1f   %s   (the shield stepped in %d times)' % (
            name, env.result().mean(), ', '.join('%s %.2f' % kv for kv in env.report().items()), env.overrides))
    if args.draw and args.skill == 'lander':
        draw(paths, mine.landed[:12], args.draw)
        print('drew 12 of them: %s' % args.draw)
    print(eng.report())
    eng.close()


if __name__ == '__main__':
    main()
