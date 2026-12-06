"""Watch Hermes land: how often it lands, the pilot alone or thinking ahead, and the whole pilot in int8 on Hyperion.

    python3 fly.py                         # 200 landers with the trained pilot
    python3 fly.py --ahead 60 --wind 0.8   # in strong wind, thinking 60 steps ahead before every move (slower, lands more)
    python3 fly.py --chip                  # the pilot exported to int8: every multiply, ReLU and rounding on Hyperion
    python3 fly.py --draw landings.svg     # a picture of 12 of the flights (open it in a browser)
    python3 fly.py --export hermes-int8.json   # save the int8 pilot, to run on the board
"""
import argparse
import json
import os

import hyperion_engine
from hermes.lander import PAD, fly
from hermes.plan import plan_act
from hermes.policy import Pilot, chip_act, export


def draw(paths, landed, path):
    """An SVG of the flights: the ground, the pad, and each lander's path (green if it landed)."""
    W, H, sx, sy = 900, 520, 180, 200

    def pt(x, y):
        return '%.1f,%.1f' % (W / 2 + x * sx, H - 40 - y * sy)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" style="background:#0b0d18">' % (W, H),
           '<line x1="0" y1="%d" x2="%d" y2="%d" stroke="#56565e" stroke-width="2"/>' % (H - 40, W, H - 40),
           '<rect x="%.1f" y="%d" width="%.1f" height="6" fill="#f2c14e"/>' % (W / 2 - PAD * sx, H - 40, 2 * PAD * sx)]
    for i in range(paths.shape[1]):
        pts = ' '.join(pt(x, max(y, 0)) for x, y in paths[:, i, :2])
        out.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2" stroke-opacity=".85"/>' % (pts, '#5fe3c0' if landed[i] else '#ff7aa8'))
    out.append('</svg>')
    open(path, 'w').write('\n'.join(out))


def main(argv=None):
    ap = hyperion_engine.add_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument('--model', default='runs/hermes/best.npz')
    ap.add_argument('-n', type=int, default=200, help='how many landers')
    ap.add_argument('--ahead', type=int, default=0, help='think this many steps ahead before every move')
    ap.add_argument('--chip', action='store_true', help='the int8 pilot: everything on Hyperion')
    ap.add_argument('--wind', type=float, default=0.0)
    ap.add_argument('--draw', metavar='SVG')
    ap.add_argument('--export', metavar='JSON')
    ap.add_argument('--seed', type=int, default=2026)
    args = ap.parse_args(argv)
    if not os.path.exists(args.model):
        raise SystemExit('There\'s no %s yet. Train Hermes first: python3 train.py' % args.model)
    pilot, extra = Pilot.load(args.model)
    eng = hyperion_engine.from_args(args)
    print('Hermes from generation %s (trained on %s)' % (extra.get('generation', '?'), extra.get('backend', '?')))
    chip = export(pilot, hyperion_engine.Engine('numpy')) if (args.chip or args.export) else None
    if args.export:
        json.dump(chip, open(args.export, 'w'))
        print('saved the int8 pilot to %s (shifts %s)' % (args.export, [l['shift'] for l in chip['layers']]))
    if args.chip:
        how = 'int8, all on Hyperion'
        pilot_fn = lambda obs, env: chip_act(eng, chip, obs)   # noqa: E731
    elif args.ahead:
        how = 'thinking %d steps ahead' % args.ahead
        pilot_fn = lambda obs, env: plan_act(pilot, eng, env, args.ahead)   # noqa: E731
    else:
        how = 'the pilot alone'
        pilot_fn = lambda obs, env: pilot.act(eng, obs)   # noqa: E731
    env, paths = fly(pilot_fn, n=args.n, seed=args.seed, wind=args.wind, keep=True)
    print('%s: %d of %d landed (%d%%), mean score %.1f' % (how, env.landed.sum(), args.n, round(100 * env.landed.mean()), env.result().mean()))
    if args.draw:
        draw(paths[:, :12], env.landed[:12], args.draw)
        print('drew 12 of them: %s' % args.draw)
    print(eng.report())
    eng.close()


if __name__ == '__main__':
    main()
