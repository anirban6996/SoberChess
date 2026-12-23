"""think_times.py games.pgn: each engine move's time against the plan it had.

Rebuilds both clocks from the PGN's move times (fastchess: {score/depth 1.234s}),
then works out time.rs's plan for that move: basic = usable/30 + 3/4 inc,
soft = 1.6 basic, hard = 3 basic (capped at half the clock).
"""
import re, sys, statistics
TC = re.compile(r'\[TimeControl "([\d.]+)\+([\d.]+)"\]')
MOVE = re.compile(r'\{([^}]*)\}')
OVERHEAD = 0.03
ratios, over_soft, games, moves, worst = [], 0, 0, 0, []
text = open(sys.argv[1]).read()
for game in text.split('[Event ')[1:]:
    m = TC.search(game)
    if not m: continue
    base, inc = float(m.group(1)), float(m.group(2))
    clock = [base, base]
    side = 0
    games += 1
    for c in MOVE.findall(game.split('\n\n', 1)[1]):
        t = re.search(r'([\d.]+)s\s*$', c.strip())
        if c.strip() == 'book' or not t:
            side ^= 1; continue
        t = float(t.group(1))
        usable = max(clock[side] - OVERHEAD, 0.001)
        basic = min(usable / 30 + inc * 0.75, usable / 2)
        hard = min(3 * basic, usable / 2)
        ratios.append(t / basic); moves += 1
        worst.append((t / basic, t, clock[side], games))
        clock[side] += inc - t
        side ^= 1
r = sorted(ratios)
q = lambda p: r[min(int(p * len(r)), len(r) - 1)]
print(f'{games} games, {moves} engine moves')
print('time / basic plan: median %.2f, 90%% %.2f, 99%% %.2f, max %.2f' % (q(.5), q(.9), q(.99), r[-1]))
for x in (1.0, 1.6, 2.0, 2.5, 2.9):
    n = sum(v > x for v in r)
    print(f'  moves over {x:.1f} x basic: {n} ({100 * n / moves:.2f}%)')
# share of the whole clock spent in the time over 2 x basic
spent = sum(v for v in r)
extra = sum(v - 2 for v in r if v > 2)
print(f'time spent beyond 2 x basic: {100 * extra / spent:.1f}% of all thinking time')
