"""replay.py iterations.jsonl: time.rs's rules replayed over measured iterations.

For each position and each plan size B (basic plan), the loop runs as in
search.rs: after each finished depth, stop if past soft, or if the next depth
is predicted not to fit before soft; a started depth that doesn't finish before
hard is cut off there (its time is wasted). Predictions are compared at the
same average time used (soft scale adjusted), by the depth they finish.
"""
import json, math, sys
runs = [json.loads(l)['iterations'] for l in open(sys.argv[1])]
runs = [r for r in runs if len(r) >= 3]

def geo(its, d):            # current rule: geometric mean node growth from depth 1
    n1, nd = its[0][2], its[d][2]
    return (max(nd, 1) / max(n1, 1)) ** (1 / max(d, 1))
def last(its, d):           # last ratio only
    return max(its[d][2], 1) / max(its[d - 1][2], 1)
def recent3(its, d):        # geometric mean of the last 3 ratios
    k = min(3, d); return (max(its[d][2], 1) / max(its[d - k][2], 1)) ** (1 / k)
def worst(its, d):          # the larger of the long and short views
    return max(geo(its, d), last(its, d))
RULES = {'current (mean from depth 1)': geo, 'last step': last, 'last 3 steps': recent3, 'larger of current, last': worst}

def play(its, B, soft_scale, hard_scale, rule):
    soft, hard = soft_scale * B, hard_scale * B
    if its[-1][1] < hard: return None          # this run didn't reach the hard limit: no answer
    for d in range(len(its) - 1):
        elapsed = its[d][1]
        step = its[d][1] - (its[d - 1][1] if d else 0)
        if elapsed >= soft or (d > 0 and elapsed + step * rule(its, d) > soft):
            return elapsed, its[d][0], 0.0, False
        if its[d + 1][1] > hard:
            return hard, its[d][0], hard - elapsed, True
    return None

def summary(rule, soft_scale, hard_scale, plans):
    used = depth = wasted = hits = n = 0
    for its in runs:
        for B in plans:
            r = play(its, B, soft_scale, hard_scale, rule)
            if r is None: continue
            u, dd, w, h = r
            used += u / B; depth += dd; wasted += w / B; hits += h; n += 1
    return used / n, depth / n, wasted / n, hits / n, n

plans = [40, 80, 150, 300, 600, 1000]   # ms: about 8+0.08 up to 40+0.4 and beyond
base = summary(geo, 1.6, 3.0, plans)
print(f'positions {len(runs)}; plans {plans} ms')
print(f"{'rule':<30}{'hard':>5}{'soft':>6}{'time/plan':>10}{'depth':>7}{'wasted':>8}{'cut off':>8}")
print(f"{'now: ' + list(RULES)[0]:<30}{3.0:>5}{1.6:>6}{base[0]:>10.3f}{base[1]:>7.3f}{base[2]:>8.3f}{100*base[3]:>7.1f}%")
for hard in (3.0, 2.5, 2.0, 1.8, 1.6):
    for name, rule in (RULES.items() if hard >= 2.0 else [(list(RULES)[0], geo)]):
        lo, hi = 0.5, 4.0               # find the soft scale that uses the same time as now
        for _ in range(30):
            mid = (lo + hi) / 2
            if summary(rule, mid, hard, plans)[0] < base[0]: lo = mid
            else: hi = mid
        s = summary(rule, (lo + hi) / 2, hard, plans)
        print(f"{name:<30}{hard:>5}{(lo+hi)/2:>6.2f}{s[0]:>10.3f}{s[1]:>7.3f}{s[2]:>8.3f}{100*s[3]:>7.1f}%")
