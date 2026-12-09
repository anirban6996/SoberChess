#!/usr/bin/env python3
"""Time how long SoberChess takes to answer `go` with various clocks, how fast it
answers `stop`, and how long hash setup takes. Use it before and after a
time-management change.

    scripts/timing.py [engine]      (default: target/release/sober-chess)
"""
import subprocess, time, sys, statistics
E = sys.argv[1] if len(sys.argv) > 1 else "target/release/sober-chess"
p = subprocess.Popen([E], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
def send(s): p.stdin.write(s+"\n"); p.stdin.flush()
def wait(prefix):
    while True:
        l = p.stdout.readline()
        if l.startswith(prefix): return l
send("uci"); wait("uciok")
POS = ["position startpos",
       "position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
       "position fen 8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
       "position fen r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 8"]
def go(cmd, pos):
    send(pos); send("isready"); wait("readyok")
    t = time.perf_counter(); send(cmd); wait("bestmove"); return (time.perf_counter()-t)*1000
print(f"{'go command':<38}{'budget':>8}{'min':>8}{'avg':>8}{'max':>8}   (ms)")
for cmd, budget in [("go movetime 1000",1000),("go movetime 100",100),("go movetime 10",10),
                    ("go wtime 60000 btime 60000",None),("go wtime 10000 btime 10000 winc 100 binc 100",None),
                    ("go wtime 1000 btime 1000",None),("go wtime 100 btime 100",100),("go wtime 30 btime 30",30),
                    ("go wtime 5 btime 5",5),("go wtime 0 btime 0",0),
                    ("go wtime 5000 btime 5000 movestogo 1",5000),("go wtime 5000 btime 5000 movestogo 40",None)]:
    ts = [go(cmd, pos) for pos in POS for _ in range(3)]
    print(f"{cmd:<38}{'' if budget is None else budget:>8}{min(ts):8.0f}{statistics.mean(ts):8.0f}{max(ts):8.0f}")
# stop latency
lat=[]
for pos in POS:
    send(pos); send("go infinite"); time.sleep(0.5)
    t=time.perf_counter(); send("stop"); wait("bestmove"); lat.append((time.perf_counter()-t)*1000)
print(f"stop after go infinite: max {max(lat):.1f} ms")
# hash allocation / clearing
for mb in (64, 1024):
    t=time.perf_counter(); send(f"setoption name Hash value {mb}"); send("isready"); wait("readyok"); a=(time.perf_counter()-t)*1000
    t=time.perf_counter(); send("ucinewgame"); send("isready"); wait("readyok"); b=(time.perf_counter()-t)*1000
    print(f"Hash {mb} MB: set {a:.0f} ms, ucinewgame {b:.0f} ms")
send("quit")
