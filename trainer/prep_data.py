"""Pack `sober-chess datagen` text files into one binary file for train.py.

    python3 trainer/prep_data.py out.bin data/a.txt data/b.txt ...

Each input line is `FEN | score | result` (score in centipawns and result
1.0/0.5/0.0, both from White's side). Lines are read in the order given, and a
position (board, side to move, castling, en passant) already seen is skipped,
so the output has no repeats. Put the files you trust most for measuring last:
train.py holds back the end of the file for validation.

Each record is 68 bytes, little-endian:
    32 x u16  pieces: (colour*6 + kind)*64 + square, White = 0, kinds in the
              order pawn knight bishop rook queen king, square a1 = 0 .. h8 = 63;
              unused slots are 768
    i16       score, clamped to +-32000
    u8        result x 2 (2 = White won, 1 = draw, 0 = Black won)
    u8        side to move (0 = White, 1 = Black)
"""
import struct, sys

KINDS = 'pnbrqk'
PAD = 768
RECORD = struct.Struct('<32HhBB')

def encode(fen, score, result):
    board, side = fen.split(' ', 2)[:2]
    codes = []
    rank = 7
    file = 0
    for c in board:
        if c == '/':
            rank -= 1
            file = 0
        elif c.isdigit():
            file += int(c)
        else:
            colour = 0 if c.isupper() else 1
            codes.append((colour * 6 + KINDS.index(c.lower())) * 64 + rank * 8 + file)
            file += 1
    if len(codes) > 32:
        return None
    codes += [PAD] * (32 - len(codes))
    score = max(-32000, min(32000, score))
    return RECORD.pack(*codes, score, round(result * 2), 0 if side == 'w' else 1)

def main():
    out_path, inputs = sys.argv[1], sys.argv[2:]
    seen = set()
    kept = repeats = bad = 0
    with open(out_path, 'wb') as out:
        for path in inputs:
            file_kept = 0
            with open(path) as fh:
                for line in fh:
                    parts = line.rstrip('\n').split(' | ')
                    if len(parts) != 3:
                        bad += 1
                        continue
                    fen = parts[0]
                    key = hash(fen.rsplit(' ', 2)[0])  # drop the move clocks
                    if key in seen:
                        repeats += 1
                        continue
                    try:
                        record = encode(fen, int(parts[1]), float(parts[2]))
                    except ValueError:
                        record = None
                    if record is None:
                        bad += 1
                        continue
                    seen.add(key)
                    out.write(record)
                    kept += 1
                    file_kept += 1
            print(f'{path}: kept {file_kept}', flush=True)
    print(f'total kept {kept}, repeats skipped {repeats}, bad lines {bad}')

if __name__ == '__main__':
    main()
