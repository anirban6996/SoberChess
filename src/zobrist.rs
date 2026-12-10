//! Zobrist hashing: every (piece, square), castling state, en passant file and
//! side to move gets a random 64-bit key. A position's hash is the XOR of the keys
//! that apply to it, so `make_move` can update it by XOR-ing keys in and out.

pub struct Keys {
    pub pieces: [[u64; 64]; 12],
    pub castling: [u64; 16],
    pub en_passant_file: [u64; 8],
    pub black_to_move: u64,
}

/// SplitMix64: returns (next state, random value). `const` so the keys are
/// generated at compile time and are identical on every run.
///
/// origin: algorithm — the constants are part of SplitMix64 (Sebastiano Vigna)
/// and must not be changed or tuned. The seed below is our own.
pub const fn split_mix(state: u64) -> (u64, u64) {
    let state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (state, z ^ (z >> 31))
}

pub const KEYS: Keys = {
    let mut keys = Keys {
        pieces: [[0; 64]; 12],
        castling: [0; 16],
        en_passant_file: [0; 8],
        black_to_move: 0,
    };
    let mut state = 0x5EED_C4E5_5000_0001;
    let mut value;

    let mut piece = 0;
    while piece < 12 {
        let mut square = 0;
        while square < 64 {
            (state, value) = split_mix(state);
            keys.pieces[piece][square] = value;
            square += 1;
        }
        piece += 1;
    }
    let mut i = 0;
    while i < 16 {
        (state, value) = split_mix(state);
        keys.castling[i] = value;
        i += 1;
    }
    let mut file = 0;
    while file < 8 {
        (state, value) = split_mix(state);
        keys.en_passant_file[file] = value;
        file += 1;
    }
    (_, value) = split_mix(state);
    keys.black_to_move = value;
    keys
};
