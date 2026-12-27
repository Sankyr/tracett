//! Frozen 252-token 1-byte vocabulary (TraceTT v11 Spec Sections 2 & 5).
//! IDs 0..=251 are assigned; 252..=255 are the 4 spare slots reserved for v2.

use std::collections::HashMap;
use std::fmt;
use std::sync::OnceLock;

pub const VOCAB_SIZE: usize = 256;
pub const USED_VOCAB_SIZE: usize = 252;

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Token {
    // --- Model Framing & Zones (5: 0..=4) ---
    Pad = 0,
    Bos = 1,
    Eos = 2,
    Z2 = 3,
    Z3 = 4,

    // --- Delimiters (10: 5..=14) ---
    LParen = 5,
    RParen = 6,
    LBrack = 7,
    RBrack = 8,
    LAngle = 9,
    RAngle = 10,
    Colon = 11,
    Assign = 12, // :=
    Semi = 13,
    Newline = 14,

    // --- LLM Trace Opcodes (14: 15..=28) ---
    Goal = 15,
    Focus = 16,
    Intro = 17,
    Ind = 18,
    Rw = 19,
    Unfold = 20,
    Step = 21,
    Try = 22,
    Eval = 23,
    Call = 24,
    Learn = 25,
    Back = 26,
    Qed = 27,
    Underscore = 28,

    // --- Kernel Replies & Errors (12: 29..=40) ---
    Ok = 29,
    Res = 30,
    Fail = 31,
    Wit = 32,
    Ban = 33,
    EType = 34,
    EUnif = 35,
    ETerm = 36,
    ETest = 37,
    EConf = 38,
    EFuel = 39,
    EUnsup = 40,

    // --- Core Type & Term Primitives (24: 41..=64) ---
    Prop = 41,
    Type = 42,
    Lam = 43,
    Pi = 44,
    Arrow = 45, // ->
    Let = 46,
    Sig = 47,
    Ex = 48,
    Pair = 49,
    Fst = 50,
    Snd = 51,
    Elim = 52,
    Eq = 53,
    Refl = 54,
    Subst = 55,
    Bot = 56,
    Absurd = 57,
    Dne = 58,
    Top = 59,
    Unit = 60,
    Bool = 61,
    True = 62,
    False = 63,
    Ite = 64,

    // --- Fast 1-Token Addresses (72: 65..=136) ---
    // @0..@15 (16: 65..=80)
    Slot0 = 65, Slot1 = 66, Slot2 = 67, Slot3 = 68,
    Slot4 = 69, Slot5 = 70, Slot6 = 71, Slot7 = 72,
    Slot8 = 73, Slot9 = 74, Slot10 = 75, Slot11 = 76,
    Slot12 = 77, Slot13 = 78, Slot14 = 79, Slot15 = 80,

    // $0..$15 (16: 81..=96)
    Ctx0 = 81, Ctx1 = 82, Ctx2 = 83, Ctx3 = 84,
    Ctx4 = 85, Ctx5 = 86, Ctx6 = 87, Ctx7 = 88,
    Ctx8 = 89, Ctx9 = 90, Ctx10 = 91, Ctx11 = 92,
    Ctx12 = 93, Ctx13 = 94, Ctx14 = 95, Ctx15 = 96,

    // ^0..^7 (8: 97..=104)
    Loc0 = 97, Loc1 = 98, Loc2 = 99, Loc3 = 100,
    Loc4 = 101, Loc5 = 102, Loc6 = 103, Loc7 = 104,

    // ?0..?15 (16: 105..=120)
    Hole0 = 105, Hole1 = 106, Hole2 = 107, Hole3 = 108,
    Hole4 = 109, Hole5 = 110, Hole6 = 111, Hole7 = 112,
    Hole8 = 113, Hole9 = 114, Hole10 = 115, Hole11 = 116,
    Hole12 = 117, Hole13 = 118, Hole14 = 119, Hole15 = 120,

    // L0..L15 (16: 121..=136)
    Lem0 = 121, Lem1 = 122, Lem2 = 123, Lem3 = 124,
    Lem4 = 125, Lem5 = 126, Lem6 = 127, Lem7 = 128,
    Lem8 = 129, Lem9 = 130, Lem10 = 131, Lem11 = 132,
    Lem12 = 133, Lem13 = 134, Lem14 = 135, Lem15 = 136,

    // --- Small Ints & Escapes (38: 137..=174) ---
    // N0..N15 (16: 137..=152)
    N0 = 137, N1 = 138, N2 = 139, N3 = 140,
    N4 = 141, N5 = 142, N6 = 143, N7 = 144,
    N8 = 145, N9 = 146, N10 = 147, N11 = 148,
    N12 = 149, N13 = 150, N14 = 151, N15 = 152,

    // Hex digits 0..9, A..F (16: 153..=168)
    Hex0 = 153, Hex1 = 154, Hex2 = 155, Hex3 = 156,
    Hex4 = 157, Hex5 = 158, Hex6 = 159, Hex7 = 160,
    Hex8 = 161, Hex9 = 162, HexA = 163, HexB = 164,
    HexC = 165, HexD = 166, HexE = 167, HexF = 168,

    // Minus & Escapes (6: 169..=174)
    Minus = 169,
    SlotPlus = 170, // @+
    CtxPlus = 171,  // $+
    LocPlus = 172,  // ^+
    HolePlus = 173, // ?+
    LemPlus = 174,  // L+

    // --- Stdlib 5.1 Logic & Equality (11: 175..=185) ---
    And = 175,
    Or = 176,
    Inl = 177,
    Inr = 178,
    Not = 179,
    Iff = 180,
    Cong = 181,
    Sym = 182,
    Trans = 183,
    Decide = 184,
    Eqb = 185,

    // --- Stdlib 5.2 Numbers & Bitvectors (36: 186..=221) ---
    Nat = 186,
    Succ = 187,
    Int = 188,
    IntLit = 189, // int
    Ipos = 190,
    Ineg = 191,
    BV8 = 192,
    BV16 = 193,
    BV32 = 194,
    BV64 = 195,
    BV = 196,
    Bv = 197,
    Zext = 198,
    Sext = 199,
    Extract = 200,
    Concat = 201,
    Add = 202,
    Sub = 203,
    Mul = 204,
    Div = 205,
    Mod = 206,
    Lt = 207,
    Le = 208,
    SLt = 209,
    SLe = 210,
    Ltb = 211,
    Leb = 212,
    SLtb = 213,
    SLeb = 214,
    Band = 215,
    Bor = 216,
    Bxor = 217,
    Bnot = 218,
    Shl = 219,
    Lshr = 220,
    Ashr = 221,

    // --- Stdlib 5.3 Collections (10: 222..=231) ---
    List = 222,
    Nil = 223,
    Cons = 224,
    Len = 225,
    Get = 226,
    Set = 227,
    Map = 228,
    Fold = 229,
    Zip = 230,
    Slice = 231,

    // --- Stdlib 5.4 Quoted Synthesis AST & State-Space (12: 232..=243) ---
    Code = 232,
    CVar = 233,
    CConst = 234,
    CLet = 235,
    COp = 236,
    CApp = 237,
    Run = 238,
    Cost = 239,
    StepRel = 240,
    Reach = 241,
    Inv = 242,
    Eqv = 243,

    // --- Stdlib 5.5 Classical Oracles (8: 244..=251) ---
    ORing = 244,
    OLia = 245,
    OSat = 246,
    OSmt = 247,
    OAuto = 248,
    OSimp = 249,
    OSynth = 250,
    OFuzz = 251,
}

pub const TOKEN_STRS: [&str; USED_VOCAB_SIZE] = [
    "<PAD>", "<BOS>", "<EOS>", "<Z2>", "<Z3>",
    "(", ")", "[", "]", "<", ">", ":", ":=", ";", "\n",
    "GOAL", "FOCUS", "INTRO", "IND", "RW", "UNFOLD", "STEP", "TRY", "EVAL", "CALL", "LEARN", "BACK", "QED", "_",
    "OK", "RES", "FAIL", "WIT", "BAN", "E_TYPE", "E_UNIF", "E_TERM", "E_TEST", "E_CONF", "E_FUEL", "E_UNSUP",
    "Prop", "Type", "lam", "pi", "->", "let", "sig", "ex", "pair", "fst", "snd", "elim", "Eq", "refl", "subst",
    "Bot", "absurd", "dne", "Top", "unit", "Bool", "true", "false", "ite",
    "@0", "@1", "@2", "@3", "@4", "@5", "@6", "@7", "@8", "@9", "@10", "@11", "@12", "@13", "@14", "@15",
    "$0", "$1", "$2", "$3", "$4", "$5", "$6", "$7", "$8", "$9", "$10", "$11", "$12", "$13", "$14", "$15",
    "^0", "^1", "^2", "^3", "^4", "^5", "^6", "^7",
    "?0", "?1", "?2", "?3", "?4", "?5", "?6", "?7", "?8", "?9", "?10", "?11", "?12", "?13", "?14", "?15",
    "L0", "L1", "L2", "L3", "L4", "L5", "L6", "L7", "L8", "L9", "L10", "L11", "L12", "L13", "L14", "L15",
    "N0", "N1", "N2", "N3", "N4", "N5", "N6", "N7", "N8", "N9", "N10", "N11", "N12", "N13", "N14", "N15",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "A", "B", "C", "D", "E", "F",
    "-", "@+", "$+", "^+", "?+", "L+",
    "And", "Or", "inl", "inr", "Not", "Iff", "cong", "sym", "trans", "decide", "eqb",
    "Nat", "succ", "Int", "int", "ipos", "ineg", "BV8", "BV16", "BV32", "BV64", "BV", "bv",
    "zext", "sext", "extract", "concat", "add", "sub", "mul", "div", "mod",
    "Lt", "Le", "sLt", "sLe", "ltb", "leb", "sltb", "sleb",
    "band", "bor", "bxor", "bnot", "shl", "lshr", "ashr",
    "List", "nil", "cons", "len", "get", "set", "map", "fold", "zip", "slice",
    "Code", "c_var", "c_const", "c_let", "c_op", "c_app", "run", "cost", "StepRel", "Reach", "Inv", "Eqv",
    "O_RING", "O_LIA", "O_SAT", "O_SMT", "O_AUTO", "O_SIMP", "O_SYNTH", "O_FUZZ",
];

impl Token {
    #[inline]
    pub fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub fn from_u8(b: u8) -> Option<Token> {
        if (b as usize) < USED_VOCAB_SIZE {
            // SAFETY: Token is repr(u8) with contiguous discriminants 0..USED_VOCAB_SIZE.
            Some(unsafe { std::mem::transmute::<u8, Token>(b) })
        } else {
            None
        }
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        TOKEN_STRS[self as usize]
    }

    pub fn from_str(s: &str) -> Option<Token> {
        static MAP: OnceLock<HashMap<&'static str, Token>> = OnceLock::new();
        let map = MAP.get_or_init(|| {
            let mut m = HashMap::with_capacity(USED_VOCAB_SIZE);
            for (i, &name) in TOKEN_STRS.iter().enumerate() {
                m.insert(name, Token::from_u8(i as u8).unwrap());
            }
            m
        });
        map.get(s).copied()
    }

    pub fn small_nat(self) -> Option<u8> {
        let id = self as u8;
        if (Token::N0 as u8..=Token::N15 as u8).contains(&id) {
            Some(id - Token::N0 as u8)
        } else {
            None
        }
    }

    pub fn from_small_nat(n: u8) -> Option<Token> {
        if n <= 15 {
            Token::from_u8(Token::N0 as u8 + n)
        } else {
            None
        }
    }

    pub fn hex_digit(self) -> Option<u8> {
        let id = self as u8;
        if (Token::Hex0 as u8..=Token::HexF as u8).contains(&id) {
            Some(id - Token::Hex0 as u8)
        } else {
            None
        }
    }

    pub fn from_hex_digit(d: u8) -> Option<Token> {
        if d <= 15 {
            Token::from_u8(Token::Hex0 as u8 + d)
        } else {
            None
        }
    }

    pub fn small_slot(self) -> Option<usize> {
        let id = self as u8;
        if (Token::Slot0 as u8..=Token::Slot15 as u8).contains(&id) {
            Some((id - Token::Slot0 as u8) as usize)
        } else {
            None
        }
    }

    pub fn small_ctx(self) -> Option<usize> {
        let id = self as u8;
        if (Token::Ctx0 as u8..=Token::Ctx15 as u8).contains(&id) {
            Some((id - Token::Ctx0 as u8) as usize)
        } else {
            None
        }
    }

    pub fn small_loc(self) -> Option<usize> {
        let id = self as u8;
        if (Token::Loc0 as u8..=Token::Loc7 as u8).contains(&id) {
            Some((id - Token::Loc0 as u8) as usize)
        } else {
            None
        }
    }

    pub fn small_hole(self) -> Option<usize> {
        let id = self as u8;
        if (Token::Hole0 as u8..=Token::Hole15 as u8).contains(&id) {
            Some((id - Token::Hole0 as u8) as usize)
        } else {
            None
        }
    }

    pub fn small_lemma(self) -> Option<usize> {
        let id = self as u8;
        if (Token::Lem0 as u8..=Token::Lem15 as u8).contains(&id) {
            Some((id - Token::Lem0 as u8) as usize)
        } else {
            None
        }
    }
}

impl fmt::Display for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexError {
    pub pos: usize,
    pub msg: String,
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "lex error at byte {}: {}", self.pos, self.msg)
    }
}

impl std::error::Error for LexError {}

/// Tokenize human-readable TraceTT text into exact 1-byte `Token`s.
pub fn tokenize(input: &str) -> Result<Vec<Token>, LexError> {
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    let mut out = Vec::new();
    let mut in_angle = false;

    while i < n {
        let b = bytes[i];
        if b == b' ' || b == b'\t' || b == b'\r' {
            i += 1;
            continue;
        }
        if b == b'\n' {
            in_angle = false;
            out.push(Token::Newline);
            i += 1;
            continue;
        }
        if in_angle {
            if b == b'>' {
                out.push(Token::RAngle);
                in_angle = false;
                i += 1;
            } else if b == b'-' {
                out.push(Token::Minus);
                i += 1;
            } else if b.is_ascii_digit() {
                out.push(Token::from_hex_digit(b - b'0').unwrap());
                i += 1;
            } else if (b'A'..=b'F').contains(&b) {
                out.push(Token::from_hex_digit(b - b'A' + 10).unwrap());
                i += 1;
            } else {
                return Err(LexError {
                    pos: i,
                    msg: format!("unexpected char '{}' inside <...>", b as char),
                });
            }
            continue;
        }

        // Check framing tokens <PAD>, <BOS>, <EOS>, <Z2>, <Z3>
        if b == b'<' {
            let rest = &input[i..];
            if rest.starts_with("<PAD>") {
                out.push(Token::Pad);
                i += 5;
                continue;
            } else if rest.starts_with("<BOS>") {
                out.push(Token::Bos);
                i += 5;
                continue;
            } else if rest.starts_with("<EOS>") {
                out.push(Token::Eos);
                i += 5;
                continue;
            } else if rest.starts_with("<Z2>") {
                out.push(Token::Z2);
                i += 4;
                continue;
            } else if rest.starts_with("<Z3>") {
                out.push(Token::Z3);
                i += 4;
                continue;
            } else {
                out.push(Token::LAngle);
                in_angle = true;
                i += 1;
                continue;
            }
        }

        match b {
            b'(' => { out.push(Token::LParen); i += 1; }
            b')' => { out.push(Token::RParen); i += 1; }
            b'[' => { out.push(Token::LBrack); i += 1; }
            b']' => { out.push(Token::RBrack); i += 1; }
            b'>' => { out.push(Token::RAngle); i += 1; }
            b';' => { out.push(Token::Semi); i += 1; }
            b':' => {
                if i + 1 < n && bytes[i + 1] == b'=' {
                    out.push(Token::Assign);
                    i += 2;
                } else {
                    out.push(Token::Colon);
                    i += 1;
                }
            }
            b'-' => {
                if i + 1 < n && bytes[i + 1] == b'>' {
                    out.push(Token::Arrow);
                    i += 2;
                } else {
                    out.push(Token::Minus);
                    i += 1;
                }
            }
            _ => {
                let start = i;
                while i < n {
                    let c = bytes[i];
                    if c.is_ascii_whitespace()
                        || matches!(c, b'(' | b')' | b'[' | b']' | b'<' | b'>' | b';' | b':')
                    {
                        break;
                    }
                    i += 1;
                }
                let word = &input[start..i];
                if let Some(tok) = Token::from_str(word) {
                    out.push(tok);
                } else {
                    return Err(LexError {
                        pos: start,
                        msg: format!("unknown token '{}'", word),
                    });
                }
            }
        }
    }

    Ok(out)
}

/// Render a token stream back into canonical readable TraceTT text.
pub fn detokenize(tokens: &[Token]) -> String {
    let mut out = String::new();
    let mut in_angle = false;
    let mut prev: Option<Token> = None;

    for &tok in tokens {
        if tok == Token::Newline {
            out.push('\n');
            in_angle = false;
            prev = Some(tok);
            continue;
        }
        if tok == Token::LAngle {
            let need_space = match prev {
                None
                | Some(Token::Newline)
                | Some(Token::LParen)
                | Some(Token::SlotPlus)
                | Some(Token::CtxPlus)
                | Some(Token::LocPlus)
                | Some(Token::HolePlus)
                | Some(Token::LemPlus) => false,
                _ => true,
            };
            if need_space {
                out.push(' ');
            }
            out.push('<');
            in_angle = true;
            prev = Some(tok);
            continue;
        }
        if in_angle {
            out.push_str(tok.as_str());
            if tok == Token::RAngle {
                in_angle = false;
            }
            prev = Some(tok);
            continue;
        }

        let need_space = match (prev, tok) {
            (None, _) => false,
            (Some(Token::Newline), _) => false,
            (Some(Token::LParen), _) => false,
            (_, Token::RParen) => false,
            _ => true,
        };
        if need_space {
            out.push(' ');
        }
        out.push_str(tok.as_str());
        prev = Some(tok);
    }
    out
}

pub fn tokens_to_bytes(tokens: &[Token]) -> Vec<u8> {
    tokens.iter().map(|t| t.as_u8()).collect()
}

pub fn bytes_to_tokens(bytes: &[u8]) -> Option<Vec<Token>> {
    bytes.iter().map(|&b| Token::from_u8(b)).collect()
}
