//! Colors, pieces, directions, score bounds and mate-score arithmetic.

use std::ops::{Add, Index, IndexMut, Neg, Not, Sub};

pub(crate) use crate::core::primitives::*;

// No legal position has more than 218 moves.
pub(crate) const MAX_MOVES: usize = 256;
pub(crate) const MAX_PLY: usize = 246;
pub(crate) const MAX_DEPTH: i32 = MAX_PLY as i32;

/// Side-to-move search score in centipawns, or a root-relative mate distance (`±(MATE - ply)`).
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Debug)]
#[repr(transparent)]
pub(crate) struct Score(pub(crate) i32);

const _: () = assert!(size_of::<Score>() == size_of::<i32>());
const _: () = assert!(align_of::<Score>() == align_of::<i32>());

impl Score {
    pub(crate) const ZERO: Self = Self(0);
    pub(crate) const INF: Self = Self(32_000);
    /// Sentinel for an absent eval or score (e.g. in-check TT stores).
    pub(crate) const NONE: Self = Self(32_000);
    /// A mate n plies away scores `MATE - n`.
    pub(crate) const MATE: Self = Self(30_000);
    /// Scores at or outside `±MATE_BOUND` are mate scores.
    pub(crate) const MATE_BOUND: Self = Self(Self::MATE.0 - MAX_PLY as i32);

    pub(crate) fn raw(self) -> i32 { self.0 }
    /// Varies draws between -1 and +1 to avoid always preferring the first drawing line searched.
    pub(crate) fn draw(nodes: u64) -> Self { Self((nodes & 0x2) as i32 - 1) }
    pub(crate) fn mate_in(ply: usize) -> Self { Self(Self::MATE.0 - ply as i32) }
    pub(crate) fn mated_in(ply: usize) -> Self { Self(-Self::MATE.0 + ply as i32) }
    pub(crate) fn is_none(self) -> bool { self == Self::NONE }
    pub(crate) fn is_win(self) -> bool { self.0 >= Self::MATE_BOUND.0 }
    pub(crate) fn is_loss(self) -> bool { self.0 <= -Self::MATE_BOUND.0 }
    pub(crate) fn is_mate(self) -> bool { self.is_win() || self.is_loss() }
    pub(crate) fn abs(self) -> i32 { self.0.abs() }
    pub(crate) fn mate_moves(self) -> i32 { (Self::MATE.0 - self.0.abs() + 1) / 2 }
    pub(crate) fn clamp_normal(self) -> Self { Self(self.0.clamp(-(Self::MATE_BOUND.0 - 1), Self::MATE_BOUND.0 - 1)) }
    pub(crate) fn lerp(self, to: Self, pct: i32) -> Self { Self((self.0 * (100 - pct) + to.0 * pct) / 100) }
    pub(crate) fn to_i16_clamped(self) -> i16 { self.0.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16 }

    /// Search mate scores are root-relative; TT scores are node-relative.
    pub(crate) fn to_tt(self, ply: usize) -> i16 {
        let v = if self.is_win() {
            self.0 + ply as i32
        } else if self.is_loss() {
            self.0 - ply as i32
        } else {
            self.0
        };
        v as i16
    }

    pub(crate) fn from_tt(raw: i16, ply: usize) -> Self {
        let s = Self(i32::from(raw));
        if s.is_win() {
            let shifted = Self(s.0 - ply as i32);
            if shifted.is_win() { shifted } else { Self::NONE }
        } else if s.is_loss() {
            let shifted = Self(s.0 + ply as i32);
            if shifted.is_loss() { shifted } else { Self::NONE }
        } else {
            s
        }
    }
}

impl Neg for Score {
    type Output = Self;
    fn neg(self) -> Self { Self(-self.0) }
}

impl Add<i32> for Score {
    type Output = Self;
    fn add(self, rhs: i32) -> Self { Self(self.0 + rhs) }
}

impl Sub<i32> for Score {
    type Output = Self;
    fn sub(self, rhs: i32) -> Self { Self(self.0 - rhs) }
}

impl Sub<Self> for Score {
    type Output = i32;
    fn sub(self, rhs: Self) -> i32 { self.0 - rhs.0 }
}

/// Opening phase at N=B=1, R=2, Q=4: 4 + 4 + 8 + 8 = 24.
pub const TOTAL_PHASE: i32 = 24;
pub(crate) const LANE_PHASE: usize = 2;

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) enum Protocol {
    #[default]
    Uci,
    XBoard,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug, std::marker::ConstParamTy)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    #[must_use]
    #[inline(always)]
    pub(crate) const fn opposite(self) -> Self {
        match self {
            Self::White => Self::Black,
            Self::Black => Self::White,
        }
    }

    #[inline(always)]
    pub(crate) const fn as_usize(self) -> usize { self as usize }

    #[inline(always)]
    pub(crate) const fn forward_dir(self) -> Direction {
        const DIRS: [Direction; 2] = [Direction::North, Direction::South];
        DIRS[self as usize]
    }

    #[inline(always)]
    pub(crate) const fn back_rank(self) -> u8 { (self as u8) * 7 }
}

const impl From<u8> for Color {
    #[inline(always)]
    fn from(val: u8) -> Self {
        // SAFETY: val & 1 is always 0 or 1, both valid Color variants.
        unsafe { std::mem::transmute(val & 1) }
    }
}

const impl From<Color> for usize {
    #[inline(always)]
    fn from(val: Color) -> Self { val as usize }
}

const impl Not for Color {
    type Output = Self;

    #[inline(always)]
    fn not(self) -> Self::Output { self.opposite() }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug, std::marker::ConstParamTy)]
#[repr(u8)]
pub enum PieceType {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
    None = 6,
}

impl PieceType {
    #[cfg(feature = "dataset")]
    pub(crate) const ALL: [Self; 6] = [Self::Pawn, Self::Knight, Self::Bishop, Self::Rook, Self::Queen, Self::King];

    #[inline(always)]
    pub(crate) const fn as_usize(self) -> usize { self as usize }

    #[inline(always)]
    pub const fn to_char(self, color: Color) -> char {
        const CHARS: [[char; 7]; 2] = [['P', 'N', 'B', 'R', 'Q', 'K', '?'], ['p', 'n', 'b', 'r', 'q', 'k', '?']];
        CHARS[color as usize][self as usize]
    }

    #[inline(always)]
    pub(crate) const fn from_char(ch: char) -> Self {
        match ch {
            'P' | 'p' => Self::Pawn,
            'N' | 'n' => Self::Knight,
            'B' | 'b' => Self::Bishop,
            'R' | 'r' => Self::Rook,
            'Q' | 'q' => Self::Queen,
            'K' | 'k' => Self::King,
            _ => Self::None,
        }
    }
}

const impl From<u8> for PieceType {
    #[inline(always)]
    fn from(val: u8) -> Self {
        match val {
            0 => Self::Pawn,
            1 => Self::Knight,
            2 => Self::Bishop,
            3 => Self::Rook,
            4 => Self::Queen,
            5 => Self::King,
            _ => Self::None,
        }
    }
}

const impl From<PieceType> for usize {
    #[inline(always)]
    fn from(val: PieceType) -> Self { val as usize }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug, std::marker::ConstParamTy)]
#[repr(u8)]
pub enum Piece {
    WhitePawn = 0,
    BlackPawn = 1,
    WhiteKnight = 2,
    BlackKnight = 3,
    WhiteBishop = 4,
    BlackBishop = 5,
    WhiteRook = 6,
    BlackRook = 7,
    WhiteQueen = 8,
    BlackQueen = 9,
    WhiteKing = 10,
    BlackKing = 11,
}

impl Piece {
    #[inline(always)]
    pub(crate) const fn new(pt: PieceType, color: Color) -> Self {
        assert!((pt as u8) < PieceType::None as u8, "PieceType::None cannot be colored");
        // SAFETY: (0..6 << 1) | (0..1) produces 0..11, matching the 12 Piece variants exactly.
        unsafe { std::mem::transmute(((pt as u8) << 1) | (color as u8)) }
    }

    #[inline(always)]
    pub(crate) const fn color(self) -> Color { if (self as u8) & 1 == 0 { Color::White } else { Color::Black } }

    /// Pawn → 0, minor → 1, major → 2, king → 3.
    #[inline(always)]
    pub(crate) const fn corr_group(self) -> usize { ((self as usize) + 2) >> 2 }
}

const impl From<Piece> for usize {
    #[inline(always)]
    fn from(val: Piece) -> Self { val as usize }
}

/// Compass directions clockwise from North; opposites differ by 4.
///
/// ```text
///     NW(+7)   N(+8)   NE(+9)
///      W(−1)     ·      E(+1)
///     SW(−9)   S(−8)   SE(−7)
/// ```
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Direction {
    North = 0,
    NorthEast = 1,
    East = 2,
    SouthEast = 3,
    South = 4,
    SouthWest = 5,
    West = 6,
    NorthWest = 7,
}

impl Direction {
    #[must_use]
    #[inline(always)]
    pub(crate) const fn relative(self, color: Color) -> Self { Direction::from(self as u8 ^ ((color as u8) << 2)) }

    #[inline(always)]
    pub(crate) const fn delta(self) -> i8 {
        const DELTAS: [i8; 8] = [8, 9, 1, -7, -8, -9, -1, 7];
        DELTAS[self as usize]
    }
}

const impl From<u8> for Direction {
    #[inline(always)]
    fn from(val: u8) -> Self {
        // SAFETY: val & 7 is 0..=7, matching all eight Direction variants.
        unsafe { std::mem::transmute(val & 7) }
    }
}

#[cfg(any(test, feature = "datagen"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GameOutcome {
    WhiteWins,
    BlackWins,
    Draw,
}

#[cfg(any(test, feature = "datagen"))]
impl GameOutcome {
    /// White-relative. loss=0, draw=1, win=2.
    #[cfg(feature = "datagen")]
    #[inline(always)]
    pub(crate) const fn packed(self) -> u8 {
        match self {
            Self::WhiteWins => 2,
            Self::BlackWins => 0,
            Self::Draw => 1,
        }
    }

    #[inline(always)]
    pub(crate) const fn from_stm_score(score: i32, stm: Color) -> Self {
        if score > 0 {
            match stm {
                Color::White => Self::WhiteWins,
                Color::Black => Self::BlackWins,
            }
        } else if score < 0 {
            match stm {
                Color::White => Self::BlackWins,
                Color::Black => Self::WhiteWins,
            }
        } else {
            Self::Draw
        }
    }
}

/// Domain-typed array indexing, checked in debug and unchecked in release.
#[macro_export]
macro_rules! soul_index {
    ($type:ty, $size:expr) => {
        impl<T> Index<$type> for [T; $size] {
            type Output = T;

            #[inline(always)]
            fn index(&self, idx: $type) -> &Self::Output {
                let i = usize::from(idx);
                debug_assert!(i < $size, "Domain-typed index out of bounds");
                debug_index!(self, i)
            }
        }

        impl<T> IndexMut<$type> for [T; $size] {
            #[inline(always)]
            fn index_mut(&mut self, idx: $type) -> &mut Self::Output {
                let i = usize::from(idx);
                debug_assert!(i < $size, "Domain-typed index out of bounds");
                debug_index_mut!(self, i)
            }
        }
    };
}

soul_index!(Color, 2);
soul_index_checked!(PieceType, 6);
soul_index!(PieceType, 8);
soul_index!(Piece, 12);
soul_index!(Square, 64);

const fn omd(o: u8, d: u8, t: u8) -> u8 { (o << 2) | ((o ^ t) << 1) | d }

const _: () = {
    assert!(omd(0, 0, 0) == 0);
    assert!(omd(0, 1, 0) == PieceType::Pawn as u8 + 1);
    assert!(omd(0, 0, 1) == PieceType::Knight as u8 + 1);
    assert!(omd(0, 1, 1) == PieceType::Bishop as u8 + 1);
    assert!(omd(1, 0, 1) == PieceType::Rook as u8 + 1);
    assert!(omd(1, 1, 1) == PieceType::Queen as u8 + 1);
    assert!(omd(1, 0, 0) == 6);
    assert!(omd(1, 1, 0) == 7);

    assert!(Piece::WhitePawn as u8 == (PieceType::Pawn as u8) * 2 + Color::White as u8);
    assert!(Piece::BlackPawn as u8 == (PieceType::Pawn as u8) * 2 + Color::Black as u8);
    assert!(Piece::WhiteKnight as u8 == (PieceType::Knight as u8) * 2 + Color::White as u8);
    assert!(Piece::BlackKnight as u8 == (PieceType::Knight as u8) * 2 + Color::Black as u8);
    assert!(Piece::WhiteBishop as u8 == (PieceType::Bishop as u8) * 2 + Color::White as u8);
    assert!(Piece::BlackBishop as u8 == (PieceType::Bishop as u8) * 2 + Color::Black as u8);
    assert!(Piece::WhiteRook as u8 == (PieceType::Rook as u8) * 2 + Color::White as u8);
    assert!(Piece::BlackRook as u8 == (PieceType::Rook as u8) * 2 + Color::Black as u8);
    assert!(Piece::WhiteQueen as u8 == (PieceType::Queen as u8) * 2 + Color::White as u8);
    assert!(Piece::BlackQueen as u8 == (PieceType::Queen as u8) * 2 + Color::Black as u8);
    assert!(Piece::WhiteKing as u8 == (PieceType::King as u8) * 2 + Color::White as u8);
    assert!(Piece::BlackKing as u8 == (PieceType::King as u8) * 2 + Color::Black as u8);

    assert!(Piece::WhitePawn.corr_group() == 0);
    assert!(Piece::BlackPawn.corr_group() == 0);
    assert!(Piece::WhiteKnight.corr_group() == 1);
    assert!(Piece::BlackKnight.corr_group() == 1);
    assert!(Piece::WhiteBishop.corr_group() == 1);
    assert!(Piece::BlackBishop.corr_group() == 1);
    assert!(Piece::WhiteRook.corr_group() == 2);
    assert!(Piece::BlackRook.corr_group() == 2);
    assert!(Piece::WhiteQueen.corr_group() == 2);
    assert!(Piece::BlackQueen.corr_group() == 2);
    assert!(Piece::WhiteKing.corr_group() == 3);
    assert!(Piece::BlackKing.corr_group() == 3);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "Domain-typed index out of bounds")]
    fn six_slot_piece_type_index_rejects_none() {
        let slots = [0u8; 6];
        let _ = slots[PieceType::None];
    }

    #[test]
    #[should_panic(expected = "PieceType::None cannot be colored")]
    fn piece_new_rejects_none() { let _ = Piece::new(PieceType::None, Color::White); }

    #[test]
    fn tt_mate_overflow_returns_none() {
        let win = Score::mate_in(130).to_tt(0);
        assert_eq!(Score::from_tt(win, 116), Score::mate_in(MAX_PLY));
        assert_eq!(Score::from_tt(win, 117), Score::NONE);

        let loss = Score::mated_in(130).to_tt(0);
        assert_eq!(Score::from_tt(loss, 116), Score::mated_in(MAX_PLY));
        assert_eq!(Score::from_tt(loss, 117), Score::NONE);
    }
}
