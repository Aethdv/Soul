//! Win/Draw/Loss probability model.

// Own fit on raw centipawn scale from 807k STC games.
// (117.2M plies, 108.2M kept positions with |cp| <= 2000).

// a is the 50% win score in cp and b is the logistic spread.
const A_FAST_SCALE: f64 = 8.0;
const A_SLOW_SCALE: f64 = 25.0;
const A_COEFFS: [f64; 3] = [1127.16507404, 144.65295529, 104.32236511];
const B_COEFFS: [f64; 4] = [-111.08989502, 368.53190719, -361.42341878, 177.16700614];

pub(crate) fn wdl_model(score: i32, material: u32) -> (f64, f64, f64) {
    let material = f64::from(material.min(78));
    let m = material / 58.0;
    let fast = (-material / A_FAST_SCALE).exp();
    let slow = (-material / A_SLOW_SCALE).exp();
    let a = A_COEFFS[0] * fast + A_COEFFS[1] * slow + A_COEFFS[2];
    let b = B_COEFFS[0].mul_add(m, B_COEFFS[1]).mul_add(m, B_COEFFS[2]).mul_add(m, B_COEFFS[3]);

    let win = 1.0 / (1.0 + ((a - f64::from(score)) / b).exp());
    let loss = 1.0 / (1.0 + ((a + f64::from(score)) / b).exp());
    let draw = (1.0 - win - loss).max(0.0);

    (win, draw, loss)
}

/// Logistic score to win probability at scale `k`, used by tuner and the gradient oracle.
#[inline]
#[must_use]
pub fn sigmoid(score: f64, k: f64) -> f64 {
    // Keep exp out of subnormal and overflow ranges; libm may bypass FTZ/DAZ.
    let x = (-k * score).clamp(-700.0, 700.0);
    1.0 / (1.0 + x.exp())
}
