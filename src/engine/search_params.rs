//! Search-specific tunable parameters.
//!
//! Each entry generates a struct field and a `PARAM_DEFS` entry in declaration
//! order, which is the order `./soul spsa` prints them in.
//!
//! Entry forms:
//!
//!   `T (name, default)`                 tune; auto-derive bounds and step
//!   `T (name, default, min)`            tune; explicit min, auto max and step
//!   `T (name, default, min, max)`       tune; explicit bounds, auto step
//!   `NT(name, default)`                 frozen; auto-derive still applies
//!   `NT(name, default, min, max)`       frozen; explicit bounds, auto step
//!
//! Omitted bounds use `min = 0`, `max = |default| + |default|/2 + 10`.
//! Step is `(max - min)/20`, with a minimum of 0.5.
//!
//! Search reads each value from its own [`SearchParams`]. A tunable entry is
//! advertised as a UCI spin option and settable by name; a frozen one is neither,
//! and its bounds are the range it would be tuned over.

#[derive(Debug)]
pub(crate) struct ParamDef {
    pub(crate) name:    &'static str,
    pub(crate) min:     i32,
    pub(crate) max:     i32,
    pub(crate) step:    f64,
    pub(crate) default: i32,
    pub(crate) frozen:  bool,
}

impl ParamDef {
    pub(crate) const fn new(name: &'static str, default: i32, min: i32, max: i32, frozen: bool) -> Self {
        Self { name, min, max, step: auto_step(max - min), default, frozen }
    }
}

pub(crate) const fn auto_max(default: i32) -> i32 {
    let abs_d = default.abs();
    abs_d + 10 + abs_d / 2
}

const fn auto_step(range: i32) -> f64 { (range as f64 / 20.0).max(0.5) }

pub(crate) fn spsa_table() -> String {
    tunable_param_defs()
        .map(|p| format!("{}, int, {}, {}, {}, {}, {SPSA_R_END}\n", p.name, p.default, p.min, p.max, p.step))
        .collect()
}

/// The tunables as UCI spin options, one a line.
pub(crate) fn uci_options() -> String {
    tunable_param_defs()
        .map(|p| format!("option name {} type spin default {} min {} max {}\n", p.name, p.default, p.min, p.max))
        .collect()
}

macro_rules! search_params {
    ( pub struct $name:ident { $($body:tt)* } ) => {
        search_params!(@collect [$name] [] $($body)*);
    };

    (@collect [$name:ident] [$($entries:tt)*]) => {
        search_params!(@emit $name [$($entries)*]);
    };

    (@collect [$name:ident] [$($entries:tt)*] T($field:ident, $def:literal, $min:literal, $max:literal) , $($rest:tt)*) => {
        search_params!(@collect [$name] [$($entries)* ($field, $def, $min, $max, false)] $($rest)*);
    };

    (@collect [$name:ident] [$($entries:tt)*] T($field:ident, $def:literal, $min:literal) , $($rest:tt)*) => {
        search_params!(@collect [$name] [$($entries)* ($field, $def, $min, $crate::engine::search_params::auto_max($def), false)] $($rest)*);
    };

    (@collect [$name:ident] [$($entries:tt)*] T($field:ident, $def:literal) , $($rest:tt)*) => {
        search_params!(@collect [$name] [$($entries)* ($field, $def, 0, $crate::engine::search_params::auto_max($def), false)] $($rest)*);
    };

    (@collect [$name:ident] [$($entries:tt)*] NT($field:ident, $def:literal, $min:literal, $max:literal) , $($rest:tt)*) => {
        search_params!(@collect [$name] [$($entries)* ($field, $def, $min, $max, true)] $($rest)*);
    };

    (@collect [$name:ident] [$($entries:tt)*] NT($field:ident, $def:literal) , $($rest:tt)*) => {
        search_params!(@collect [$name] [$($entries)* ($field, $def, 0, $crate::engine::search_params::auto_max($def), true)] $($rest)*);
    };

    (@emit $name:ident [$( ($field:ident, $def:literal, $min:expr, $max:expr, $frozen:expr) )*]) => {
        #[derive(Clone, Copy, Debug)]
        pub(crate) struct $name {
            $( pub(crate) $field: i32, )*
        }

        impl $name {
            pub(crate) const fn new() -> Self {
                Self { $( $field: $def, )* }
            }

            #[cfg(test)]
            pub(crate) fn get(&self, name: &str) -> Option<i32> {
                $(
                    if !$frozen && name == stringify!($field) {
                        return Some(self.$field);
                    }
                )*
                None
            }

            pub(crate) fn set(&mut self, name: &str, value: i32) -> bool {
                $(
                    if !$frozen && name == stringify!($field) {
                        self.$field = value.clamp($min, $max);
                        return true;
                    }
                )*
                false
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        static PARAM_DEFS: &[$crate::engine::search_params::ParamDef] = &[
            $(
                $crate::engine::search_params::ParamDef::new(stringify!($field), $def, $min, $max, $frozen),
            )*
        ];

    };
}

/// Terminal learning rate for the SPSA table.
const SPSA_R_END: f64 = 0.002;

pub(crate) fn tunable_param_defs() -> impl Iterator<Item = &'static ParamDef> { PARAM_DEFS.iter().filter(|p| !p.frozen) }
pub(crate) fn frozen_param_defs() -> impl Iterator<Item = &'static ParamDef> { PARAM_DEFS.iter().filter(|p| p.frozen) }

search_params! {
    pub struct SearchParams {
        NT(vol_pawn,     5),
        NT(vol_knight,  10),
        NT(vol_bishop,   9),
        NT(vol_rook,     5),
        NT(vol_queen,   13),
        NT(vol_king,     0),

        T (mtg_opening,      73,  20, 120),
        T (mtg_endgame,      29,  10,  80),
        T (tm_iter_scale,   200, 100, 400),
        T (tm_single_root,   11,   1,  50),

        //  TM budget, values ·100 (tm_sd_ramp ·1000)
        T (tm_hard_mult,       530, 200, 900),
        T (tm_hard_clock_cap,   99,  50, 100),
        T (tm_sd_base,          46,  20,  80),
        T (tm_sd_ramp,           2,   0,  10),
        T (tm_sd_cap,           80,  50,  95),
        T (tm_soft_inc,         77,  40, 100),

        //                 default  min  max
        T (score_drop_depth,     5,   2,  12),
        T (score_swing_scale,   89,  10, 160),

        T (effort_depth,     6,   2,  12),
        T (effort_base,    267, 150, 400),
        T (effort_scale,   200, 100, 350),
        T (effort_floor,    65,  20, 100),
        T (bm_inst_scale,  208,   0, 340),
        T (bm_inst_decay,   44,   0, 100),  // per-iteration decay, ·100

        //                default  min   max
        NT(mvvlva_ep,         100,  60,  150),
        NT(mvvlva_v_pawn,     100,  60,  150),
        NT(mvvlva_v_knight,   300, 200,  350),
        NT(mvvlva_v_bishop,   300, 200,  350),
        NT(mvvlva_v_rook,     500, 400,  600),
        NT(mvvlva_v_queen,    900, 700, 1100),
        NT(mvvlva_v_king,   10000),
        NT(mvvlva_a_pawn,      10,   0,   20),
        NT(mvvlva_a_knight,    30,  20,   60),
        NT(mvvlva_a_bishop,    30,  20,   60),
        NT(mvvlva_a_rook,      50,  40,  100),
        NT(mvvlva_a_queen,     90,  70,  150),
        NT(mvvlva_a_king,       0),

        //                  default   min
        T (see_value_pawn,       84,   50),
        T (see_value_knight,    385,  250),
        T (see_value_bishop,    451,  250),
        T (see_value_rook,      582,  400),
        T (see_value_queen,    1140,  800),
        T (see_quiet_depth,       7,    4,   14),
        T (see_capture_margin,   52,    1),
        T (see_quiet_margin,     31,    1),

        //                  default  min   max
        T (good_capture_margin, 152,   0,  300),

        //                default  min   max
        T (asp_depth,           3,   1,    6),
        T (asp_initial,        13,   1,   32),
        T (asp_widen_div,       3,   1,   14),
        T (asp_narrow,         61,   0,  100),
        T (asp_reduction_max,   3,   0,    5),

        //                default   min   max
        T (qs_recapture_ply,    5,    2),
        T (qs_see_margin,      20, -100,  100),
        T (qs_lazy_margin,    151,   80,  300),
        T (qs_lazy_divisor,    18,    1,   64),
        T (qs_lazy_blend,      61,    0,  100),
        T (qs_standpat_blend,  40,    0,  100),

        //           default  min
        T (delta_margin, 336,  50),

        //              default  min  max
        T (razoring_depth,    1,   1,   8),
        T (razoring_margin, 227,  50),

        //              default  min  max
        T (rfp_depth,        10,   4,  20),
        T (rfp_margin,       44,  15),
        T (rfp_base_margin,  30),
        T (rfp_quad_margin,   3),
        T (rfp_blend,        35,   0, 100),

        //                  default  min  max
        T (probcut_depth_min,     9,   3,  16),
        T (probcut_margin,      203,  50),
        T (probcut_reduction,     6,   1,   8),
        T (probcut_blend,        10,   0, 100),

        //                  default  min   max
        T (nmp_min_depth,         3,   2,    6),
        T (nmp_margin,           35,   0,  100),
        T (nmp_base_r,            4,   1,    6),
        T (nmp_depth_divisor,     5,   1,   14),
        T (nmp_eval_divisor,    231,   1,  320),
        T (nmp_eval_max,          4,   1,    6),
        NT(nmp_ply_offset,        1),
        T (nmp_verif_min_depth,  15,   6,   24),

        //                   default  min   max
        T (singext_min_depth,      6,   4,   16),
        T (singext_margin,         1,   1),
        T (singext_tt_depth,       3,   1,    6),
        T (singext_depth_div,      3,   1,    8),
        T (singext_double_margin, 66,   0,  100),

        //           default  min  max
        T (iir_depth,      6,   2,  8),
        T (iir_reduction,  1,   1,  3),

        //        default  min  max
        T (fp_depth,    6,   2, 12),
        T (fp_margin, 107,  25),

        //        default  min  max
        T (lmp_depth,   5,   2, 10),
        T (lmp_base,    2,   1,  6),
        T (lmp_scale,  95,  25, 250),  // ·100
        T (lmp_imp,    57,   0, 128),  // ·100, symmetric improving split

        //                 default   min  max
        T (hist_prune_depth,    10,    2,  12),
        T (hist_prune_margin, 1802,  100),

        //                        default   min   max
        T (lmr_min_depth,               1,    1,    6),
        T (lmr_base,                   82,   10),
        T (lmr_divisor,               221,    1,  350),
        T (lmr_hist_div,                9,    1,   24),
        T (lmr_killer_bonus,         1217,   64),
        T (lmr_check_bonus,             1,    1,    3),
        T (lmr_threat_bonus,         1168,    0),
        T (lmr_fhc_malus,             674,    0),
        T (lmr_fhc_cutoff,              0,    0,    6),
        T (lmr_critical_bonus,        118,    0,  512),
        T (lmr_critical_cap,            1,    1,   24),
        T (lmr_cutnode_malus,        1325,    0, 2048),
        T (lmr_tt_cutnode_bonus,      186,    0, 1024),
        T (lmr_tt_pv_bonus,          1080,    0, 2048),
        NT(lmr_retained,                1),
        T (lmr_non_improving_malus,   581,    0, 1024),

        //                  default   min   max
        T (capt_hist_divisor,    39,    4,   64),
        T (hist_bonus_mult,      18,    1,   24),
        T (hist_bonus_cap,     2389,  400, 3200),

        //                    default
        NT(quiet_hist_cap,       8265),
        NT(butterfly_hist_cap,  10303),
        NT(cont_hist_cap,       11324),
        NT(capt_hist_cap,       12190),

        //              default  min  max
        T (tt_age_factor,     2,   0,  16),

        //                default  min  max
        T (minor_corr_weight,  96,   8),
        T (major_corr_weight, 151,   8),
        T (corr_weight_div,     1,   1,  16),
        T (corr_weight_max,    44,   4, 128),  // ·256
    }
}

#[cfg(test)]
mod tests {
    use super::{PARAM_DEFS, SearchParams, spsa_table, tunable_param_defs, uci_options};

    #[test]
    fn spsa_table_is_well_formed() {
        let table = spsa_table();
        let mut seen: Vec<&str> = Vec::new();

        for line in table.lines() {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            let [name, kind, value, min, max, c_end, r_end] = fields[..] else {
                panic!("expected seven fields: {line}");
            };

            assert!(!name.is_empty() && !name.contains(char::is_whitespace) && !name.contains('='), "bad name: {line}");
            assert!(!seen.contains(&name), "duplicate: {name}");
            seen.push(name);
            assert_eq!(kind, "int", "{line}");

            let num = |field: &str| field.parse::<f64>().expect("a number");
            let (value, min, max) = (num(value), num(min), num(max));
            assert!(min <= max, "{line}");
            assert!((min..=max).contains(&value), "{name} defaults outside its bounds: {line}");
            assert!(num(c_end) > 0.0, "{name} has a zero probe width: {line}");
            assert!(num(r_end) >= 0.0, "{line}");
        }
        assert!(!seen.is_empty());
    }

    #[test]
    fn every_tunable_is_advertised_and_settable() {
        let options = uci_options();
        let tunable: Vec<&str> = tunable_param_defs().map(|p| p.name).collect();
        let advertised: Vec<&str> = options
            .lines()
            .map(|line| line.split_whitespace().nth(2).expect("option name <name>"))
            .collect();
        assert_eq!(advertised, tunable);

        let mut sp = SearchParams::default();
        for def in tunable_param_defs() {
            assert!(sp.set(def.name, def.max), "{} refused a write", def.name);
            assert_eq!(sp.get(def.name), Some(def.max), "{} did not take it", def.name);
            assert!(sp.set(def.name, def.min - 1_000_000), "{} refused a write", def.name);
            assert_eq!(sp.get(def.name), Some(def.min), "{} was not clamped", def.name);
        }
    }

    #[test]
    fn a_frozen_entry_is_neither_advertised_nor_settable() {
        let mut sp = SearchParams::default();
        for def in PARAM_DEFS.iter().filter(|p| p.frozen) {
            assert!(!sp.set(def.name, def.max), "{} is frozen and took a write", def.name);
            assert_eq!(sp.get(def.name), None, "{} is frozen and read back", def.name);
        }
        assert!(!sp.set("no_such_param", 1));
    }
}
