//! Negamax alpha-beta search.

use std::{
    cmp::Reverse,
    collections::VecDeque,
    hint::{likely, unlikely},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Instant,
};

#[cfg(not(feature = "nostore"))]
use crate::core::board::rowboard::Snapshot as RbSnapshot;
#[cfg(not(feature = "nocorr"))]
use crate::engine::history::CORRECTION_SCALE;
use crate::{
    core::{
        board::{Position, StateInfo, attacks::Pins, rowboard::RowBoard},
        defs::{Bitboard, Color, LANE_PHASE, MAX_DEPTH, MAX_PLY, PieceType, Protocol, Score, Square},
        moves::Move,
    },
    engine::{
        eval::{EvalParams, PawnCache, SharedFeatures, evaluate_generic, evaluate_psqt, extract_phase, lazy_eval_margin},
        history::{ContContext, History, HistoryParams},
        movegen::{gen_legal_moves, is_legal},
        movepicker::MovePicker,
        search_params::*,
        see::{self, see_ge},
        tm::{Iteration, TimeManager},
        tt,
        tt::{TranspositionTable, TtData},
        tui,
    },
    weave::{I16x8, U64x4},
};

const NODE_CHECK_INTERVAL: u64 = 2048;
const CURRMOVE_NODE_THRESHOLD: u64 = 100_000_000;
const PRINT_UPDATE_MS: u128 = 25;

const MAX_TRACKED_QUIETS: usize = 256;
const MAX_TRACKED_CAPTURES: usize = 64;

const LMR_SCALE: i32 = 1024;

#[derive(Clone, Default, Debug)]
pub(crate) struct Limits {
    pub(crate) wtime:       u64,
    pub(crate) btime:       u64,
    pub(crate) winc:        u64,
    pub(crate) binc:        u64,
    pub(crate) movestogo:   u64,
    pub(crate) movetime:    u64,
    pub(crate) depth:       i32,
    pub(crate) nodes:       u64,
    pub(crate) softnodes:   u64,
    pub(crate) infinite:    bool,
    pub(crate) silent:      bool,
    pub(crate) protocol:    Protocol,
    pub(crate) mate:        Option<i32>,
    pub(crate) perft:       Option<u8>,
    pub(crate) perft_bulk:  bool,
    pub(crate) searchmoves: Vec<Move>,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct SearchDisplay {
    pub(crate) post:          bool,
    pub(crate) show_wdl:      bool,
    pub(crate) go_pretty:     bool,
    pub(crate) pretty_print:  bool,
    pub(crate) show_currmove: bool,
    pub(crate) use_ansi:      bool,
}

impl SearchDisplay {
    pub(crate) const SILENT: Self = Self {
        post:          false,
        show_wdl:      false,
        go_pretty:     false,
        pretty_print:  false,
        show_currmove: false,
        use_ansi:      false,
    };
    pub(crate) const DEFAULT: Self = Self { post: true, show_currmove: true, use_ansi: true, ..Self::SILENT };
}

#[derive(Clone)]
pub(crate) struct SearchConfig {
    pub(crate) limits: Limits,
    pub(crate) start_time: Instant,
    pub(crate) stop: Arc<AtomicBool>,
    pub(crate) display: SearchDisplay,
    pub(crate) search_params: SearchParams,
    pub(crate) overhead: u64,
    pub(crate) threads: usize,
    pub(crate) thread_id: usize,
    // Each thread writes only its own slot.
    node_slots: Arc<[NodeSlot]>,
    pub(crate) mvvlva_victim: [i32; 8],
    pub(crate) mvvlva_attacker: [i32; 8],
    pub(crate) see_values: [i32; 8],
    lmr_table: Box<[i16; MAX_PLY + 1]>,
}

impl SearchConfig {
    pub(crate) fn new(
        limits: Limits,
        start_time: Instant,
        stop: Arc<AtomicBool>,
        overhead: u64,
        search_params: SearchParams,
    ) -> Self {
        Self::new_full(limits, start_time, stop, overhead, SearchDisplay::DEFAULT, search_params)
    }

    pub(crate) fn new_full(
        limits: Limits,
        start_time: Instant,
        stop: Arc<AtomicBool>,
        overhead: u64,
        display: SearchDisplay,
        search_params: SearchParams,
    ) -> Self {
        let (mvvlva_victim, mvvlva_attacker) = Self::build_mvvlva(&search_params);
        let see_values = see::see_values(&search_params);
        let lmr_table = Self::build_lmr_table();

        Self {
            limits,
            start_time,
            stop,
            overhead,
            display,
            search_params,
            threads: 1,
            thread_id: 0,
            node_slots: Self::node_slots(1),
            mvvlva_victim,
            mvvlva_attacker,
            see_values,
            lmr_table,
        }
    }

    pub(crate) fn set_threads(&mut self, threads: usize) {
        self.threads = threads;
        self.node_slots = Self::node_slots(threads);
    }

    #[cfg(feature = "datagen")]
    pub(crate) fn reset(&mut self) {
        self.start_time = Instant::now();
        self.stop.store(false, Ordering::Relaxed);
        for slot in &*self.node_slots {
            slot.nodes.store(0, Ordering::Relaxed);
        }
    }

    // Reduction in LMR_SCALE units.
    #[inline(always)]
    fn lmr(&self, depth: i32, move_count: usize) -> i32 {
        let sp = &self.search_params;
        let base = sp.lmr_base * LMR_SCALE / 100;
        let div = sp.lmr_divisor * LMR_SCALE / 100;
        let log_depth = i32::from(self.lmr_table[depth as usize]);
        let log_moves = i32::from(self.lmr_table[move_count]);

        base + log_depth * log_moves / div
    }

    fn node_slots(threads: usize) -> Arc<[NodeSlot]> { (0..threads).map(|_| NodeSlot::default()).collect() }

    // Most Valuable Victim, Least Valuable Attacker.
    fn build_mvvlva(sp: &SearchParams) -> ([i32; 8], [i32; 8]) {
        let mut victim = [0; 8];
        let mut attacker = [0; 8];

        macro_rules! map {
            ($pt:ident, $v:expr, $a:expr) => {
                victim[PieceType::$pt] = $v;
                attacker[PieceType::$pt] = $a;
            };
        }
        map!(Pawn, sp.mvvlva_v_pawn, sp.mvvlva_a_pawn);
        map!(Knight, sp.mvvlva_v_knight, sp.mvvlva_a_knight);
        map!(Bishop, sp.mvvlva_v_bishop, sp.mvvlva_a_bishop);
        map!(Rook, sp.mvvlva_v_rook, sp.mvvlva_a_rook);
        map!(Queen, sp.mvvlva_v_queen, sp.mvvlva_a_queen);
        map!(King, sp.mvvlva_v_king, sp.mvvlva_a_king);
        (victim, attacker)
    }

    // R(d, m) = base + ln(d) · ln(m) / divisor.
    fn build_lmr_table() -> Box<[i16; MAX_PLY + 1]> {
        let scale = LMR_SCALE as f64;
        let mut lut = Box::new([0i16; MAX_PLY + 1]);
        for i in 1..=MAX_PLY {
            lut[i] = ((i as f64).ln() * scale).round() as i16;
        }
        lut
    }
}

#[derive(Clone, Copy)]
pub(super) struct PvLine {
    pub(super) moves: [Move; MAX_PLY],
    pub(super) len:   usize,
}

impl PvLine {
    pub(super) const fn new() -> Self { Self { moves: [Move::null(); MAX_PLY], len: 0 } }

    fn compose(&mut self, mv: Move, tail: &PvLine) {
        let n = tail.len.min(MAX_PLY - 1);
        self.moves[0] = mv;
        self.moves[1..=n].copy_from_slice(&tail.moves[..n]);
        self.len = 1 + n;
    }

    #[inline(always)]
    pub(super) fn get(&self, idx: usize) -> Option<Move> { if idx < self.len { Some(self.moves[idx]) } else { None } }
}

impl Default for PvLine {
    fn default() -> Self { Self::new() }
}

// Aligned so one thread's node counter never shares a cache line with another's.
#[repr(align(64))]
#[derive(Default)]
struct NodeSlot {
    nodes: AtomicU64,
}

const _: () = assert!(size_of::<NodeSlot>() == 64);
const _: () = assert!(align_of::<NodeSlot>() == 64);

#[derive(Clone, Copy)]
pub(super) struct PvSnapshot {
    pub(super) depth:   i32,
    pub(super) time_ms: u128,
    pub(super) score:   Score,
    pub(super) line:    PvLine,
}

pub(crate) struct SearchResult {
    pub(crate) best_move: Move,
    pub(crate) depth: i32,
    pub(crate) score: Score,
    pub(crate) nodes: u64,
    sel_depth: i32,
    pv: PvLine,
    history: VecDeque<PvSnapshot>,
}

#[repr(align(64))]
pub(crate) struct Searcher<'cfg, 'tt, 'h> {
    pos:              Position,
    accumulator:      I16x8,
    cfg:              &'cfg SearchConfig,
    tt:               &'tt TranspositionTable,
    pub(crate) nodes: u64,
    sel_depth:        i32,
    stack:            Box<[Stack; MAX_PLY + 2]>,
    #[cfg(not(feature = "nostore"))]
    rowboard:         RowBoard,
    #[cfg(not(feature = "nostore"))]
    rb_snapshots:     Box<[RbSnapshot; MAX_PLY + 2]>,
    history:          &'h mut History,
    // Keyed by pawn_key.
    pawn_cache:       PawnCache,
    eval_params:      EvalParams<i32>,
    zobrist_trail:    Vec<u64>,
    // Prevents nested null-move verification.
    is_nmp_verif:     bool,
    tm:               TimeManager,
    root_pos:         Position,
    root_moves:       Vec<RootMove>,
    prev_pv:          PvLine,
    prev_score:       Score,
    iter_depth:       i32,
    last_print:       u128,
    pv_history:       VecDeque<PvSnapshot>,
}

const _: () = assert!(align_of::<Searcher<'_, '_, '_>>() == 64);

impl<'cfg, 'tt, 'h> Searcher<'cfg, 'tt, 'h> {
    pub(crate) fn new(
        cfg: &'cfg SearchConfig,
        pos: &Position,
        trail: &[u64],
        tt: &'tt TranspositionTable,
        history: &'h mut History,
    ) -> Self {
        let tm = Self::build_tm(cfg, pos);
        let root_moves = gen_legal_moves(pos).iter().map(|&mv| RootMove::new(mv)).collect();
        let mut zobrist_trail = Vec::with_capacity(1024);
        let keep = trail.len().min(pos.halfmove_clock as usize + 1);
        zobrist_trail.extend_from_slice(&trail[trail.len() - keep..]);
        Self {
            pos: *pos,
            accumulator: pos.psqt_accumulator(),
            cfg,
            tt,
            nodes: 0,
            sel_depth: 0,
            stack: boxed_array(Stack::default()),
            #[cfg(not(feature = "nostore"))]
            rowboard: RowBoard::from_position(pos),
            #[cfg(not(feature = "nostore"))]
            rb_snapshots: boxed_array(RbSnapshot::default()),
            history,
            pawn_cache: PawnCache::new(),
            eval_params: EvalParams::<i32>::from_const(),
            zobrist_trail,
            is_nmp_verif: false,
            tm,
            root_pos: *pos,
            root_moves,
            prev_pv: PvLine::new(),
            prev_score: -Score::INF,
            iter_depth: 0,
            last_print: 0,
            pv_history: VecDeque::new(),
        }
    }

    #[cfg(any(test, feature = "datagen"))]
    #[inline]
    pub(crate) fn best_move(&self) -> Option<Move> { self.root_moves.first().map(|rm| rm.mv) }

    #[cfg(feature = "datagen")]
    #[inline]
    pub(crate) fn best_score(&self) -> Option<i32> { self.root_moves.first().map(|rm| rm.score.raw()) }

    fn build_tm(cfg: &SearchConfig, pos: &Position) -> TimeManager {
        let phase = i32::from(pos.psqt_accumulator().to_array()[LANE_PHASE]);
        let game_ply = u64::from(pos.fullmove_number.saturating_sub(1)) * 2 + u64::from(pos.stm == Color::Black);
        TimeManager::new(&cfg.limits, cfg.start_time, pos.stm, cfg.overhead, phase, game_ply, &cfg.search_params)
    }

    /// The last completed iteration supplies the move if a later one is interrupted.
    pub(crate) fn iterative_deepening(&mut self) -> Option<SearchResult> {
        let sp = &self.cfg.search_params;
        self.history.params = HistoryParams::from(sp);
        self.nodes = 0;

        if !self.cfg.limits.silent && self.cfg.display.go_pretty && self.cfg.limits.protocol == Protocol::Uci {
            tui::clear_screen();
        }

        if let Some(perft_depth) = self.cfg.limits.perft {
            let mut board = self.root_pos;
            let mut acc = board.psqt_accumulator();
            let nodes = crate::tools::perft::perft(&mut board, perft_depth, &mut acc, self.cfg.limits.perft_bulk);
            println!("Nodes searched: {nodes}");
            return None;
        }

        if !self.root_moves.is_empty() && !self.cfg.limits.searchmoves.is_empty() {
            self.root_moves.retain(|rm| self.cfg.limits.searchmoves.contains(&rm.mv));
            if self.root_moves.is_empty() && !self.cfg.limits.silent {
                eprintln!("info string error: no legal moves match searchmoves");
            }
        }

        if self.root_moves.is_empty() {
            return None;
        }

        let depth_limit = match (self.cfg.limits.mate, self.cfg.limits.depth) {
            (Some(mate_d), _) => (mate_d * 2).min(MAX_DEPTH),
            (_, d) if d > 0 => d,
            _ => MAX_DEPTH,
        };

        let root_acc = self.accumulator;
        let mut last_iter_ms = 0;
        let mut completed_depth = 0;

        // .-- Forced Root Move
        // | With one legal move the score cannot change the choice; keep only
        // | tm_single_root percent of the soft budget for the next move.
        if self.root_moves.len() == 1 {
            self.tm.scale_base_soft(f64::from(sp.tm_single_root) / 100.0);
        }

        // .-- Iterative Deepening
        // | Each depth reuses the previous iteration's TT entries and root move order.
        // | Under Lazy SMP, threads run this loop independently over the shared TT.
        for depth in 1..=depth_limit {
            self.iter_depth = depth;
            let elapsed_ms = self.tm.elapsed().as_millis() as u64;
            let prev_depth_ms = elapsed_ms.saturating_sub(last_iter_ms);
            last_iter_ms = elapsed_ms;

            // Fixed movetime is for this move alone; there's no later move to save it for.
            let clocked = self.cfg.limits.movetime == 0;
            if self.cfg.thread_id == 0
                && depth > 1
                && ((clocked && self.tm.should_stop(elapsed_ms, prev_depth_ms, sp))
                    || (self.cfg.limits.softnodes > 0 && self.node_count() >= self.cfg.limits.softnodes))
            {
                break;
            }

            // .-- Proven Mate Bailout
            // | We've found a forced mate, so there's no point searching further.
            if self.cfg.thread_id == 0
                && self.tm.is_finite_budget()
                && (self.prev_score >= Score::mate_in(3) || self.prev_score == Score::mated_in(2))
            {
                break;
            }

            if self.check_signals() {
                break;
            }

            // A move that never becomes best keeps its previous PV unless we clear it here.
            for rm in &mut self.root_moves {
                rm.pv.len = 0;
            }

            // .-- Aspiration Windows (~42 Elo)
            // | Scores usually don't change much between iterations,
            // | so a narrow window around the previous score gets us more cutoffs.
            let mut delta = sp.asp_initial;
            let mut alpha = -Score::INF;
            let mut beta = Score::INF;

            if depth >= sp.asp_depth {
                alpha = self.prev_score - delta;
                beta = self.prev_score + delta;
                if alpha.is_loss() {
                    alpha = -Score::INF;
                }
                if beta.is_win() {
                    beta = Score::INF;
                }
            }

            let mut aborted = false;

            // .-- Aspiration Fail-High Reduction (~10 Elo)
            // | Repeated fail-highs get expensive, so spend less depth on each retry.
            let mut asp_reduction = 0;

            loop {
                self.pos = self.root_pos;
                self.accumulator = root_acc;
                #[cfg(not(feature = "nostore"))]
                {
                    self.rowboard = RowBoard::from_position(&self.pos);
                }

                let retry_depth = (depth - asp_reduction).max(1);

                // root_moves is still in last iteration's order,
                // so root_moves[0] can miss a fail-high on another move.
                let Ok(score) = self.negamax::<RootNode>(retry_depth, alpha, beta, 0, 0, false) else {
                    aborted = true;
                    break;
                };

                if score <= alpha {
                    self.print_bound(depth, score, tui::ScoreBound::Upper);
                    asp_reduction = 0;
                    if !alpha.is_mate() && !beta.is_mate() {
                        beta = beta.lerp(alpha, sp.asp_narrow);
                    }
                    alpha = score - delta;
                    if alpha.is_loss() {
                        alpha = -Score::INF;
                    }
                } else if score >= beta {
                    // Earlier moves scored below beta, so the first match is the cutoff move.
                    // Rotate it to the front; sorting would mix scores from different depths.
                    if let Some(i) = self.root_moves.iter().position(|rm| rm.score == score) {
                        self.root_moves[..=i].rotate_right(1);
                    }
                    self.print_bound(depth, score, tui::ScoreBound::Lower);
                    asp_reduction = (asp_reduction + 1).min(sp.asp_reduction_max);
                    beta = score + delta;
                    if beta.is_win() {
                        beta = Score::INF;
                    }
                } else {
                    break;
                }

                delta += (delta / sp.asp_widen_div).max(1);
            }

            if aborted {
                if self.prev_pv.get(0).is_some_and(|prev| prev != self.root_moves[0].mv) {
                    self.print_info(depth - 1, self.prev_score, &self.prev_pv);
                }
                break; // don't sort an incomplete iteration; its scores come from different depths.
            }

            self.root_moves.sort_by_key(|m| Reverse(m.score));

            let score = self.root_moves[0].score;

            self.tm.update(
                &Iteration {
                    depth,
                    best_move_changed: self.prev_pv.get(0).is_some_and(|prev| prev != self.root_moves[0].mv),
                    root_moves: self.root_moves.len(),
                    best_nodes: self.root_moves[0].nodes,
                    total_nodes: self.nodes,
                    score: score.raw(),
                    prev_score: self.prev_score.raw(),
                },
                sp,
            );

            self.prev_pv = *self.root_moves[0].pv;
            self.prev_score = score;
            completed_depth = depth;
            self.print_info(depth, self.prev_score, &self.prev_pv);

            let time_ms = self.tm.elapsed().as_millis().max(1);
            self.pv_history
                .push_back(PvSnapshot { depth, time_ms, score: self.prev_score, line: self.prev_pv });

            if self.pv_history.len() > 30 {
                self.pv_history.pop_front();
            }
        }

        Some(SearchResult {
            best_move: self.prev_pv.get(0).unwrap_or(self.root_moves[0].mv),
            depth:     completed_depth,
            score:     self.prev_score,
            nodes:     self.nodes,
            sel_depth: self.sel_depth,
            pv:        self.prev_pv,
            history:   std::mem::take(&mut self.pv_history),
        })
    }

    pub(crate) fn print_result(&self, result: &SearchResult, nodes: u64) {
        if self.cfg.limits.silent || !self.cfg.display.post {
            return;
        }
        let data = self.search_info_data(
            result.depth,
            result.sel_depth,
            result.score,
            &result.pv,
            &result.history,
            nodes,
            tui::ScoreBound::Exact,
        );
        tui::print_line(self.cfg.limits.protocol, &data);
    }

    // We do negamax instead of minimax because the zero-sum symmetry folds both
    // players into one recursion. Scores are side-to-move relative, negated at
    // every return, and NodeType stays three-way instead of six.
    //
    // Returns Err once check_signals calls for a stop.
    fn negamax<N: NodeType>(
        &mut self,
        mut depth: i32,
        mut alpha: Score,
        mut beta: Score,
        ply: usize,
        last_critical_ply: usize,
        cut_node: bool,
    ) -> Result<Score, SearchAborted> {
        if depth <= 0 {
            return self.qsearch::<N>(alpha, beta, ply, None, 0);
        }

        self.stack[ply].pv.len = 0;
        let sp = &self.cfg.search_params;

        if self.nodes.is_multiple_of(NODE_CHECK_INTERVAL) && self.check_signals() {
            return Err(SearchAborted);
        }

        self.nodes += 1;

        if self.is_draw(ply) {
            return Ok(Score::draw(self.nodes));
        }

        self.sel_depth = self.sel_depth.max(ply as i32);

        if ply >= MAX_PLY {
            return Ok(self.max_ply_score(ply));
        }

        // Grandchildren share these slots, so reset them once for the whole subtree.
        self.stack[ply + 2].cutoff_count = 0;
        self.stack[ply + 2].killers = [Move::null(); 2];

        // .-- Mate Distance Pruning
        // | We know how close a mate can be at this ply, so don't search beyond it.
        // | Root still needs every move scored.
        if !N::ROOT {
            alpha = alpha.max(Score::mated_in(ply));
            beta = beta.min(Score::mate_in(ply + 1));
            if alpha >= beta {
                return Ok(alpha);
            }
        }

        let alpha_orig = alpha;
        let excluded = self.stack[ply].excluded;

        // .-- TT Probe (~128 Elo)
        // | Have we seen this position before?
        // | Different move orders often reach the same position,
        // | and a deep enough entry can save us another search.
        // |
        // | Singular verification excludes the TT move, so the stored
        // | score can't tell us whether that move stands alone.
        let tt_data = if excluded.is_null() { self.tt.probe(&self.pos, ply) } else { TtData::NONE };
        let tt_pv = N::PV || tt_data.pv;
        let tt_cutoff = !N::PV && tt_data.depth >= depth && tt::can_cutoff(tt_data.bound, tt_data.score, alpha, beta);

        #[cfg(feature = "mvpstats")]
        if excluded.is_null() {
            crate::engine::mvpstats::record_main_tt(tt_data.bound != tt::Bound::None, tt_cutoff);
        }

        if tt_cutoff {
            return Ok(tt_data.score);
        }

        let checkers = self.rb_checkers();
        let in_check = checkers.is_not_empty();
        let stm = self.pos.stm;
        let opp = stm.opposite();

        // .-- Check Extension (~11 Elo)
        // | A check can lead straight into a tactic, so search the evasion too.
        if in_check && ply < 2 * self.iter_depth as usize {
            depth += 1;
        }

        // .-- Static Eval
        // | A score for the position without searching moves, used by pruning.
        let raw_eval = if in_check {
            Score::NONE
        } else if !tt_data.eval.is_none() {
            tt_data.eval
        } else {
            self.evaluate()
        };

        // .-- Correction History
        // | The same pawn or piece structure can make static eval consistently too high or low.
        // | Correction history learns that bias from the gap between static eval and search score.
        let static_eval = if in_check { Score::NONE } else { self.corrected_eval(raw_eval, ply) };

        // Positions in check have no static eval, but we still need the previous
        // one to judge whether that side's next position is improving.
        let prev_eval = if ply >= 2 { self.stack[ply - 2].static_eval } else { Score::NONE };
        self.stack[ply].static_eval = if in_check { prev_eval } else { static_eval };

        // .-- Improving Flag
        // | Has our position strengthened since our last turn?
        // | Without an earlier eval to compare against, count it as improving.
        let improving = !in_check && (prev_eval.is_none() || static_eval > prev_eval);

        // .-- TT-Clamped Eval
        // | A mate score is a distance, not an evaluation, so we don't use it to clamp static eval.
        let tt_clamped_eval = if tt_data.score.is_mate() {
            static_eval
        } else {
            tt::clamp_to_bound(tt_data.bound, tt_data.score, static_eval)
        };

        if !N::PV && !in_check && excluded.is_null() {
            // .-- Reverse Futility Pruning (~52 Elo)
            // | If eval clears beta by the margin, prune without searching.
            // | Blend the result toward beta to temper the unsearched estimate.
            if depth <= sp.rfp_depth && !tt_clamped_eval.is_mate() {
                let margin = sp.rfp_base_margin + sp.rfp_margin * (depth - improving as i32) + sp.rfp_quad_margin * depth * depth;

                if tt_clamped_eval - margin >= beta {
                    return Ok(tt_clamped_eval.lerp(beta, sp.rfp_blend));
                }
            }

            // .-- Razoring (~17 Elo)
            // | If eval is far below alpha, let qsearch see if tactics can
            // | save the position before committing to a full-depth search.
            if depth <= sp.razoring_depth && static_eval + sp.razoring_margin * depth < alpha && alpha.abs() < 2000 {
                let score = self.qsearch::<N>(alpha, beta, ply, None, 0)?;
                if score <= alpha {
                    return Ok(score);
                }
            }

            // .-- Null Move Pruning (~85 Elo)
            // | Give the opponent a free move. If we still beat beta,
            // | assume a legal move can do the same and skip the full search.
            // | With only pawns left, passing can be better than moving. That's zugzwang.
            if !self.stack[ply].is_null
                && !self.is_nmp_verif
                && depth >= sp.nmp_min_depth
                && tt_clamped_eval - sp.nmp_margin >= beta
                && self.pos.has_non_pawn_material(stm)
            {
                let eval_r = ((tt_clamped_eval - beta) / sp.nmp_eval_divisor).min(sp.nmp_eval_max);
                let r = sp.nmp_base_r + depth / sp.nmp_depth_divisor + eval_r;
                let null_depth = (depth - r - sp.nmp_ply_offset).max(0);

                self.stack[ply].moved_pt = PieceType::None;
                self.stack[ply + 1].is_null = true;

                let undo = self.pos.make_null_move();
                self.zobrist_trail.push(self.pos.hash);

                let score = -self.negamax::<NonPvNode>(null_depth, -beta, -beta + 1, ply + 1, ply + 1, !cut_node)?;

                self.zobrist_trail.pop();
                self.pos.unmake_null_move(&undo);
                self.stack[ply + 1].is_null = false;

                if score >= beta && !score.is_loss() {
                    let null_score = if score.is_win() { beta } else { score };

                    // .-- NMP Verification Search (~1 Elo)
                    // | A deep null-move cutoff might be a zugzwang or a false cutoff.
                    // | Verify it with null move pruning disabled; shallow nodes skip the cost.
                    if depth <= sp.nmp_verif_min_depth {
                        return Ok(null_score);
                    }

                    self.is_nmp_verif = true;
                    let verif_score = self.negamax::<NonPvNode>(null_depth, beta - 1, beta, ply, last_critical_ply, false)?;
                    self.is_nmp_verif = false;

                    if verif_score >= beta {
                        return Ok(null_score);
                    }
                }
            }
        }

        // .-- Internal Iterative Reduction (~14 Elo)
        // | Without a TT move to guide ordering, search a little shallower
        // | to find one for later visits.
        if !N::ROOT && excluded.is_null() && depth >= sp.iir_depth && tt_data.mv.is_none() {
            depth -= sp.iir_reduction;
        }

        // We scan pins once per node and reuse them for legality and SEE.
        let pins = Pins::new(&self.pos);
        let ksq = pins.king(stm);
        let pinned = pins.pinned(stm);

        // .-- ProbCut (~4 Elo)
        // | If a shallow search clears beta comfortably, the full-depth search likely will too.
        // | SEE and qsearch filter captures before the reduced-depth search.
        let probcut_beta = beta + sp.probcut_margin;
        let probcut_depth = (depth - sp.probcut_reduction).max(1);
        let tt_blocks_probcut = tt_data.depth >= probcut_depth
            && matches!(tt_data.bound, tt::Bound::Upper | tt::Bound::Exact)
            && tt_data.score < probcut_beta;

        if !N::PV && !in_check && excluded.is_null() && depth >= sp.probcut_depth_min && !beta.is_mate() && !tt_blocks_probcut {
            let mut picker = MovePicker::new_qsearch(tt_data.mv.filter(|mv| mv.is_capture()), self.cfg, pins, false);

            self.rb_snapshot(ply);

            while let Some(mv) = picker.next(&self.pos, self.rb_rows(), self.history) {
                if !is_legal(&self.pos, mv, ksq, pinned, checkers, opp) {
                    continue;
                }

                if !see_ge(&self.pos, mv, probcut_beta - static_eval, &pins, &self.cfg.see_values) {
                    continue;
                }

                let undo = self.push_move(mv, ply);
                self.tt.prefetch(self.pos.hash);

                let mut score = -self.qsearch::<NonPvNode>(-probcut_beta, -probcut_beta + 1, ply + 1, Some(mv.to()), 0)?;
                if score >= probcut_beta {
                    score = -self.negamax::<NonPvNode>(
                        probcut_depth,
                        -probcut_beta,
                        -probcut_beta + 1,
                        ply + 1,
                        last_critical_ply,
                        !cut_node,
                    )?;
                }

                self.pop_move(mv, ply, undo);

                if score >= probcut_beta {
                    self.tt
                        .store(self.pos.hash, ply, probcut_depth + 1, score, mv, tt::Bound::Lower, tt_pv, raw_eval);

                    if score.is_mate() {
                        return Ok(score);
                    }

                    return Ok(score.lerp(beta, sp.probcut_blend));
                }
            }
        }

        let tt_move = tt_data.mv.filter(|&mv| is_legal(&self.pos, mv, ksq, pinned, checkers, opp));
        let mut tt_extension = i32::from(N::PV && depth == 1 && tt_move.is_some() && tt_data.score.is_mate() && tt_data.depth > 0);

        // .-- Singular Extensions
        // | A strong TT move may be holding the position together.
        // | Search the alternatives against a bound below its score; if none reaches it, extend.
        if !N::PV
            && excluded.is_null()
            && let Some(mv) = tt_move
            && depth >= sp.singext_min_depth
            && tt_data.depth >= depth - sp.singext_tt_depth
            && tt_data.bound != tt::Bound::Upper
            && !tt_data.score.is_mate()
        {
            let sing_beta = (tt_data.score - depth * sp.singext_margin).max(-Score::MATE_BOUND);
            let sing_depth = (depth - 1) / sp.singext_depth_div;

            // Verification runs at this ply and overwrites stack[ply].
            let saved = self.stack[ply];
            self.stack[ply].excluded = mv;
            let sing_score = self.negamax::<NonPvNode>(sing_depth, sing_beta - 1, sing_beta, ply, ply, cut_node)?;
            self.stack[ply] = saved;

            if sing_score < sing_beta {
                tt_extension = 1;
                tt_extension += i32::from(sing_score < sing_beta - sp.singext_double_margin);
            } else if sing_score >= beta {
                // .-- Multicut (~15 Elo)
                // | The search still clears beta without the TT move, so this is a multicut.
                // | Mate distances are unreliable with that move excluded, therefore return
                // | beta for mates and the score itself otherwise.
                return Ok(if sing_score.is_mate() { beta } else { sing_score });
            }
        }

        // .-- Move loop ----------------------------------------------------------------

        let threats = if N::ROOT { Bitboard::EMPTY } else { self.rb_attacked_squares(opp) };
        let (cont1, cont2, cont4) = if N::ROOT { Default::default() } else { cont_contexts(&self.stack[..], ply) };
        let lmp_scale = (sp.lmp_scale + if improving { sp.lmp_imp } else { -sp.lmp_imp }).max(0);

        if !N::ROOT {
            self.stack[ply].quiet_count = 0;
            self.stack[ply].capture_count = 0;
        }

        let mut picker = MovePicker::new(tt_move, self.cfg, pins, self.stack[ply].killers, threats, cont1, cont2, cont4);
        self.rb_snapshot(ply);

        let mut move_count = 0usize;
        let mut best_score = -Score::INF;
        let mut best_move = Move::null();

        loop {
            let mv = if N::ROOT {
                if move_count >= self.root_moves.len() {
                    break;
                }
                self.root_moves[move_count].mv
            } else {
                let Some(mv) = picker.next(&self.pos, self.rb_rows(), self.history) else {
                    break;
                };
                if mv == excluded || !is_legal(&self.pos, mv, ksq, pinned, checkers, opp) {
                    continue;
                }
                mv
            };

            let mut pushed_quiet = false;

            if !N::ROOT {
                if mv.uses_quiet_history() && self.stack[ply].quiet_count < MAX_TRACKED_QUIETS {
                    let count = self.stack[ply].quiet_count;
                    self.stack[ply].quiet_moves[count] = mv;
                    self.stack[ply].quiet_count += 1;
                    pushed_quiet = true;
                }

                if !N::PV && !in_check && !mv.is_tactical() && !best_score.is_loss() {
                    // .-- Futility Pruning (~10 Elo)
                    // | At shallow depth, skip quiet moves whose eval is too low to raise alpha.
                    if depth <= sp.fp_depth {
                        let futility_eval = static_eval + sp.fp_margin * depth;
                        if futility_eval <= alpha && !self.pos.gives_check(mv) {
                            best_score = best_score.max(futility_eval);
                            continue;
                        }
                    }

                    // .-- Late Move Pruning (~14 Elo)
                    // | At shallow depth, later quiet moves are less likely to be the best.
                    if depth <= sp.lmp_depth && move_count as i32 >= sp.lmp_base + lmp_scale * depth * depth / 100 {
                        picker.skip_quiets();
                        continue;
                    }

                    // .-- History Pruning (~7 Elo)
                    // | Deeply negative history makes a quiet move a poor candidate at shallow depth.
                    // | Killers are exempt; a killer's history can be poor in general
                    // | and still be saving in this position.
                    if depth <= sp.hist_prune_depth && mv != self.stack[ply].killers[0] && mv != self.stack[ply].killers[1] {
                        let pt = self.pos.expect_piece_at(mv.from());
                        let hist = self.history.score_quiet(stm, pt, mv.from(), mv.to(), threats, cont1, cont2, cont4);

                        if hist < -sp.hist_prune_margin * depth {
                            continue;
                        }
                    }
                }
            }

            // .-- Late Move Reductions (~90 Elo; ~21 Elo at root)
            // | Later quiets are less likely to beat alpha, so scout them at reduced depth.
            // | A reduced scout that beats alpha gets a full-depth re-search.
            let mut reduction = if depth >= sp.lmr_min_depth && move_count >= 1 && !mv.is_tactical() && !in_check {
                let mut r = self.cfg.lmr(depth, move_count + 1);
                if !N::ROOT {
                    let pt = self.pos.expect_piece_at(mv.from());
                    let hist = self.history.score_quiet(stm, pt, mv.from(), mv.to(), threats, cont1, cont2, cont4);
                    let is_killer = mv == self.stack[ply].killers[0] || mv == self.stack[ply].killers[1];

                    r -= sp.lmr_killer_bonus * i32::from(is_killer);
                    r -= sp.lmr_threat_bonus * self.pos.new_threats(pt, mv.from(), mv.to()).popcount() as i32;
                    // Earlier sibling moves saw frequent child cutoffs, so late quiets rarely improve alpha.
                    r += sp.lmr_fhc_malus * i32::from(self.stack[ply + 1].cutoff_count > sp.lmr_fhc_cutoff);
                    // Ease reductions the deeper we get past the last reduced scout or null move.
                    r -= sp.lmr_critical_bonus * (ply as i32 - last_critical_ply as i32).min(sp.lmr_critical_cap);
                    r -= sp.lmr_tt_pv_bonus * i32::from(tt_pv);
                    r += sp.lmr_non_improving_malus * i32::from(!improving);
                    if cut_node {
                        r += sp.lmr_cutnode_malus;
                        // A deep TT entry that failed to cut off argues against over-reducing.
                        r -= sp.lmr_tt_cutnode_bonus * i32::from(tt_data.depth >= depth);
                    }
                    r -= hist / sp.lmr_hist_div;
                }
                // Spread helper reductions around main's curve so threads explore distinct subtrees.
                if self.cfg.thread_id > 0 {
                    let salt = (self.cfg.thread_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
                    let mix = self.pos.hash.wrapping_add(u64::from(mv.inner())).wrapping_mul(salt);
                    r += (mix >> 56) as i32 - 128;
                }
                let max_r = (depth - sp.lmr_retained).max(0) * LMR_SCALE;
                r.clamp(0, max_r) / LMR_SCALE
            } else {
                0
            };

            let lmr_depth = depth - reduction;

            // .-- SEE Pruning (~20 Elo)
            // | SEE is reliable for captures, but only a rough guide for quiets,
            // | whose value may lie in threats and follow-ups elsewhere.
            if !in_check && !N::PV && !best_score.is_loss() && (mv.is_capture() || lmr_depth <= sp.see_quiet_depth) {
                let margin =
                    if mv.is_capture() { -sp.see_capture_margin * depth } else { -sp.see_quiet_margin * lmr_depth * lmr_depth };

                if !see_ge(&self.pos, mv, margin, &pins, &self.cfg.see_values) {
                    continue;
                }
            }

            let extension = if Some(mv) == tt_move { tt_extension } else { 0 };
            let nodes_before = self.nodes;

            let undo = self.push_move(mv, ply);
            self.tt.prefetch(self.pos.hash);

            // .-- Gives-Check LMR Adjustment (~4 Elo)
            // | A checking move forces a reply, so reduce it less.
            if self.rb_checkers().is_not_empty() {
                reduction = (reduction - sp.lmr_check_bonus).max(0);
            }

            move_count += 1;

            if N::ROOT {
                self.print_currmove(depth, mv, move_count);
            }

            // Singular extensions can stack across plies, so cap depth to keep LMR lookups in bounds.
            let mut search_depth = (depth - 1 + extension).min(MAX_DEPTH);

            // .-- Principal Variation Search (~14 Elo)
            // | Search the first move with the full window; scout later moves at zero width.
            // | Re-search reduced fail-highs at full depth, and improvements below beta
            // | with the full window.
            let score = if move_count == 1 {
                -self.negamax::<N::Next>(search_depth, -beta, -alpha, ply + 1, last_critical_ply, !N::PV && !cut_node)?
            } else {
                // .-- LMR Scout
                // | Probe at reduced depth with a zero window; re-search at search_depth ± 1 on a fail-high.
                let scout_cut = reduction > 0 || !cut_node;
                let reduced_depth = search_depth - reduction;
                let mut score = -self.negamax::<NonPvNode>(reduced_depth, -alpha - 1, -alpha, ply + 1, ply + 1, scout_cut)?;

                if score > alpha && reduction > 0 {
                    let do_deeper = score > best_score + sp.lmr_deeper_base + sp.lmr_deeper_depth * search_depth;
                    let do_shallower = score < best_score + sp.lmr_shallower_base;
                    search_depth = (search_depth + i32::from(do_deeper) - i32::from(do_shallower)).min(MAX_DEPTH);

                    if search_depth > reduced_depth {
                        score =
                            -self.negamax::<NonPvNode>(search_depth, -alpha - 1, -alpha, ply + 1, last_critical_ply, !cut_node)?;

                        // .-- Post-LMR Continuation History (~8 Elo)
                        // | Reward quiets that still cut at full depth; penalize those that fall back below alpha.
                        if mv.uses_quiet_history() && (score <= alpha || score >= beta) {
                            let pt = self.stack[ply].moved_pt;
                            let bonus = (depth * depth * sp.hist_bonus_mult).min(sp.hist_bonus_cap);
                            let delta = if score <= alpha { -bonus } else { bonus };

                            self.history.update_conthist(stm, pt, mv.to(), cont1, cont2, cont4, delta);
                        }
                    }
                }

                if score > alpha && score < beta {
                    score = -self.negamax::<N::Next>(search_depth, -beta, -alpha, ply + 1, last_critical_ply, false)?;
                }

                score
            };

            self.pop_move(mv, ply, undo);

            if N::ROOT {
                let rm = &mut self.root_moves[move_count - 1];
                // Count this move's nodes across aspiration retries for time management.
                rm.nodes += self.nodes - nodes_before;

                // A fail-low gives only an upper bound, not a useful score for ordering.
                // Stable sorting keeps these moves in their previous iteration's order.
                if move_count == 1 || score > alpha {
                    rm.score = score;
                    rm.pv.compose(mv, &self.stack[ply + 1].pv);
                } else {
                    rm.score = -Score::INF;
                }
            }

            if score > best_score {
                best_score = score;
                best_move = mv;

                if score > alpha {
                    alpha = score;
                    let (current_stack, next_stack) = self.stack.split_at_mut(ply + 1);
                    current_stack[ply].pv.compose(mv, &next_stack[0].pv);
                }
            }

            if likely(alpha >= beta) {
                if !N::ROOT {
                    self.stack[ply].cutoff_count += 1;

                    #[cfg(feature = "mvpstats")]
                    self.record_cutoff_stats(mv, tt_move, ply, move_count);

                    // .-- History Gravity Heuristic (~95 Elo)
                    // | Reward the cutoff move and penalize earlier moves that failed.
                    // | Deeper cutoffs get larger bonuses, capped to limit any one update.
                    let bonus = (depth * depth * sp.hist_bonus_mult).min(sp.hist_bonus_cap);

                    if mv.uses_quiet_history() {
                        let pt = self.pos.expect_piece_at(mv.from());
                        self.history
                            .update_quiet(stm, pt, mv.from(), mv.to(), threats, cont1, cont2, cont4, bonus);

                        // .-- Killer Moves (~35 Elo)
                        // | The two most recent quiet moves to cause a beta cutoff at this ply.
                        if mv != self.stack[ply].killers[0] {
                            self.stack[ply].killers[1] = self.stack[ply].killers[0];
                            self.stack[ply].killers[0] = mv;
                        }

                        // .-- Quiet Malus (~25 Elo)
                        // | Cutoffs reward one move, so penalize earlier quiets too.
                        // | Otherwise, history only accumulates bonuses.
                        let quiet_limit = self.stack[ply].quiet_count - usize::from(pushed_quiet);
                        for &qm in &self.stack[ply].quiet_moves[..quiet_limit] {
                            let q_pt = self.pos.expect_piece_at(qm.from());
                            self.history
                                .update_quiet(stm, q_pt, qm.from(), qm.to(), threats, cont1, cont2, cont4, -bonus);
                        }
                    } else if mv.uses_capture_history() {
                        self.update_capture_history(mv, bonus);
                    }

                    // .-- Capture Malus
                    // | MVV-LVA favors material-rich captures; capture history learns which ones keep failing.
                    for i in 0..self.stack[ply].capture_count {
                        let cm = self.stack[ply].capture_moves[i];
                        self.update_capture_history(cm, -bonus);
                    }
                }
                break;
            }

            if !N::ROOT && mv.uses_capture_history() && self.stack[ply].capture_count < MAX_TRACKED_CAPTURES {
                let count = self.stack[ply].capture_count;
                self.stack[ply].capture_moves[count] = mv;
                self.stack[ply].capture_count += 1;
            }
        }

        // No legal moves means mate or stalemate. In singular verification,
        // the TT move is excluded; if it was the only legal move, fail low.
        if unlikely(move_count == 0) {
            return if !excluded.is_null() {
                Ok(alpha)
            } else if in_check {
                Ok(Score::mated_in(ply))
            } else {
                Ok(Score::ZERO)
            };
        }

        let bound = tt::Bound::from_score(best_score, alpha_orig, beta);

        // .-- TT store
        // | Singular verification excludes the TT move, so its bound can't represent the full position.
        if excluded.is_null() {
            self.tt.store(self.pos.hash, ply, depth, best_score, best_move, bound, tt_pv, raw_eval);
        }

        // .-- Correction History Update
        // | A tactical best move tells us little about static-eval bias.
        // | A fail-low can expose an overestimate; a fail-high, an underestimate.
        // | Compare against corrected static eval so tables learn only the remaining residual.
        if !in_check
            && excluded.is_null()
            && !best_move.is_null()
            && !best_move.is_tactical()
            && !best_score.is_mate()
            && !((bound == tt::Bound::Lower && best_score <= static_eval)
                || (bound == tt::Bound::Upper && best_score >= static_eval))
        {
            let diff = best_score - static_eval;
            let (c1, c2, c3, c4, c5) = cont_corr_contexts(&self.stack[..], ply);
            self.history.update_correction(
                stm, self.pos.pawn_key, self.pos.minor_key, self.pos.major_key, self.pos.non_pawn_key, c1, c2, c3, c4, c5, diff,
                depth,
            );
        }

        Ok(best_score)
    }

    // .-- Quiescence Search (~655 Elo)
    // | Searches captures and quiet queen promotions beyond the horizon to avoid
    // | scoring a position mid-tactic. In check, searches every evasion.
    fn qsearch<N: NodeType>(
        &mut self,
        mut alpha: Score,
        beta: Score,
        ply: usize,
        prev_to: Option<Square>,
        qs_ply: i32,
    ) -> Result<Score, SearchAborted> {
        self.stack[ply].pv.len = 0;
        let sp = &self.cfg.search_params;

        if self.nodes.is_multiple_of(NODE_CHECK_INTERVAL) && self.check_signals() {
            return Err(SearchAborted);
        }

        self.nodes += 1;

        if self.is_draw(ply) {
            return Ok(Score::draw(self.nodes));
        }

        self.sel_depth = self.sel_depth.max(ply as i32);

        if ply >= MAX_PLY {
            return Ok(self.max_ply_score(ply));
        }

        let alpha_orig = alpha;

        // .-- QSearch TT Probe (~22 Elo)
        // | PV nodes must search the line to rebuild the principal variation.
        let tt_data = self.tt.probe(&self.pos, ply);
        let tt_cutoff = !N::PV && tt::can_cutoff(tt_data.bound, tt_data.score, alpha, beta);

        #[cfg(feature = "mvpstats")]
        crate::engine::mvpstats::record_qs_tt(tt_data.bound != tt::Bound::None, tt_cutoff);

        if tt_cutoff {
            return Ok(tt_data.score);
        }

        let checkers = self.rb_checkers();
        let in_check = checkers.is_not_empty();
        let stm = self.pos.stm;
        let opp = stm.opposite();

        // .-- QSearch Evaluations & Evasions
        // | In check there is no stand-pat; the picker must generate every legal evasion.
        let (raw_eval, mut best_score) = if in_check {
            (Score::NONE, -Score::INF)
        } else {
            let raw_eval = if !tt_data.eval.is_none() {
                tt_data.eval
            } else {
                let phase = extract_phase(&self.accumulator);
                let lazy = self.corrected_eval(Score(evaluate_psqt(&self.pos, &self.accumulator, phase)), ply);
                let lazy_floor = lazy - lazy_eval_margin(&self.pos, phase, sp); // ~1 Elo
                if lazy_floor >= beta {
                    #[cfg(feature = "mvpstats")]
                    crate::engine::mvpstats::record_qs_standpat();
                    return Ok(lazy.lerp(beta, sp.qs_lazy_blend));
                }
                self.evaluate()
            };

            let eval = self.corrected_eval(raw_eval, ply);
            let stand_pat = if tt_data.score.is_mate() { eval } else { tt::clamp_to_bound(tt_data.bound, tt_data.score, eval) };
            if stand_pat >= beta {
                #[cfg(feature = "mvpstats")]
                crate::engine::mvpstats::record_qs_standpat();
                return Ok(stand_pat.lerp(beta, sp.qs_standpat_blend));
            }

            alpha = alpha.max(stand_pat);

            // .-- Delta Pruning (~20 Elo)
            // | If even the most valuable capture plus a margin can't bridge the gap to alpha, prune.
            let best_capturable = [PieceType::Queen, PieceType::Rook, PieceType::Bishop, PieceType::Knight, PieceType::Pawn]
                .into_iter()
                .find(|&pt| self.pos.pieces(pt, opp).is_not_empty())
                .map_or(0, |pt| self.cfg.mvvlva_victim[pt]);

            if stand_pat + best_capturable + sp.delta_margin < alpha {
                return Ok(alpha);
            }
            (raw_eval, stand_pat)
        };

        let mut move_count = 0;
        let mut best_move = Move::null();

        let pins = Pins::new(&self.pos);
        let ksq = pins.king(stm);
        let pinned = pins.pinned(stm);

        // .-- Quiescence TT Move (~9 Elo)
        let mut picker = MovePicker::new_qsearch(tt_data.mv, self.cfg, pins, in_check);
        let recapture_sq = if !in_check && qs_ply >= sp.qs_recapture_ply { prev_to } else { None };

        self.rb_snapshot(ply);

        while let Some(mv) = picker.next(&self.pos, self.rb_rows(), self.history) {
            if !is_legal(&self.pos, mv, ksq, pinned, checkers, opp) {
                continue;
            }

            // .-- Recapture-only Deep QS (~1 Elo)
            // | Past qs_recapture_ply, captures must continue the exchange on the
            // | square the opponent just moved to. Off-square captures cause mutual-
            // | attack soup (e.g. 30-bishop positions); forcing tactics this deep
            // | are recapture chains.
            if recapture_sq.is_some_and(|sq| mv.to() != sq) {
                continue;
            }

            // .-- QSearch SEE Pruning (~65 Elo)
            // | Prune moves whose destination-square exchange loses too much material.
            // | In check, even a losing capture may be the only legal evasion.
            if !in_check && !see_ge(&self.pos, mv, sp.qs_see_margin, &pins, &self.cfg.see_values) {
                continue;
            }

            let undo = self.push_move(mv, ply);
            move_count += 1;

            let score = -self.qsearch::<N>(-beta, -alpha, ply + 1, Some(mv.to()), qs_ply + 1)?;

            self.pop_move(mv, ply, undo);

            if score > best_score {
                best_score = score;
                best_move = mv;

                if score > alpha {
                    // Keep the PV going through qsearch instead of stopping at the search horizon.
                    let (current_stack, next_stack) = self.stack.split_at_mut(ply + 1);
                    current_stack[ply].pv.compose(mv, &next_stack[0].pv);

                    if score >= beta {
                        #[cfg(feature = "mvpstats")]
                        crate::engine::mvpstats::record_qs_move();
                        break;
                    }

                    alpha = score;
                }
            }
        }

        if in_check && move_count == 0 {
            return Ok(Score::mated_in(ply));
        }

        // .-- QSearch TT Store
        let bound = tt::Bound::from_score(best_score, alpha_orig, beta);
        self.tt
            .store_qs(self.pos.hash, ply, best_score, best_move, bound, N::PV || tt_data.pv, raw_eval);

        Ok(best_score)
    }

    #[inline]
    fn evaluate(&mut self) -> Score {
        let phase = extract_phase(&self.accumulator);
        let pawn = self.pawn_cache.probe(&self.pos);
        let features = SharedFeatures::with_pawn(&self.pos, &pawn, self.rb_store());
        Score(evaluate_generic::<i32>(&self.pos, &self.accumulator, phase, &self.eval_params, &features))
    }

    #[inline]
    fn corrected_eval(&self, raw_eval: Score, ply: usize) -> Score {
        #[cfg(feature = "nocorr")]
        let eval = {
            let _ = ply;
            raw_eval
        };
        #[cfg(not(feature = "nocorr"))]
        let eval = {
            let (c1, c2, c3, c4, c5) = cont_corr_contexts(&self.stack[..], ply);
            let correction = self.history.correction(
                self.pos.stm, self.pos.pawn_key, self.pos.minor_key, self.pos.major_key, self.pos.non_pawn_key, c1, c2, c3, c4, c5,
            ) / CORRECTION_SCALE;
            raw_eval + correction
        };

        eval.clamp_normal()
    }

    // At MAX_PLY, checked positions score as draws because there is no room to search an evasion.
    fn max_ply_score(&mut self, ply: usize) -> Score {
        if self.rb_checkers().is_not_empty() {
            return Score::draw(self.nodes);
        }
        let raw_eval = self.evaluate();
        self.corrected_eval(raw_eval, ply)
    }

    #[inline(always)]
    fn push_move(&mut self, mv: Move, ply: usize) -> MoveUndo {
        self.stack[ply].moved_pt = self.pos.expect_piece_at(mv.from());
        self.stack[ply].moved_to = mv.to();
        let acc = self.accumulator;
        let state = self.pos.make_move(mv, &mut self.accumulator);
        self.rb_update(mv);
        self.zobrist_trail.push(self.pos.hash);
        MoveUndo { state, acc }
    }

    #[inline(always)]
    fn pop_move(&mut self, mv: Move, ply: usize, undo: MoveUndo) {
        self.zobrist_trail.pop();
        self.pos.unmake_move(mv, &undo.state);
        self.rb_restore(mv, ply);
        self.accumulator = undo.acc;
    }

    #[inline]
    fn is_draw(&self, ply: usize) -> bool {
        (self.pos.is_fifty_move_draw() && (self.rb_checkers().is_empty() || !gen_legal_moves(&self.pos).is_empty()))
            || self.pos.is_draw_by_material()
            || (ply > 0 && is_repetition(self.pos.hash, self.pos.halfmove_clock, &self.zobrist_trail))
    }

    #[inline]
    fn check_signals(&mut self) -> bool {
        self.cfg.node_slots[self.cfg.thread_id].nodes.store(self.nodes, Ordering::Relaxed);

        if self.cfg.stop.load(Ordering::Relaxed)
            || self.tm.is_hard_limit_reached()
            || (self.cfg.limits.nodes > 0 && self.node_count() >= self.cfg.limits.nodes)
        {
            self.cfg.stop.store(true, Ordering::Relaxed);
            // Signal the pool to stop; thread 0 still finishes depth 1 so bestmove comes from search.
            return self.cfg.thread_id != 0 || self.iter_depth > 1;
        }

        if !self.cfg.limits.silent && self.cfg.display.go_pretty {
            let now_ms = self.tm.elapsed().as_millis();
            if now_ms - self.last_print > PRINT_UPDATE_MS {
                self.last_print = now_ms;
                self.print_realtime();
            }
        }

        false
    }

    // Each thread updates its slot every NODE_CHECK_INTERVAL nodes.
    #[inline(always)]
    fn node_count(&self) -> u64 {
        self.cfg.node_slots[self.cfg.thread_id].nodes.store(self.nodes, Ordering::Relaxed);
        self.cfg.node_slots.iter().map(|slot| slot.nodes.load(Ordering::Relaxed)).sum()
    }

    #[cold]
    fn search_info_data<'a>(
        &'a self,
        depth: i32,
        sel_depth: i32,
        score: Score,
        pv: &'a PvLine,
        history: &'a VecDeque<PvSnapshot>,
        nodes: u64,
        bound: tui::ScoreBound,
    ) -> tui::SearchInfoData<'a> {
        let ms = self.tm.elapsed().as_millis().max(1);
        let nps = (u128::from(nodes) * 1000) / ms;
        tui::SearchInfoData {
            bound,
            depth,
            score,
            pv,
            sel_depth,
            nodes,
            nps: u64::try_from(nps).unwrap_or(u64::MAX),
            time_ms: ms,
            hashfull: self.tt.hashfull(),
            history,
            board: &self.root_pos,
            display: &self.cfg.display,
        }
    }

    #[cold]
    fn print_info(&self, depth: i32, score: Score, pv: &PvLine) {
        if self.cfg.limits.silent || !self.cfg.display.post {
            return;
        }
        let data =
            self.search_info_data(depth, self.sel_depth, score, pv, &self.pv_history, self.node_count(), tui::ScoreBound::Exact);
        tui::print_line(self.cfg.limits.protocol, &data);
    }

    #[cold]
    fn print_bound(&self, depth: i32, score: Score, bound: tui::ScoreBound) {
        if self.cfg.limits.silent || !self.cfg.display.post || score.is_mate() || self.root_moves[0].pv.len == 0 {
            return;
        }
        let data =
            self.search_info_data(depth, self.sel_depth, score, &self.root_moves[0].pv, &self.pv_history, self.node_count(), bound);
        tui::print_line(self.cfg.limits.protocol, &data);
    }

    #[cold]
    #[inline]
    fn print_currmove(&self, depth: i32, mv: Move, move_number: usize) {
        if self.cfg.limits.silent
            || self.cfg.display.go_pretty
            || self.cfg.limits.protocol != Protocol::Uci
            || !self.cfg.display.show_currmove
            || self.nodes < CURRMOVE_NODE_THRESHOLD
        {
            return;
        }
        tui::print_currmove(depth, mv, move_number, self.root_pos.frc_notation);
    }

    #[cold]
    fn print_realtime(&self) {
        if self.cfg.limits.silent || self.prev_pv.len == 0 {
            return;
        }
        let data = self.search_info_data(
            self.iter_depth,
            self.sel_depth,
            self.prev_score,
            &self.prev_pv,
            &self.pv_history,
            self.node_count(),
            tui::ScoreBound::Exact,
        );
        tui::print_pretty_search_info(&data);
    }

    // Reads the attacker and victim from the pre-move position, so mv must be unmade first.
    #[inline(always)]
    fn update_capture_history(&mut self, mv: Move, bonus: i32) {
        let attacker = self.pos.expect_piece_at(mv.from());
        self.history
            .update_capture(self.pos.stm, attacker, mv.to(), self.pos.captured_piece(mv), bonus);
    }

    #[cfg(feature = "mvpstats")]
    fn record_cutoff_stats(&self, mv: Move, tt_move: Option<Move>, ply: usize, move_count: usize) {
        use crate::engine::mvpstats::{CutoffClass, record_cutoff};

        let kind = if Some(mv) == tt_move {
            CutoffClass::Hash
        } else if mv.is_capture() {
            CutoffClass::Capture
        } else if mv.is_promotion() {
            CutoffClass::Promo
        } else if mv == self.stack[ply].killers[0] || mv == self.stack[ply].killers[1] {
            CutoffClass::Killer
        } else {
            CutoffClass::Quiet
        };
        record_cutoff(move_count as u32, kind);
    }

    // One snapshot serves every sibling move at this ply.
    #[inline(always)]
    fn rb_snapshot(&mut self, ply: usize) {
        #[cfg(not(feature = "nostore"))]
        self.rowboard.snapshot(&mut self.rb_snapshots[ply]);
        #[cfg(feature = "nostore")]
        let _ = ply;
    }

    #[cfg(not(feature = "nostore"))]
    #[inline(always)]
    fn rb_store(&self) -> Option<&RowBoard> { Some(&self.rowboard) }

    #[cfg(feature = "nostore")]
    #[inline(always)]
    fn rb_store(&self) -> Option<&RowBoard> { None }

    #[inline(always)]
    fn rb_update(&mut self, mv: Move) {
        #[cfg(not(feature = "nostore"))]
        {
            self.rowboard.update(&self.pos, mv);
            debug_assert!(self.rowboard.tracks(&self.pos), "rowboard drift after {mv:?}");
        }
        #[cfg(feature = "nostore")]
        let _ = mv;
    }

    #[inline(always)]
    fn rb_restore(&mut self, mv: Move, ply: usize) {
        #[cfg(not(feature = "nostore"))]
        {
            self.rowboard.restore(mv, &self.rb_snapshots[ply]);
        }
        #[cfg(feature = "nostore")]
        let _ = (mv, ply);
    }

    #[inline(always)]
    fn rb_checkers(&self) -> Bitboard {
        #[cfg(not(feature = "nostore"))]
        {
            self.rowboard.checkers(&self.pos)
        }
        #[cfg(feature = "nostore")]
        {
            self.pos.checkers()
        }
    }

    #[cfg(not(feature = "nostore"))]
    #[inline(always)]
    fn rb_rows(&self) -> &RowBoard { &self.rowboard }

    #[cfg(feature = "nostore")]
    #[inline(always)]
    fn rb_rows(&self) -> core::marker::PhantomData<&()> { core::marker::PhantomData }

    #[inline(always)]
    fn rb_attacked_squares(&self, color: Color) -> Bitboard {
        #[cfg(not(feature = "nostore"))]
        {
            self.rowboard.attacked_squares(color)
        }
        #[cfg(feature = "nostore")]
        {
            self.pos.attacked_squares(color)
        }
    }
}

#[derive(Clone, Copy)]
struct Stack {
    pv:            PvLine,
    quiet_moves:   [Move; MAX_TRACKED_QUIETS],
    quiet_count:   usize,
    capture_moves: [Move; MAX_TRACKED_CAPTURES],
    capture_count: usize,
    killers:       [Move; 2],
    moved_pt:      PieceType,
    moved_to:      Square,
    static_eval:   Score,
    is_null:       bool,
    // Cutoffs at this ply since the grandparent was entered, used by the parent's LMR.
    cutoff_count:  i32,
    // TT move excluded during singular verification.
    excluded:      Move,
}

impl Default for Stack {
    fn default() -> Self {
        Self {
            pv:            PvLine::new(),
            quiet_moves:   [Move::null(); MAX_TRACKED_QUIETS],
            quiet_count:   0,
            capture_moves: [Move::null(); MAX_TRACKED_CAPTURES],
            capture_count: 0,
            killers:       [Move::null(); 2],
            moved_pt:      PieceType::None,
            moved_to:      Square(0),
            static_eval:   Score::NONE,
            is_null:       false,
            cutoff_count:  0,
            excluded:      Move::null(),
        }
    }
}

trait NodeType {
    const PV: bool;
    const ROOT: bool;
    type Next: NodeType;
}

struct RootNode;
struct PvNode;
struct NonPvNode;

impl NodeType for RootNode {
    const PV: bool = true;
    const ROOT: bool = true;
    type Next = PvNode;
}

impl NodeType for PvNode {
    const PV: bool = true;
    const ROOT: bool = false;
    type Next = PvNode;
}

impl NodeType for NonPvNode {
    const PV: bool = false;
    const ROOT: bool = false;
    type Next = NonPvNode;
}

struct RootMove {
    mv:    Move,
    score: Score,
    pv:    Box<PvLine>,
    // Cumulative nodes searched under this move across iterations.
    nodes: u64,
}

impl RootMove {
    fn new(mv: Move) -> Self { Self { mv, score: -Score::INF, pv: Box::new(PvLine::new()), nodes: 0 } }
}

struct MoveUndo {
    state: StateInfo,
    acc:   I16x8,
}

// Time, the node limit or a stop command cut the search short.
// Propagates via ? without unmaking, so iterative_deepening must stop on Err.
#[derive(Debug)]
struct SearchAborted;

// Builds the array through a Vec to avoid a stack-sized temporary.
fn boxed_array<T: Clone, const N: usize>(value: T) -> Box<[T; N]> {
    vec![value; N].into_boxed_slice().try_into().unwrap_or_else(|_| unreachable!())
}

// A second occurrence ends search cycles without waiting for threefold.
fn is_repetition(key: u64, halfmove_clock: u8, trail: &[u64]) -> bool {
    if trail.len() < 2 {
        return false;
    }

    let window = halfmove_clock as usize;
    let start = trail.len().saturating_sub(window + 1);
    let end = trail.len() - 2;

    if start > end {
        return false;
    }

    let needle = U64x4::splat(key);
    let slice = &trail[start..=end];
    let chunks = slice.rchunks_exact(4);
    let remainder = chunks.remainder();

    // Side to move is hashed, so scanning every ply still finds only same-side repetitions.
    for chunk in chunks {
        // SAFETY: Each chunk is four u64s (32 bytes); load permits unaligned reads.
        let vec = unsafe { U64x4::load(chunk.as_ptr()) };
        if vec.cmp_eq(needle).any() {
            return true;
        }
    }

    remainder.contains(&key)
}

fn cont_at(stack: &[Stack], ply: usize, back: usize) -> ContContext {
    if ply >= back {
        ContContext { pt: stack[ply - back].moved_pt, to: stack[ply - back].moved_to }
    } else {
        ContContext::default()
    }
}

fn cont_contexts(stack: &[Stack], ply: usize) -> (ContContext, ContContext, ContContext) {
    (cont_at(stack, ply, 1), cont_at(stack, ply, 2), cont_at(stack, ply, 4))
}

fn cont_corr_contexts(stack: &[Stack], ply: usize) -> (ContContext, ContContext, ContContext, ContContext, ContContext) {
    (
        cont_at(stack, ply, 1),
        cont_at(stack, ply, 2),
        cont_at(stack, ply, 3),
        cont_at(stack, ply, 4),
        cont_at(stack, ply, 5),
    )
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::core::{board::STARTPOS, defs::TOTAL_PHASE};

    const REACH_FENS: [&str; 2] = [
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ];
    const REACH_DEPTHS: [i32; 2] = [10, 14];
    const REACH_HASH_MB: usize = 1;

    #[derive(PartialEq, Eq)]
    struct SearchOutcome {
        nodes:     u64,
        score:     Option<Score>,
        best_move: Option<Move>,
    }

    #[derive(PartialEq, Eq)]
    struct TmObservation {
        hard:       Duration,
        stops:      bool,
        soft_after: [Duration; 3],
    }

    fn search_outcomes(params: SearchParams, depth: i32) -> Vec<SearchOutcome> {
        let limits = Limits { depth, silent: true, protocol: Protocol::Uci, ..Default::default() };
        let cfg = SearchConfig::new(limits, Instant::now(), Arc::new(AtomicBool::new(false)), 0, params);
        let tt = Arc::new(TranspositionTable::new(REACH_HASH_MB, 1));
        tt.set_age_factor(params.tt_age_factor);
        let mut history = History::new();
        let mut out = Vec::new();

        // One generation apart, or tt_age_factor has no distance to discount.
        for fen in REACH_FENS {
            let board = Position::from_fen(fen);
            for _ in 0..2 {
                tt.begin_search();
                let mut s = Searcher::new(&cfg, &board, &[board.hash], &tt, &mut history);
                s.iterative_deepening();
                let best = s.best_move();
                out.push(SearchOutcome { nodes: s.nodes, score: best.map(|_| s.prev_score), best_move: best });
            }
        }
        out
    }

    fn tm_observations(params: &SearchParams) -> Vec<TmObservation> {
        let mut out = Vec::new();

        for (movestogo, forced) in [(0, false), (30, true), (2, false)] {
            let limits = Limits { wtime: 60_000, btime: 60_000, winc: 600, binc: 600, movestogo, ..Default::default() };
            let mut tm = TimeManager::new(&limits, Instant::now(), Color::White, 10, TOTAL_PHASE / 2, 40, params);

            if forced {
                tm.scale_base_soft(f64::from(params.tm_single_root) / 100.0);
            }

            let hard = tm.hard_limit();
            let (soft_ms, hard_ms) = (tm.soft_limit().as_millis() as u64, tm.hard_limit().as_millis() as u64);
            let stops = tm.should_stop(soft_ms / 2, hard_ms / 3, params);

            let mut prev_score = 0;
            let mut soft_after = [Duration::ZERO; 3];

            for (i, (depth, best_move_changed, best_nodes, score)) in
                [(4, true, 100, 20), (8, false, 700, 15), (12, false, 950, -60)].into_iter().enumerate()
            {
                let iter = Iteration { depth, best_move_changed, root_moves: 4, best_nodes, total_nodes: 1000, score, prev_score };
                tm.update(&iter, params);
                soft_after[i] = tm.soft_limit();
                prev_score = score;
            }

            out.push(TmObservation { hard, stops, soft_after });
        }

        out
    }

    #[test]
    fn every_tunable_reaches_search() {
        let baselines = REACH_DEPTHS.map(|d| search_outcomes(SearchParams::default(), d));
        let tm_baseline = tm_observations(&SearchParams::default());

        for def in crate::engine::search_params::tunable_param_defs() {
            #[cfg(feature = "nocorr")]
            if def.name.contains("corr") {
                continue;
            }

            let moved = [def.min, def.max].into_iter().any(|v| {
                let mut params = SearchParams::default();
                assert!(params.set(def.name, v));
                tm_observations(&params) != tm_baseline
                    || REACH_DEPTHS
                        .iter()
                        .zip(&baselines)
                        .any(|(&depth, baseline)| search_outcomes(params, depth) != *baseline)
            });
            assert!(moved, "{} does not reach the search at either bound", def.name);
        }
    }

    #[test]
    fn the_game_ply_tracks_the_position_not_the_move_list() {
        let limits = Limits { wtime: 60_000, btime: 60_000, silent: true, protocol: Protocol::Uci, ..Default::default() };
        let cfg = SearchConfig::new(limits, Instant::now(), Arc::new(AtomicBool::new(false)), 0, SearchParams::default());
        let tt = TranspositionTable::new(1, 1);
        let mut history = History::new();
        let opening = Position::from_fen(STARTPOS);
        let late = Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 60");
        let early_hard = Searcher::new(&cfg, &opening, &[opening.hash], &tt, &mut history).tm.hard_limit();
        let late_hard = Searcher::new(&cfg, &late, &[late.hash], &tt, &mut history).tm.hard_limit();
        assert!(late_hard > early_hard, "the ramp did not open: {early_hard:?} to {late_hard:?}");
    }

    #[test]
    fn a_stop_before_the_first_iteration_still_leaves_a_line() {
        let board = Position::from_fen(STARTPOS);
        let limits = Limits { depth: 32, silent: true, protocol: Protocol::Uci, ..Default::default() };
        let cfg = SearchConfig::new(limits, Instant::now(), Arc::new(AtomicBool::new(true)), 0, SearchParams::default());
        let tt = TranspositionTable::new(16, 1);
        let mut history = History::new();
        let mut searcher = Searcher::new(&cfg, &board, &[board.hash], &tt, &mut history);
        searcher.iterative_deepening();
        assert!(searcher.prev_pv.len > 0, "the first iteration was abandoned");
        assert_eq!(searcher.best_move(), searcher.prev_pv.get(0), "the move played is not the one searched");
    }

    #[test]
    fn trail_reaches_the_last_irreversible_move() {
        let limits = Limits { depth: 32, silent: true, protocol: Protocol::Uci, ..Default::default() };
        let cfg = SearchConfig::new(limits, Instant::now(), Arc::new(AtomicBool::new(false)), 0, SearchParams::default());
        let tt = TranspositionTable::new(1, 1);
        let mut search_history = History::new();

        let mut board = Position::from_fen(STARTPOS);
        let mut acc = board.psqt_accumulator();
        let mut history = vec![board.hash];
        for uci in ["e2e4", "e7e5", "g1f3", "b8c6", "f3g1"] {
            let mv = gen_legal_moves(&board)
                .iter()
                .copied()
                .find(|mv| mv.to_uci(board.frc_notation) == uci)
                .expect("test moves must be legal");
            board.make_move(mv, &mut acc);
            history.push(board.hash);
        }

        let after_e5 = history[2];
        let searcher = Searcher::new(&cfg, &board, &history, &tt, &mut search_history);
        assert_eq!(&searcher.zobrist_trail, &history[2..], "trail does not hold the positions since 1...e5");
        assert!(
            is_repetition(after_e5, searcher.root_pos.halfmove_clock, &searcher.zobrist_trail),
            "position after 1...e5 did not repeat"
        );
    }
}
