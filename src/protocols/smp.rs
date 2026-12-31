//! Lazy SMP thread pool.

use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    thread,
};

use crate::{
    core::{board::Position, moves::Move},
    engine::{
        history::History,
        search::{SearchConfig, Searcher},
        tt::TranspositionTable,
        tui,
    },
    protocols::spmc,
};

pub(super) const DEFAULT_HASH_MB: usize = 16;
pub(super) const MAX_HASH_MB: usize = 524288;
pub(super) const MAX_THREADS: usize = 1024;

type SearchJob = (SearchConfig, Position, Vec<u64>, u64);

#[derive(Clone)]
pub(super) struct TableAndPool {
    tt:      Arc<TranspositionTable>,
    pool:    Arc<LazySmpPool>,
    hash_mb: usize,
    threads: usize,
}

struct LazySmpPool {
    tx:          spmc::Sender<SearchJob>,
    handles:     Vec<thread::JoinHandle<()>>,
    history_gen: AtomicU64,
}

impl Default for TableAndPool {
    fn default() -> Self {
        let tt = Arc::new(TranspositionTable::new(DEFAULT_HASH_MB, 1));
        let pool = LazySmpPool::new(1, tt.clone());
        Self { tt, pool, hash_mb: DEFAULT_HASH_MB, threads: 1 }
    }
}

impl TableAndPool {
    pub(super) fn tt(&self) -> &TranspositionTable { &self.tt }
    pub(super) fn threads(&self) -> usize { self.threads }
    pub(super) fn clear_history(&self) { self.pool.history_gen.fetch_add(1, Ordering::Relaxed); }

    pub(super) fn set_hash(&mut self, mb: usize) {
        self.hash_mb = mb.clamp(1, MAX_HASH_MB);
        self.tt = Arc::new(TranspositionTable::new(self.hash_mb, self.threads));
        self.pool = LazySmpPool::new(self.threads, self.tt.clone());
    }

    pub(super) fn set_threads(&mut self, threads: usize) {
        let threads = threads.clamp(1, MAX_THREADS);
        if threads == self.threads {
            return;
        }

        self.threads = threads;

        // The table's placement on the nodes depends on the thread count.
        if self.tt.spans_nodes() {
            self.tt = Arc::new(TranspositionTable::new(self.hash_mb, threads));
        }

        self.pool = LazySmpPool::new(threads, self.tt.clone());
    }

    /// Runs the main search alongside the helpers and waits for them to finish.
    pub(super) fn search(&self, cfg: &SearchConfig, board: Position, trail: &[u64], history: &mut History) -> Option<Move> {
        let use_helpers = !self.pool.handles.is_empty() && cfg.limits.perft.is_none();
        if use_helpers {
            let mut helper_cfg = cfg.clone();
            helper_cfg.limits.silent = true;
            let history_gen = self.pool.history_gen.load(Ordering::Relaxed);
            self.pool.tx.send((helper_cfg, board, trail.to_vec(), history_gen));
        }

        self.tt.bind_search_thread(0, cfg.threads);
        let best = Searcher::new(cfg, &board, trail, &self.tt, history).iterative_deepening();

        cfg.stop.store(true, Ordering::Relaxed);
        if use_helpers {
            self.pool.tx.wait();
        }

        cfg.stop.store(false, Ordering::Relaxed);

        if !cfg.limits.silent && cfg.limits.perft.is_none() {
            tui::print_best_move(cfg.limits.protocol, &board, best);
        }

        best
    }
}

impl LazySmpPool {
    fn new(threads: usize, tt: Arc<TranspositionTable>) -> Arc<Self> {
        let n = threads - 1;
        let (tx, rxs) = spmc::channel::<SearchJob>(n as u32);
        let mut handles = Vec::with_capacity(n);

        for (i, mut rx) in rxs.into_iter().enumerate() {
            let helper_id = i + 1;
            let tt = Arc::clone(&tt);

            handles.push(thread::spawn(move || {
                // Pin before allocating History so its pages are first-touched on the helper's NUMA node.
                tt.bind_search_thread(helper_id, threads);
                let mut history = History::new();
                let mut history_gen = 0;

                while rx
                    .recv(|(config, board, trail, job_gen)| {
                        if *job_gen != history_gen {
                            history.clear();
                            history_gen = *job_gen;
                        }
                        let mut local_cfg = config.clone();
                        local_cfg.thread_id = helper_id;
                        let mut searcher = Searcher::new(&local_cfg, board, trail, &tt, &mut history);
                        searcher.iterative_deepening();
                    })
                    .is_some()
                {}
            }));
        }
        Arc::new(Self { tx, handles, history_gen: AtomicU64::new(0) })
    }
}

impl Drop for LazySmpPool {
    fn drop(&mut self) {
        self.tx.wait();
        self.tx.wake();

        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}
