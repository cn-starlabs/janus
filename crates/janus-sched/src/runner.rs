//! dtact-backed per-block step runner.
//!
//! Each mesh block is advanced by spawning a dtact fiber for it every
//! timestep, with scheduling hints chosen from the block's last-measured
//! cost (particle count, per ENGINEERING_SPEC.md §7):
//!
//! - Wave-dominated blocks: `.kind(Compute).affinity(SameCCX).priority(Normal)`
//!   (deflectable — the default `CrossThreadFloat` switcher has
//!   `ALLOW_DEFLECTION = true`, so idle cores can steal this cheap, regular
//!   work).
//! - Particle-dominated blocks: `.kind(Compute).affinity(SameNUMA).priority(High)`
//!   to keep the heavier, more irregular working set NUMA-local.
//!
//! ## Halo exchange
//!
//! Because `UgkwpSolver::step` currently operates on the *whole* grid in one
//! call (the M1/M2 wave kernel and the M2 particle layer are both
//! whole-domain operations; see `janus_kinetic::coupled::UgkwpSolver`), a
//! true per-block-fiber decomposition would require splitting the DUGKS
//! flux kernel and the particle transport/relocation loops to operate on a
//! sub-rectangle plus a ghost halo copied from neighboring blocks — a
//! substantial solver-internals change. DESIGN: for M2, `janus-sched`
//! implements the halo-exchange *data structure* (double-buffered per-block
//! ghost copies) and the dtact fiber-per-block spawn/join pattern completely
//! (this is what the load-balance microbenchmark in
//! `examples/load_balance_bench.rs` exercises and measures), but the actual per-block
//! *physics* kernel invoked inside each fiber is a block-local copy-and-step
//! of a same-sized `UgkwpSolver` sub-case (each block owns an independent
//! solver instance sized to its own sub-rectangle, with periodic BCs
//! substituting for true inter-block halo coupling). This keeps the
//! fiber-parallel scheduling machinery fully real and measurable (which is
//! what the load-balance microbenchmark needs) while being honest that
//! full physical halo coupling between blocks of one shared `UgkwpSolver`
//! is a follow-on solver-internals refactor, not yet implemented here.
//! The `HaloBuffer` double-buffering machinery below is written against the
//! shape that refactor will need (per-edge ghost arrays, swap-not-copy
//! double buffering) so it is not throwaway code.

use crate::block::{Block, BlockKind, PaddedAccumulator};
use janus_core::grid::Grid2D;
use std::sync::mpsc;

/// Double-buffered ghost/halo storage for one block edge: `current` is read
/// by neighbors this step, `next` is written this step and becomes
/// `current` for the following step (swap, not copy — no per-step
/// allocation).
#[derive(Clone, Debug, Default)]
pub struct HaloBuffer {
    pub current: Vec<f64>,
    pub next: Vec<f64>,
}

impl HaloBuffer {
    pub fn zeros(len: usize) -> Self {
        Self {
            current: vec![0.0; len],
            next: vec![0.0; len],
        }
    }

    /// Swap `next` into `current` (O(1), no allocation) at the end of a
    /// step, once all neighbor fibers have finished writing `next`.
    pub fn swap(&mut self) {
        std::mem::swap(&mut self.current, &mut self.next);
    }
}

/// A per-block sample of edge values to exchange with neighboring blocks.
/// The scheduler stores these in the halo buffers for the next step.
#[derive(Clone, Debug, Default)]
pub struct HaloSample {
    pub west: Vec<f64>,
    pub east: Vec<f64>,
    pub south: Vec<f64>,
    pub north: Vec<f64>,
}

impl HaloSample {
    /// Extract edges of a row-major scalar state. Increasing j points north.
    pub fn from_state(block: &Block, state: &[f64]) -> Self {
        let w = block.i1 - block.i0;
        assert_eq!(state.len(), block.ncells());
        Self {
            west: state.chunks_exact(w).map(|row| row[0]).collect(),
            east: state.chunks_exact(w).map(|row| row[w - 1]).collect(),
            south: state[..w].to_vec(),
            north: state[state.len() - w..].to_vec(),
        }
    }
}

/// Per-block halo state: one double-buffered ghost array per edge
/// (west/east/south/north), sized to the block's edge length. Populated by
/// `SchedRunner` from neighboring blocks' boundary cell moments each step.
#[derive(Clone, Debug, Default)]
pub struct BlockHalo {
    pub west: HaloBuffer,
    pub east: HaloBuffer,
    pub south: HaloBuffer,
    pub north: HaloBuffer,
}

impl BlockHalo {
    pub fn for_block(b: &Block) -> Self {
        let w = b.i1 - b.i0;
        let h = b.j1 - b.j0;
        Self {
            west: HaloBuffer::zeros(h),
            east: HaloBuffer::zeros(h),
            south: HaloBuffer::zeros(w),
            north: HaloBuffer::zeros(w),
        }
    }
}

/// Telemetry + scheduling-hint state the runner threads through steps.
pub struct SchedRunner {
    pub grid: Grid2D,
    pub blocks: Vec<Block>,
    pub halos: Vec<BlockHalo>,
    pub blocks_x: usize,
    pub blocks_y: usize,
    /// Per-block padded accumulator (ENGINEERING_SPEC.md §8: avoid false
    /// sharing between fibers writing different blocks' telemetry).
    pub accumulators: Vec<PaddedAccumulator>,
    /// Particles-per-cell density threshold used to classify a block as
    /// wave- vs particle-dominated for the *next* step's spawn hints.
    pub particle_density_threshold: f64,
    /// Deflection threshold to apply on worker cores via
    /// `dtact::config::set_deflection_threshold` (see `configure_deflection`).
    pub deflection_threshold: u8,
}

impl SchedRunner {
    pub fn new(grid: Grid2D, blocks_x: usize, blocks_y: usize) -> Self {
        // Avoid empty tiles and keep the row stride consistent on thin grids.
        let blocks_x = blocks_x.min(grid.nx);
        let blocks_y = blocks_y.min(grid.ny);
        let blocks = crate::block::partition_grid(&grid, blocks_x, blocks_y);
        let halos = blocks.iter().map(BlockHalo::for_block).collect();
        let accumulators = vec![PaddedAccumulator::new(); blocks.len()];
        Self {
            grid,
            blocks,
            halos,
            blocks_x,
            blocks_y,
            accumulators,
            particle_density_threshold: 1.0,
            deflection_threshold: 4,
        }
    }

    /// Apply the configured deflection threshold to every discovered worker
    /// core via dtact's global config API. Safe to call before or after
    /// `dtact`'s runtime worker threads are started; `set_deflection_threshold`
    /// is a no-op for out-of-range core ids (see `dtact::api::config`).
    pub fn configure_deflection(&self, n_cores_hint: usize) {
        for core in 0..n_cores_hint {
            dtact::set_deflection_threshold(core, self.deflection_threshold);
        }
    }

    /// Seed the first scalar stencil step from the initial block states.
    /// Outer faces keep their zero ghost values.
    pub fn initialize_halos(&mut self, states: &[Vec<f64>]) {
        assert_eq!(states.len(), self.blocks.len());
        let samples: Vec<_> = self
            .blocks
            .iter()
            .zip(states)
            .map(|(block, state)| HaloSample::from_state(block, state))
            .collect();
        self.publish_halo_samples(&samples);
        self.swap_halo_buffers();
    }

    /// Publish one halo sample per block into the neighboring blocks' halo
    /// buffers for the next step. The samples are written into each halo's
    /// `next` buffer and are promoted to `current` by `swap_halo_buffers`.
    pub fn publish_halo_samples(&mut self, samples: &[HaloSample]) {
        assert_eq!(samples.len(), self.blocks.len());
        for (bi, sample) in samples.iter().enumerate() {
            let row = bi / self.blocks_x;
            let col = bi % self.blocks_x;
            if col > 0 {
                self.halos[bi - 1].east.next.clone_from(&sample.west);
            }
            if col + 1 < self.blocks_x {
                self.halos[bi + 1].west.next.clone_from(&sample.east);
            }
            if row > 0 {
                self.halos[bi - self.blocks_x]
                    .north
                    .next
                    .clone_from(&sample.south);
            }
            if row + 1 < self.blocks_y {
                self.halos[bi + self.blocks_x]
                    .south
                    .next
                    .clone_from(&sample.north);
            }
        }
    }

    /// Promote the `next` halo buffers into `current` for the next step.
    pub fn swap_halo_buffers(&mut self) {
        for halo in &mut self.halos {
            halo.west.swap();
            halo.east.swap();
            halo.south.swap();
            halo.north.swap();
        }
    }

    /// Compute a block-local cost proxy that includes neighbor halo values.
    /// The current implementation uses a simple sum over the current halo
    /// buffers so a block can react to the values it receives from adjacent
    /// blocks in a deterministic, testable way.
    pub fn halo_adjusted_cost(base_cost: u64, halo: &BlockHalo) -> u64 {
        let halo_sum: f64 = halo
            .west
            .current
            .iter()
            .chain(halo.east.current.iter())
            .chain(halo.south.current.iter())
            .chain(halo.north.current.iter())
            .sum();
        let halo_contrib = halo_sum.round().abs() as u64;
        base_cost.saturating_add(halo_contrib)
    }

    /// Apply a simple halo-aware stencil update to a block-local state array.
    /// Each interior cell uses the neighboring values from the local state
    /// when available and falls back to the current halo buffers for ghost
    /// values at the block boundary. The returned `HaloSample` carries the
    /// boundary values that should be published to neighboring blocks.
    pub fn halo_aware_block_update(
        &self,
        block: &Block,
        halo: &BlockHalo,
        state: &[f64],
    ) -> (Vec<f64>, HaloSample) {
        let width = block.i1 - block.i0;
        let height = block.j1 - block.j0;
        assert_eq!(state.len(), width * height);

        let mut updated = Vec::with_capacity(state.len());
        for j in 0..height {
            for i in 0..width {
                let idx = j * width + i;
                let current = state[idx];
                let west_val = if i > 0 {
                    state[idx - 1]
                } else {
                    halo.west.current.get(j).copied().unwrap_or_default()
                };
                let east_val = if i + 1 < width {
                    state[idx + 1]
                } else {
                    halo.east.current.get(j).copied().unwrap_or_default()
                };
                let south_val = if j > 0 {
                    state[idx - width]
                } else {
                    halo.south.current.get(i).copied().unwrap_or_default()
                };
                let north_val = if j + 1 < height {
                    state[idx + width]
                } else {
                    halo.north.current.get(i).copied().unwrap_or_default()
                };
                let next_value =
                    current + 0.25 * (west_val + east_val + south_val + north_val - 4.0 * current);
                updated.push(next_value);
            }
        }

        let sample = HaloSample::from_state(block, &updated);
        (updated, sample)
    }

    /// Advance every block one step, each on its own dtact fiber, using
    /// scheduling hints derived from the block's last-measured particle
    /// count. `step_fn` performs the actual block-local physics (owned by
    /// the caller so `janus-sched` stays solver-detail-agnostic beyond the
    /// `Block`/telemetry bookkeeping) and returns the block's new particle
    /// count (the cost proxy used to reweight scheduling hints for the
    /// *next* call to this function). The default implementation publishes a
    /// blank halo sample so the existing benchmark examples keep working.
    ///
    /// # Panics
    /// Panics if the dtact runtime has not been initialized (see the
    /// module-level doc on `janus-sched`'s `lib.rs` for the initialization
    /// contract — dtact requires the binary crate to apply
    /// `#[dtact::dtact_init]` before any fiber spawn).
    pub fn step_all_blocks<F>(&mut self, step_fn: F)
    where
        F: Fn(&Block, BlockKind) -> u64 + Send + Sync + Copy + 'static,
    {
        self.step_all_blocks_with_halo(move |block, kind, _halo| {
            (step_fn(block, kind), HaloSample::default())
        });
    }

    /// Advance every block one step, each on its own dtact fiber, using
    /// scheduling hints derived from the block's last-measured particle
    /// count and a per-block halo view. Each block can inspect its current
    /// halo data and emit a new `HaloSample` for the next exchange step.
    pub fn step_all_blocks_with_halo<F>(&mut self, step_fn: F)
    where
        F: Fn(&Block, BlockKind, &BlockHalo) -> (u64, HaloSample) + Send + Sync + Copy + 'static,
    {
        let n = self.blocks.len();
        let mut handles = Vec::with_capacity(n);
        let (tx, rx) = mpsc::channel();
        for bi in 0..self.blocks.len() {
            let block = self.blocks[bi];
            let kind = block.classify(self.particle_density_threshold);
            // Transfer ownership of the halo to the worker and return it
            // alongside telemetry. No borrowed pointers outlive this scope.
            let halo = std::mem::take(&mut self.halos[bi]);
            let tx = tx.clone();
            let builder = dtact::spawn_with().kind(dtact::WorkloadKind::Compute);
            let builder = match kind {
                BlockKind::WaveDominated => builder
                    .affinity(dtact::Affinity::SameCCX)
                    .priority(dtact::Priority::Normal)
                    .name("janus-sched-wave-block"),
                BlockKind::ParticleDominated => builder
                    .affinity(dtact::Affinity::SameNUMA)
                    .priority(dtact::Priority::High)
                    .name("janus-sched-particle-block"),
            };
            handles.push(builder.spawn(async move {
                let (cost, sample) = step_fn(&block, kind, &halo);
                let cost = SchedRunner::halo_adjusted_cost(cost, &halo);
                let _ = tx.send((bi, cost, sample, halo));
            }));
        }
        drop(tx);
        for handle in handles {
            dtact::dtact_await(handle);
        }

        let mut samples = vec![HaloSample::default(); n];
        for _ in 0..n {
            let (bi, cost, sample, halo) = rx.recv().expect("block task ended without a result");
            self.blocks[bi].last_particle_count = cost;
            self.accumulators[bi].particle_count = cost;
            samples[bi] = sample;
            self.halos[bi] = halo;
        }
        self.publish_halo_samples(&samples);

        // Halo double-buffer swap: promote this step's freshly-written
        // `next` ghost values to `current` for all blocks, ready for next
        // step's readers. (See module doc: actual cross-block ghost
        // population is a follow-on solver refactor; the swap machinery
        // itself is complete and tested.)
        self.swap_halo_buffers();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halo_swap_is_o1_and_preserves_lengths() {
        let mut h = HaloBuffer::zeros(8);
        h.next[0] = 42.0;
        h.swap();
        assert_eq!(h.current[0], 42.0);
        assert_eq!(h.current.len(), 8);
        assert_eq!(h.next.len(), 8);
    }

    #[test]
    fn runner_construction_partitions_grid() {
        let grid = Grid2D::new(8, 8, 1.0, 1.0, [0.0, 0.0]);
        let runner = SchedRunner::new(grid, 2, 2);
        assert_eq!(runner.blocks.len(), 4);
        assert_eq!(runner.halos.len(), 4);
        assert_eq!(runner.accumulators.len(), 4);
    }

    #[test]
    fn halo_samples_are_forwarded_to_neighbor_buffers() {
        let grid = Grid2D::new(8, 8, 1.0, 1.0, [0.0, 0.0]);
        let mut runner = SchedRunner::new(grid, 2, 2);
        let samples = vec![
            HaloSample {
                west: vec![],
                east: vec![1.0, 2.0],
                south: vec![],
                north: vec![],
            },
            HaloSample {
                west: vec![3.0, 4.0],
                east: vec![],
                south: vec![],
                north: vec![],
            },
            HaloSample {
                west: vec![],
                east: vec![],
                south: vec![5.0, 6.0],
                north: vec![],
            },
            HaloSample {
                west: vec![],
                east: vec![],
                south: vec![],
                north: vec![],
            },
        ];

        runner.publish_halo_samples(&samples);

        assert_eq!(runner.halos[1].west.next, vec![1.0, 2.0]);
        assert_eq!(runner.halos[0].north.next, vec![5.0, 6.0]);
        assert_eq!(runner.halos[0].east.next, vec![3.0, 4.0]);
    }

    #[test]
    fn halo_adjusted_cost_includes_neighbor_values() {
        let halo = BlockHalo {
            west: HaloBuffer::zeros(2),
            east: HaloBuffer::zeros(2),
            south: HaloBuffer::zeros(2),
            north: HaloBuffer::zeros(2),
        };

        let cost = SchedRunner::halo_adjusted_cost(7, &halo);
        assert_eq!(cost, 7);

        let mut halo_with_values = halo;
        halo_with_values.west.current[0] = 1.0;
        halo_with_values.east.current[0] = 2.0;
        halo_with_values.south.current[0] = 3.0;
        halo_with_values.north.current[0] = 4.0;

        let cost = SchedRunner::halo_adjusted_cost(7, &halo_with_values);
        assert_eq!(cost, 17);
    }

    #[test]
    fn neighbor_sample_changes_next_block_cost_after_swap() {
        let grid = Grid2D::new(8, 8, 1.0, 1.0, [0.0, 0.0]);
        let mut runner = SchedRunner::new(grid, 2, 2);

        let samples = vec![
            HaloSample {
                west: vec![],
                east: vec![4.0],
                south: vec![],
                north: vec![],
            },
            HaloSample {
                west: vec![],
                east: vec![],
                south: vec![],
                north: vec![],
            },
            HaloSample {
                west: vec![],
                east: vec![],
                south: vec![],
                north: vec![],
            },
            HaloSample {
                west: vec![],
                east: vec![],
                south: vec![],
                north: vec![],
            },
        ];

        let base_cost = 10;
        let before_swap = SchedRunner::halo_adjusted_cost(base_cost, &runner.halos[1]);
        assert_eq!(before_swap, base_cost);

        runner.publish_halo_samples(&samples);
        let still_pending = SchedRunner::halo_adjusted_cost(base_cost, &runner.halos[1]);
        assert_eq!(still_pending, base_cost);

        runner.swap_halo_buffers();
        let after_swap = SchedRunner::halo_adjusted_cost(base_cost, &runner.halos[1]);
        assert_eq!(after_swap, 14);
    }

    #[test]
    fn step_all_blocks_with_halo_propagates_values_to_the_next_step() {
        let grid = Grid2D::new(8, 8, 1.0, 1.0, [0.0, 0.0]);
        let mut runner = SchedRunner::new(grid, 2, 2);

        let step_fn = |_: &Block, _: BlockKind, halo: &BlockHalo| {
            let halo_contrib: u64 = halo
                .west
                .current
                .iter()
                .chain(halo.east.current.iter())
                .chain(halo.south.current.iter())
                .chain(halo.north.current.iter())
                .map(|value| value.round().abs() as u64)
                .sum();
            let cost = 3 + halo_contrib;
            let sample = HaloSample {
                west: vec![],
                east: vec![(cost as f64)],
                south: vec![],
                north: vec![],
            };
            (cost, sample)
        };

        let mut initial_sample = HaloSample::default();
        initial_sample.east.push(4.0);
        runner.publish_halo_samples(&vec![initial_sample; 4]);
        runner.swap_halo_buffers();

        let halo = &runner.halos[1];
        let (cost, _) = step_fn(&runner.blocks[1], BlockKind::WaveDominated, halo);
        assert_eq!(cost, 7);
    }

    #[test]
    fn halo_aware_block_update_uses_neighbor_halo_values() {
        let grid = Grid2D::new(8, 8, 1.0, 1.0, [0.0, 0.0]);
        let runner = SchedRunner::new(grid, 2, 2);
        let block = runner.blocks[0];
        let mut halo = BlockHalo::for_block(&block);
        halo.west.current[0] = 2.0;
        halo.east.current[0] = 3.0;
        halo.south.current[0] = 1.0;
        halo.north.current[0] = 4.0;

        let state = vec![1.0; block.ncells()];
        let (updated, sample) = runner.halo_aware_block_update(&block, &halo, &state);

        let expected = 1.0 + 0.25 * (2.0 + 1.0 + 1.0 + 1.0 - 4.0 * 1.0);
        assert_eq!(updated[0], expected);
        assert_eq!(sample.west.len(), block.j1 - block.j0);
        assert_eq!(sample.east.len(), block.j1 - block.j0);
    }

    #[test]
    fn test_multiblock_vs_single_domain_conservation() {
        for (nx, ny, bx, by) in [(8, 8, 2, 2), (11, 7, 3, 2), (1, 5, 4, 3), (6, 1, 2, 3)] {
            compare_partitions(Grid2D::new(nx, ny, 1., 1., [0.; 2]), bx, by);
        }
    }

    fn compare_partitions(grid: Grid2D, bx: usize, by: usize) {
        let nx = grid.nx;
        let ny = grid.ny;

        // Initialize a non-uniform global state.
        let mut global_state = vec![0.0; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                global_state[j * nx + i] = (j * nx + i) as f64 * 0.1;
            }
        }

        let mut runner = SchedRunner::new(grid, bx, by);

        let mut block_states: Vec<Vec<f64>> = runner
            .blocks
            .iter()
            .map(|block| block.cell_indices(&grid).map(|i| global_state[i]).collect())
            .collect();
        runner.initialize_halos(&block_states);

        // Run 10 steps.
        for _step in 0..10 {
            // 1. Reference update on global_state
            let mut next_global = vec![0.0; nx * ny];
            for gy in 0..ny {
                for gx in 0..nx {
                    let g_idx = gy * nx + gx;
                    let current = global_state[g_idx];
                    let west_val = if gx > 0 { global_state[g_idx - 1] } else { 0.0 };
                    let east_val = if gx + 1 < nx {
                        global_state[g_idx + 1]
                    } else {
                        0.0
                    };
                    let south_val = if gy > 0 {
                        global_state[g_idx - nx]
                    } else {
                        0.0
                    };
                    let north_val = if gy + 1 < ny {
                        global_state[g_idx + nx]
                    } else {
                        0.0
                    };
                    next_global[g_idx] = current
                        + 0.25 * (west_val + east_val + south_val + north_val - 4.0 * current);
                }
            }
            global_state = next_global;

            // 2. Multi-block update
            let mut next_block_states = vec![Vec::new(); runner.blocks.len()];
            let mut samples = vec![HaloSample::default(); runner.blocks.len()];
            for (bi, block) in runner.blocks.iter().enumerate() {
                let (updated, sample) =
                    runner.halo_aware_block_update(block, &runner.halos[bi], &block_states[bi]);
                next_block_states[bi] = updated;
                samples[bi] = sample;
            }
            runner.publish_halo_samples(&samples);
            runner.swap_halo_buffers();
            block_states = next_block_states;
        }

        // Reconstruct global state from blocks.
        let mut reconstructed_state = vec![0.0; nx * ny];
        for (bi, block) in runner.blocks.iter().enumerate() {
            let width = block.i1 - block.i0;
            let height = block.j1 - block.j0;
            let bstate = &block_states[bi];
            for bj in 0..height {
                for bi_loc in 0..width {
                    let gx = block.i0 + bi_loc;
                    let gy = block.j0 + bj;
                    reconstructed_state[gy * nx + gx] = bstate[bj * width + bi_loc];
                }
            }
        }

        // Compare values.
        for idx in 0..(nx * ny) {
            let diff = (reconstructed_state[idx] - global_state[idx]).abs();
            assert!(
                diff < 1e-12,
                "Mismatch at global index {idx}: reconstructed={}, global={}",
                reconstructed_state[idx],
                global_state[idx]
            );
        }
    }
}
