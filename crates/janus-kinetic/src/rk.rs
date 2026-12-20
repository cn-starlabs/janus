//! Reusable Runge–Kutta storage for one distribution in either dimension.
//! The kinetic step returns an updated state, so its increment must be
//! measured relative to that stage's input, not the beginning of the step.

#[derive(Default)]
pub(crate) struct RkScratch {
    base: Vec<f64>,
    input: Vec<f64>,
    sum: Vec<f64>,
}

impl RkScratch {
    pub fn save(&mut self, state: &[f64]) {
        self.base.resize(state.len(), 0.0);
        self.base.copy_from_slice(state);
    }

    pub fn finish_rk2(&self, state: &mut [f64]) {
        for (u, &base) in state.iter_mut().zip(&self.base) {
            *u = 0.5 * base + 0.5 * *u;
        }
    }

    pub fn advance_rk4(&mut self, state: &mut [f64], stage: usize) {
        if stage == 0 {
            self.input.resize(state.len(), 0.0);
            self.sum.resize(state.len(), 0.0);
        }
        let weight = [1.0, 2.0, 2.0, 1.0][stage];
        let next = [0.5, 0.5, 1.0, 0.0][stage];
        for (((u, &base), input), sum) in state
            .iter_mut()
            .zip(&self.base)
            .zip(&mut self.input)
            .zip(&mut self.sum)
        {
            let delta = *u - if stage == 0 { base } else { *input };
            *sum = if stage == 0 {
                delta
            } else {
                *sum + weight * delta
            };
            if stage == 3 {
                *u = base + *sum / 6.0;
            } else {
                *input = base + next * delta;
                *u = *input;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rk4_matches_linear_stability_polynomial_across_steps() {
        let mut scratch = RkScratch::default();
        let mut u = [1.0];
        let z: f64 = -0.5;
        let factor = 1.0 + z + z.powi(2) / 2.0 + z.powi(3) / 6.0 + z.powi(4) / 24.0;
        for step in 1..=4 {
            scratch.save(&u);
            for stage in 0..4 {
                u[0] += z * u[0];
                scratch.advance_rk4(&mut u, stage);
            }
            assert!((u[0] - factor.powi(step)).abs() < 1e-14);
        }
    }
}
