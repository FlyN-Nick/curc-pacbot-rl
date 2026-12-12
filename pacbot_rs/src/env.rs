use crate::grid::{coords_to_node, DISTANCE_MATRIX, NODE_COORDS, VALID_ACTIONS};
use ndarray::{s, Array, Array3};
use num_enum::{IntoPrimitive, TryFromPrimitive};
#[cfg(feature = "python")]
use numpy::{IntoPyArray, PyArray3};
use pacbot_rs_2::game_modes::GameMode;
use pacbot_rs_2::game_state::GameState;
use pacbot_rs_2::location::{Direction, Direction::*, LocationState};
use pacbot_rs_2::variables::{self, GHOST_FRIGHT_STEPS, INIT_LEVEL};
#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
use serde::{Deserialize, Serialize};

#[cfg(feature = "python")]
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
#[pyclass]
pub struct PacmanGymConfiguration {
    /// If true, other "random" options apply; in addition:
    /// - Pacman starting position is randomized
    /// - Sometimes some of the pellets are wiped from the board
    #[pyo3(get, set)]
    pub random_start: bool,
    /// If this && `random_start`, randomize the ghosts' starting positions
    #[pyo3(get, set)]
    pub randomize_ghosts: bool,
    /// If this && `random_start`, instead of wiping half the board (4 times in 5), remove a
    /// random share of the pellets, drawn uniformly from 0 to 98% per game, anywhere on the board
    #[pyo3(get, set)]
    pub random_pellet_removal: bool,

    /// If true, randomize pacman speed per game, else [`NORMAL_TICKS_PER_STEP`]
    #[pyo3(get, set)]
    pub random_ticks: bool,
    /// If `random_ticks`, the minimum number of game ticks per pacman action (randomized per game)
    ///
    /// - Default 4 (3 gu/s), meaning the game steps 4 times for each action Pacman takes
    /// - See [`NORMAL_TICKS_PER_STEP`]
    #[pyo3(get, set)]
    pub random_ticks_per_step_min: u32,
    /// If `random_ticks`, the maximum number of game ticks per pacman action (randomized per game)
    ///
    /// - Default 14 (~0.86 gu/s), meaning the game steps 14 times for each action Pacman takes
    /// - See [`NORMAL_TICKS_PER_STEP`]
    #[pyo3(get, set)]
    pub random_ticks_per_step_max: u32,

    /// If true, regular pellets should never appear in the observation, even if present in the game
    ///
    /// - Default false
    ///
    /// Note: super pellets may still appear
    #[pyo3(get, set)]
    pub obs_ignore_regular_pellets: bool,
    /// If true, super pellets should never appear in the observation, even if present in the game
    ///
    /// - Default false
    ///
    /// Note: regular pellets may still appear
    #[pyo3(get, set)]
    pub obs_ignore_super_pellets: bool,
    /// If true, the observation has an 18th channel (17): the game's `latency_max` (how late
    /// the robot carries out moves, in game ticks) over the ghosts' update period, as channel 15
    /// gives the speed, so a network can tell how late its moves land.
    ///
    /// - Default false: the 17 channels, exactly as before
    #[pyo3(get, set)]
    pub obs_latency: bool,
}

#[cfg(not(feature = "python"))]
#[derive(Copy, Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PacmanGymConfiguration {
    /// If true, other "random" options apply; in addition:
    /// - Pacman starting position is randomized
    /// - Sometimes some of the pellets are wiped from the board
    pub random_start: bool,
    /// If this && `random_start`, randomize the ghosts' starting positions
    pub randomize_ghosts: bool,
    /// If this && `random_start`, instead of wiping half the board (4 times in 5), remove a
    /// random share of the pellets, drawn uniformly from 0 to 98% per game, anywhere on the board
    pub random_pellet_removal: bool,

    /// If true, randomize pacman speed per game, else [`NORMAL_TICKS_PER_STEP`]
    pub random_ticks: bool,
    /// If `random_ticks`, the minimum number of game ticks per pacman action (randomized per game)
    ///
    /// - Default 4 (3 gu/s), meaning the game steps 4 times for each action Pacman takes
    /// - See [`NORMAL_TICKS_PER_STEP`]
    pub random_ticks_per_step_min: u32,
    /// If `random_ticks`, the maximum number of game ticks per pacman action (randomized per game)
    ///
    /// - Default 14 (~0.86 gu/s), meaning the game steps 14 times for each action Pacman takes
    /// - See [`NORMAL_TICKS_PER_STEP`]
    pub random_ticks_per_step_max: u32,

    /// If true, regular pellets should never appear in the observation, even if present in the game
    ///
    /// - Default false
    ///
    /// Note: super pellets may still appear
    pub obs_ignore_regular_pellets: bool,
    /// If true, super pellets should never appear in the observation, even if present in the game
    ///
    /// - Default false
    ///
    /// Note: regular pellets may still appear
    pub obs_ignore_super_pellets: bool,
    /// See the Python build's field of the same name.
    pub obs_latency: bool,
}

impl Default for PacmanGymConfiguration {
    fn default() -> Self {
        Self {
            random_start: false,
            random_ticks: false,
            randomize_ghosts: false,
            random_pellet_removal: false,

            random_ticks_per_step_min: 4,
            random_ticks_per_step_max: 14,

            obs_ignore_regular_pellets: false,
            obs_ignore_super_pellets: false,
            obs_latency: false,
        }
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl PacmanGymConfiguration {
    #[new]
    pub fn new(configuration: Py<PyAny>) -> Self {
        Python::attach(|py| {
            serde_pyobject::from_pyobject(configuration.bind(py).clone()).unwrap()
        })
    }
}

pub const OBS_SHAPE: (usize, usize, usize) = (17, 28, 31);

/// The observation's shape under `config`: [`OBS_SHAPE`], with one more channel with
/// `obs_latency`.
pub fn obs_shape(config: &PacmanGymConfiguration) -> (usize, usize, usize) {
    (OBS_SHAPE.0 + usize::from(config.obs_latency), OBS_SHAPE.1, OBS_SHAPE.2)
}

pub const TICKS_PER_UPDATE: u32 = 12;
/// How many ticks the game should move every step normally. Ghosts move every 12 ticks.
///
/// - At 8 ticks/step (1.5 gu/s), the game steps 8 times for each action Pacman takes
/// - Lower ticks/step simulates a faster robot/easier game
/// - Higher ticks/step simulates a slower robot/harder game
/// - The game steps at 12 - 2 * ((level as i32) - 1) ticks/step
/// - At level 1 with 4 pacman ticks/step and 12 ghost ticks/step, pacman takes 3 actions for every 1 ghost actions
/// - Convert to average grid units per second using: 12 / ticks/step
const NORMAL_TICKS_PER_STEP: u32 = 8;

/// Version of the environment rules. Checkpoints record the version they were
/// trained with (as `env_version` in their metadata) so they can be evaluated
/// and deployed under the same rules.
///
/// 1. [`PacmanGym::are_ghosts_close`] summed ghost distances in an `i8`, which
///    wrapped at 128, so far-away or not-yet-spawned ghosts counted as close.
/// 2. The sum no longer overflows, and only ghosts on the board count.
pub const LATEST_ENV_VERSION: u32 = 2;

/// Penalty for turning.
const TURN_PENALTY: i32 = -2;

const LAST_REWARD: u16 = 3_000;

/// The parts a step's reward is split into, for training with a separate value for each
/// (Hybrid Reward Architecture, van Seijen et al. 2017); they add up to the step's reward:
/// 0. pellets eaten (10 points each)
/// 1. super pellets eaten (50 points each)
/// 2. the rest of the score: ghosts eaten and fruit
/// 3. the death penalty
/// 4. the clear bonus
/// 5. shaping: the turn penalty, the penalty for being next to a ghost, and the ghosts'
///    closeness while they wait to be freed
pub const NUM_REWARD_PARTS: usize = 6;
pub const REWARD_PART_NAMES: [&str; NUM_REWARD_PARTS] =
    ["pellets", "super_pellets", "ghosts_fruit", "death", "clear", "shaping"];

#[derive(Clone, Copy, Debug, Eq, PartialEq, TryFromPrimitive, IntoPrimitive)]
#[repr(u8)]
pub enum Action {
    Stay = 0,
    Down = 1,
    Up = 2,
    Left = 3,
    Right = 4,
}

impl Action {
    /// Converts the given action index into an `Action`.
    ///
    /// Panics if index is outside the range `0..5`.
    pub fn from_index(index: usize) -> Self {
        Self::try_from_primitive(index.try_into().unwrap()).unwrap()
    }
}

impl From<Direction> for Action {
    fn from(value: Direction) -> Self {
        match value {
            Up => Action::Up,
            Left => Action::Left,
            Down => Action::Down,
            Right => Action::Right,
            Stay => Action::Stay,
        }
    }
}

impl From<Action> for Direction {
    fn from(value: Action) -> Self {
        match value {
            Action::Up => Up,
            Action::Left => Left,
            Action::Down => Down,
            Action::Right => Right,
            Action::Stay => Stay,
        }
    }
}

#[cfg(feature = "python")]
impl<'a, 'py> FromPyObject<'a, 'py> for Action {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let index: u8 = ob.extract()?;
        Action::try_from_primitive(index).map_err(|_| PyValueError::new_err("Invalid action"))
    }
}

#[cfg(feature = "python")]
impl<'py> IntoPyObject<'py> for Action {
    type Target = pyo3::types::PyInt;
    type Output = Bound<'py, Self::Target>;
    type Error = std::convert::Infallible;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        u8::from(self).into_pyobject(py)
    }
}

#[cfg(feature = "python")]
#[derive(Clone)]
#[pyclass]
pub struct PacmanGym {
    pub game_state: GameState,
    last_score: u16,
    last_action: Action,
    last_reward_parts: [i32; NUM_REWARD_PARTS],
    #[pyo3(get, set)]
    pub purgatory_pellets: u16,
    #[pyo3(get, set)]
    pub ghost_proximities: u32,

    pub ticks_per_step: u32,

    /// Version of the environment rules; see [`LATEST_ENV_VERSION`].
    /// Kept across resets.
    #[pyo3(get)]
    pub env_version: u32,

    /// Observation channels 8-11 hold each ghost's next square (its square plus the
    /// direction it is moving in) instead of a copy of its current square. Kept across resets.
    #[pyo3(get, set)]
    pub ghost_next_obs: bool,

    /// If true, play the whole game, as in competition: a lost life costs the death penalty but
    /// the game goes on (from the respawn, pellets kept), a cleared board earns the clear bonus
    /// and the next level starts (the engine resets the board and speeds up the ghosts), and the
    /// game ends when the last life is lost. If false (the default), the game ends at the first
    /// lost life or cleared board. Kept across resets.
    #[pyo3(get, set)]
    pub full_game: bool,

    /// Latency: before each move, the game runs a random 0 to `latency_max` extra ticks with
    /// Pacman still on his square (the ghosts keep moving), as when the robot carries a move out
    /// late; a lost life during them ends the step. 0 (the default) adds none and draws nothing,
    /// so games are exactly as without it. Kept across resets.
    #[pyo3(get, set)]
    pub latency_max: u32,

    /// The seed of the latency draws, apart from the game's own (see `latency_max`). Set from the
    /// seed given to reset and to `seed`, so a seeded game's delays repeat too; search copies of
    /// the game draw a new one, so a search can't see the real game's coming delays.
    #[pyo3(get, set)]
    pub latency_seed: u64,

    /// Two-regime stall delay: with per-move probability `stall_prob` (0.0, off by default), the
    /// move stalls for a random `stall_min..=stall_max` extra ticks instead of `0..=latency_max`.
    /// Kept across resets.
    pub stall_prob: f64,

    /// Minimum extra ticks for an occasional robot stall (see `stall_prob`). Kept across resets.
    #[pyo3(get, set)]
    pub stall_min: u32,

    /// Maximum extra ticks for an occasional robot stall (see `stall_prob`). Kept across resets.
    #[pyo3(get, set)]
    pub stall_max: u32,

    /// If true (the default, unless PACBOT_ANGER_FIX=0 when the game is made), the chase/scatter
    /// timer stops once the ghosts get angry at 20 pellets, so they chase for the rest of the
    /// board. If false, it still runs at exactly 20, as in the engine and the competition server
    /// before https://github.com/Pacbot-Competition/Pacbot-2/pull/22: Pacman could wait there for
    /// scatter, then eat one more pellet and keep the ghosts in it. Kept across resets.
    #[pyo3(get, set)]
    pub anger_fix: bool,
}

#[cfg(not(feature = "python"))]
#[derive(Clone)]
pub struct PacmanGym {
    pub game_state: GameState,
    last_score: u16,
    last_action: Action,
    last_reward_parts: [i32; NUM_REWARD_PARTS],
    pub purgatory_pellets: u16,
    pub ghost_proximities: u32,

    pub ticks_per_step: u32,

    /// Version of the environment rules; see [`LATEST_ENV_VERSION`].
    /// Kept across resets.
    pub env_version: u32,

    /// See the Python build's field of the same name.
    pub ghost_next_obs: bool,

    /// See the Python build's field of the same name.
    pub full_game: bool,

    /// See the Python build's field of the same name.
    pub latency_max: u32,

    /// See the Python build's field of the same name.
    pub latency_seed: u64,

    /// See the Python build's field of the same name.
    pub stall_prob: f64,

    /// See the Python build's field of the same name.
    pub stall_min: u32,

    /// See the Python build's field of the same name.
    pub stall_max: u32,

    /// See the Python build's field of the same name.
    pub anger_fix: bool,
}

fn modify_bit_u32(num: &mut u32, bit_idx: usize, bit_val: bool) {
    // If the bit is true, we should set the bit, otherwise we clear it
    if bit_val {
        *num |= 1 << bit_idx;
    } else {
        *num &= !(1 << bit_idx);
    }
}

/// Converts game location into our coords.
fn loc_to_pos(loc: LocationState) -> Option<(usize, usize)> {
    if loc.row != 32 && loc.col != 32 {
        Some((loc.col as usize, (31 - loc.row - 1) as usize))
    } else {
        None
    }
}

/// The square a ghost moves to at the next update, in our coords: one square ahead in the
/// direction it is facing. None if the ghost is off the board or the square is outside it.
fn ghost_next_pos(loc: LocationState) -> Option<(usize, usize)> {
    loc_to_pos(loc)?;
    let (row, col) = loc.get_ahead_coords(1);
    if (0..31).contains(&row) && (0..28).contains(&col) {
        loc_to_pos(LocationState { row, col, dir: loc.dir })
    } else {
        None
    }
}

/// The latency seed of a game with this seed: a different stream from the game's own.
fn latency_seed_for(seed: u64) -> u64 {
    seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x4C41_5445_4E43_5900
}

// Common Rust Implementation
impl PacmanGym {
    pub fn new(config: &PacmanGymConfiguration) -> Self {
        Self::new_with_seed(config, None)
    }

    /// A new game; see reset_with_seed.
    pub fn new_with_seed(config: &PacmanGymConfiguration, seed: Option<u64>) -> Self {
        let mut s = Self {
            purgatory_pellets: 0,
            ghost_proximities: 0,
            last_score: 0,
            last_action: Action::Stay,
            last_reward_parts: [0; NUM_REWARD_PARTS],
            game_state: GameState::new(),
            ticks_per_step: NORMAL_TICKS_PER_STEP,
            env_version: LATEST_ENV_VERSION,
            ghost_next_obs: false,
            full_game: false,
            latency_max: 0,
            latency_seed: 0,
            stall_prob: 0.0,
            stall_min: 0,
            stall_max: 0,
            anger_fix: std::env::var("PACBOT_ANGER_FIX").map_or(true, |v| v != "0"),
        };
        s.reset_with_seed(config, seed);
        s
    }

    pub fn reset(&mut self, config: &PacmanGymConfiguration) {
        self.reset_with_seed(config, None)
    }

    /// A reset whose random choices all come from `seed`, when given: the start (speed,
    /// positions, pellets) and the game's own randomness (frightened ghosts' moves), so the
    /// same seed and the same moves give the same game. Without one, they are random.
    pub fn reset_with_seed(&mut self, config: &PacmanGymConfiguration, seed: Option<u64>) {
        let rng = &mut match seed {
            Some(seed) => SmallRng::seed_from_u64(seed),
            None => SmallRng::from_entropy(),
        };
        // Apart from `rng`, so the rest of the game is the same with and without latency
        self.latency_seed = match seed {
            Some(seed) => latency_seed_for(seed),
            None => rand::random(),
        };
        self.purgatory_pellets = 0;
        self.last_score = 0;
        self.last_action = Action::Stay;
        self.game_state = GameState::new_with_seed(rng.gen());
        self.game_state.paused = false;

        self.ticks_per_step = if config.random_ticks {
            rng.gen_range(config.random_ticks_per_step_min..=config.random_ticks_per_step_max)
        } else {
            NORMAL_TICKS_PER_STEP
        };

        if config.random_start {
            let mut random_pos = || *NODE_COORDS.choose(rng).unwrap();

            let pac_random_pos = random_pos();
            self.game_state.pacman_loc = LocationState::new(pac_random_pos.0, pac_random_pos.1, Up);

            if config.randomize_ghosts {
                for ghost in &mut self.game_state.ghosts {
                    ghost.trapped_steps = 0;
                    let ghost_random_pos = random_pos();
                    // find a valid next space
                    let index = coords_to_node(ghost_random_pos).expect("invalid random pos!");
                    let valid_moves = VALID_ACTIONS[index]
                        .iter()
                        .enumerate()
                        .filter(|(_, b)| **b)
                        .nth(1)
                        .unwrap();
                    ghost.loc = LocationState {
                        row: ghost_random_pos.0,
                        col: ghost_random_pos.1,
                        dir: match valid_moves.0 {
                            1 => Down,
                            2 => Up,
                            3 => Right,
                            4 => Left,
                            _ => unreachable!(),
                        },
                    };
                    ghost.next_loc = ghost.loc;
                }
            }

            if config.random_pellet_removal {
                // Remove each pellet with the same probability, drawn per game
                let removal: f64 = rng.gen_range(0.0..=0.98);
                for row in 0..31 {
                    for col in 0..28 {
                        if self.game_state.pellet_at((row, col)) && rng.gen_bool(removal) {
                            modify_bit_u32(
                                &mut self.game_state.pellets[row as usize],
                                col as usize,
                                false,
                            );
                            self.game_state.decrement_num_pellets();
                        }
                    }
                }
            } else {
                // Randomly remove pellets from half the board (left, right, top, bottom) or don't.
                let wipe_type = rng.gen_range(0..=4);
                if wipe_type != 0 {
                    for row in 0..31 {
                        for col in 0..28 {
                            if self.game_state.pellet_at((row, col))
                                && match wipe_type {
                                    1 => col < 28 / 2,
                                    2 => col >= 28 / 2,
                                    3 => row < 31 / 2,
                                    4 => row >= 31 / 2,
                                    _ => unreachable!(),
                                }
                            {
                                modify_bit_u32(
                                    &mut self.game_state.pellets[row as usize],
                                    col as usize,
                                    false,
                                );
                                self.game_state.decrement_num_pellets();
                            }
                        }
                    }
                }
            }
        }
    }

    /// Advances the game one tick (see `anger_fix`).
    fn tick(&mut self) {
        let mode_steps = self.game_state.mode_steps;
        self.game_state.step();
        // The engine counts the timer down at 20 pellets; put the step back
        if self.anger_fix
            && self.game_state.get_num_pellets() == variables::ANGER_THRESHOLD1
            && mode_steps.checked_sub(1) == Some(self.game_state.mode_steps)
        {
            self.game_state.mode_steps = mode_steps;
        }
    }

    /// Performs an action and steps the environment.
    /// Returns (reward, done).
    pub fn step(&mut self, action: Action) -> (i32, bool) {
        let pellets_before = self.remaining_pellets();
        let prox_old = self.calc_ghost_proximities();
        // Before the move: Pacman can die walking into a ghost
        let lives_before = self.game_state.get_lives();
        let level_before = self.game_state.get_level();
        // Latency: the ghosts move on while Pacman's move is still to come
        let delay = self.draw_latency();
        for _ in 0..delay {
            self.tick();
            if self.is_done()
                || self.game_state.get_lives() < lives_before
                || self.game_state.get_level() != level_before
            {
                break;
            }
        }
        let delayed_out = self.game_state.get_lives() < lives_before || self.is_done();
        // Update Pacman pos (not after a life lost waiting for it)
        if !delayed_out {
            self.move_one_cell(action);
        }
        // Pacman moves only here, so a pellet eaten this step is on this square
        let pacman_square = (self.game_state.pacman_loc.row, self.game_state.pacman_loc.col);

        // step through environment multiple times
        let turn_penalty = if self.last_action == action || self.last_action == Action::Stay {
            0
        } else {
            TURN_PENALTY
        };
        for _ in 0..if delayed_out { 0 } else { self.ticks_per_step } {
            self.tick();
            // A step ends at a lost life or a cleared board, so its reward is that event's
            if self.is_done()
                || self.game_state.get_lives() < lives_before
                || self.game_state.get_level() != level_before
            {
                break;
            }
        }
        self.last_action = action;
        let lost_life = self.game_state.get_lives() < lives_before;
        let cleared = !lost_life && self.game_state.get_level() != level_before;
        if self.full_game && lost_life {
            // The engine pauses at a death; the competition server, in competition mode, doesn't
            self.game_state.paused = false;
        }

        let game_state = &self.game_state;

        let done = self.is_done();

        let pellets_after = self.remaining_pellets();
        if !self.all_ghosts_freed() && self.all_ghosts_not_frightened() {
            self.purgatory_pellets += pellets_after.saturating_sub(pellets_before);
        }

        // The reward is raw difference in game score, minus a penalty for dying or
        // plus a bonus for clearing the board, kept split into its parts (NUM_REWARD_PARTS).
        let mut parts = [0_i32; NUM_REWARD_PARTS];
        let score_change = game_state.curr_score as i32 - self.last_score as i32;
        // A cleared board was eaten to its last pellet, and the next board starts with
        // Pacman's square eaten too
        let eaten = if cleared {
            pellets_before + variables::INIT_PELLET_COUNT.saturating_sub(pellets_after)
        } else {
            pellets_before.saturating_sub(pellets_after)
        } as i32;
        // Every pellet eaten this step was on Pacman's square
        let super_eaten = if pacbot_rs_2::location::is_super_pellet(pacman_square) { eaten } else { 0 };
        parts[0] = (eaten - super_eaten) * variables::PELLET_POINTS as i32;
        parts[1] = super_eaten * variables::SUPER_PELLET_POINTS as i32;
        parts[2] = score_change - parts[0] - parts[1];
        parts[5] += turn_penalty;
        if lost_life {
            // Pacman died.
            parts[3] += -200;
        } else if cleared {
            // Pacman cleared the board! Good Pacman.
            parts[4] += LAST_REWARD as i32;
        }
        // Punishment for being too close to a ghost
        let pacbot_pos = self.game_state.pacman_loc;
        for ghost in &game_state.ghosts {
            if !ghost.is_frightened() {
                let ghost_pos = ghost.loc;
                parts[5] += match (pacbot_pos.row - ghost_pos.row).abs()
                    + (pacbot_pos.col - ghost_pos.col).abs()
                {
                    1 => -50,
                    2 => -20,
                    _ => 0,
                };
            }
        }
        // Purgatory only
        if !self.all_ghosts_freed() && self.all_ghosts_not_frightened() && !self.are_ghosts_close()
        {
            // In purgatory mode, it is advantagous to keep ghosts close together
            let prox = self.calc_ghost_proximities();
            if prox != 0 {
                self.ghost_proximities = prox;
                parts[5] += (prox_old as i32 - self.ghost_proximities as i32) / 10;
            }
        }
        self.last_score = game_state.curr_score;
        self.last_reward_parts = parts;
        let reward = parts.iter().sum();

        (reward, done)
    }

    pub fn score(&self) -> u32 {
        self.game_state.curr_score as u32
    }

    pub fn lives(&self) -> u8 {
        self.game_state.get_lives()
    }

    pub fn is_done(&self) -> bool {
        if self.full_game {
            self.game_state.get_lives() == 0
        } else {
            self.game_state.get_lives() < 3 || self.game_state.get_level() != INIT_LEVEL
        }
    }

    /// The level being played (1 at the start; each cleared board adds one).
    pub fn level(&self) -> u8 {
        self.game_state.get_level()
    }

    pub fn first_ai_done(&self) -> bool {
        // are super pellets gone and ghosts not frightened? then switch models
        [(3, 1), (3, 26), (23, 1), (23, 26)].into_iter().all(|x| !self.game_state.pellet_at(x))
            && self.game_state.ghosts.iter().all(|g| !g.is_frightened())
    }

    pub fn all_ghosts_freed(&self) -> bool {
        // are all ghosts freed from pen?
        self.game_state.ghosts.iter().all(|g| !g.is_trapped())
    }

    pub fn all_ghosts_not_frightened(&self) -> bool {
        // are all ghosts not frightened?
        self.game_state.ghosts.iter().all(|g| !g.is_frightened())
    }

    pub fn are_ghosts_close(&self) -> bool {
        // are the ghosts collectively close enough?
        // for now, acceptable distance maximum is 30
        let p = self.game_state.pacman_loc;
        let distance = |g: LocationState| (p.row - g.row).abs() + (p.col - g.col).abs();
        if self.env_version < 2 {
            // Version 1 summed in an i8 that wrapped at 128 (and would panic in
            // debug builds); reproduced for checkpoints trained with it.
            let mut total_distance: i8 = 0;
            for ghost in self.game_state.ghosts {
                total_distance = total_distance.wrapping_add(distance(ghost.loc));
            }
            return total_distance < 30;
        }
        // Ghosts that aren't on the board (not yet spawned) are neither close nor far.
        let mut on_board =
            self.game_state.ghosts.iter().filter(|g| loc_to_pos(g.loc).is_some()).peekable();
        if on_board.peek().is_none() {
            return false;
        }
        on_board.map(|g| distance(g.loc) as i32).sum::<i32>() < 30
    }

    /// Maze distance, in squares, from Pacman to the nearest ghost that can catch him: one on
    /// the maze that isn't frightened. None if there is none (e.g. all frightened or in the pen).
    pub fn nearest_danger_distance(&self) -> Option<u8> {
        let p = self.game_state.pacman_loc;
        let pacman = coords_to_node((p.row, p.col))?;
        self.game_state
            .ghosts
            .iter()
            .filter(|g| !g.is_frightened())
            .filter_map(|g| coords_to_node((g.loc.row, g.loc.col)))
            .map(|ghost| DISTANCE_MATRIX[pacman][ghost])
            .min()
    }

    pub fn remaining_pellets(&self) -> u16 {
        self.game_state.get_num_pellets()
    }

    /// Returns the action mask that is `True` for currently-valid actions and
    /// `False` for currently-invalid actions.
    pub fn action_mask(&self) -> [bool; 5] {
        let p = self.game_state.pacman_loc;
        [
            true,
            !self.game_state.wall_at((p.row + 1, p.col)),
            !self.game_state.wall_at((p.row - 1, p.col)),
            !self.game_state.wall_at((p.row, p.col - 1)),
            !self.game_state.wall_at((p.row, p.col + 1)),
        ]
    }

    /// Returns the action mask that is `True` for currently-valid actions and
    /// `False` for currently-invalid actions.
    pub fn purgatory_action_mask(&self) -> [bool; 5] {
        let p = self.game_state.pacman_loc;
        [
            true,
            !self.game_state.wall_at((p.row + 1, p.col))
                && !(((p.row + 1 == 3) || (p.row + 1 == 23)) && ((p.col == 1) || (p.col == 26))),
            !self.game_state.wall_at((p.row - 1, p.col))
                && !(((p.row - 1 == 3) || (p.row - 1 == 23)) && ((p.col == 1) || (p.col == 26))),
            !self.game_state.wall_at((p.row, p.col - 1))
                && !(((p.row == 3) || (p.row == 23)) && ((p.col - 1 == 1) || (p.col - 1 == 26))),
            !self.game_state.wall_at((p.row, p.col + 1))
                && !(((p.row == 3) || (p.row == 23)) && ((p.col + 1 == 1) || (p.col + 1 == 26))),
        ]
    }

    /// Prints a representation of the game state to standard output.
    pub fn print_game_state(&self) {
        // Print the score.
        print!("Score: {}", self.score());
        if self.is_done() {
            print!("  [DONE]");
        }
        println!();

        let game_state = &self.game_state;

        // Print the game grid.
        let ghost_char = |x, y| {
            for (i, ch) in ['R', 'P', 'B', 'O'].iter().enumerate() {
                if (x, y) == (game_state.ghosts[i].loc.row, game_state.ghosts[i].loc.col) {
                    let color =
                        if game_state.ghosts[i].is_frightened() { "96" } else { "38;5;206" };
                    return Some((*ch, color));
                }
            }
            None
        };
        for row in 0..31 {
            for col in 0..28 {
                let (ch, style) =
                    if (row, col) == (game_state.pacman_loc.row, game_state.pacman_loc.col) {
                        ('@', "93")
                    } else if let Some(ch) = ghost_char(row, col) {
                        ch
                    } else if game_state.wall_at((row, col)) {
                        ('#', "90")
                    } else if (row, col) == (game_state.fruit_loc.row, game_state.fruit_loc.col)
                        && game_state.fruit_exists()
                    {
                        ('c', "31")
                    } else if game_state.pellet_at((row, col)) {
                        if ((row == 3) || (row == 23)) && ((col == 1) || (col == 26)) {
                            // super pellet
                            ('o', "")
                        } else {
                            ('.', "")
                        }
                    } else {
                        (' ', "")
                    };
                print!("\x1b[{style}m{ch}\x1b[0m");
            }
            println!();
        }
    }

    pub fn set_state(&mut self, new_state: GameState, ticks_per_step: u32) {
        self.game_state = new_state;
        self.ticks_per_step = ticks_per_step;

        self.last_action = Action::Stay;
        self.last_score = self.game_state.curr_score;
    }

    /// Whether any latency or stall distribution is active.
    pub fn has_latency(&self) -> bool {
        self.latency_max > 0 || (self.stall_prob > 0.0 && self.stall_max > 0)
    }

    /// This move's latency in game ticks (see `latency_max`, `stall_prob`); draws nothing when off.
    fn draw_latency(&mut self) -> u32 {
        if !self.has_latency() {
            return 0;
        }
        let mut rng = SmallRng::seed_from_u64(self.latency_seed);
        let delay = if self.stall_prob > 0.0
            && self.stall_max > 0
            && rng.gen_bool(self.stall_prob.clamp(0.0, 1.0))
        {
            let lo = self.stall_min.min(self.stall_max);
            rng.gen_range(lo..=self.stall_max)
        } else if self.latency_max > 0 {
            rng.gen_range(0..=self.latency_max)
        } else {
            0
        };
        self.latency_seed = rng.gen();
        delay
    }

    fn move_one_cell(&mut self, action: Action) {
        let old_pos = self.game_state.pacman_loc;
        let new_pos = match action {
            Action::Stay => (old_pos.row, old_pos.col),
            Action::Right => (old_pos.row, old_pos.col + 1),
            Action::Left => (old_pos.row, old_pos.col.saturating_sub(1)),
            Action::Up => (old_pos.row.saturating_sub(1), old_pos.col),
            Action::Down => (old_pos.row + 1, old_pos.col),
        };
        if !self.game_state.wall_at(new_pos) {
            self.game_state.set_pacman_location(new_pos);
        }
    }

    /// Returns an observation array/tensor constructed from the game state.
    pub fn obs(&self, config: &PacmanGymConfiguration) -> Array3<f32> {
        let game_state = &self.game_state;
        let mut obs_array = Array::zeros(obs_shape(config));
        let (mut wall, mut reward, mut pacman, mut ghost, mut last_ghost, mut state) = obs_array
            .multi_slice_mut((
                s![0, .., ..],
                s![1, .., ..],
                s![2..4, .., ..],
                s![4..8, .., ..],
                s![8..12, .., ..],
                s![12..15, .., ..],
            ));

        for row in 0..31 {
            for col in 0..28 {
                let obs_row = 31 - row - 1;
                wall[(col, obs_row)] = game_state.wall_at((row as i8, col as i8)) as u8 as f32;
                reward[(col, obs_row)] = if game_state.pellet_at((row as i8, col as i8)) {
                    (if ((row == 3) || (row == 23)) && ((col == 1) || (col == 26)) {
                        if config.obs_ignore_super_pellets {
                            0
                        } else {
                            variables::SUPER_PELLET_POINTS
                        }
                    } else {
                        if config.obs_ignore_regular_pellets {
                            0
                        } else {
                            variables::PELLET_POINTS
                        }
                    }) + (if game_state.num_pellets == 1 { LAST_REWARD } else { 0 })
                } else if game_state.fruit_exists()
                    && col == game_state.fruit_loc.col as usize
                    && row == game_state.fruit_loc.row as usize
                {
                    variables::FRUIT_POINTS
                } else {
                    0
                } as f32
                    / variables::COMBO_MULTIPLIER as f32;
            }
        }

        // Compute new pacman and ghost positions
        let new_pos = loc_to_pos(game_state.pacman_loc);
        let new_ghost_pos: Vec<_> = game_state.ghosts.iter().map(|g| loc_to_pos(g.loc)).collect();

        // last pos is not useful information during competition because our position changes are
        // continuous, not linked to discrete steps, which makes it difficult to track
        // in the future, the AI should be given the next position in the direction we are facing
        if let Some(last_pos) = /* self.last_pos */ new_pos {
            pacman[(0, last_pos.0, last_pos.1)] = 1.0;
        }
        if let Some(new_pos) = new_pos {
            pacman[(1, new_pos.0, new_pos.1)] = 1.0;
        }

        for (i, g) in game_state.ghosts.iter().enumerate() {
            if let Some((col, row)) = new_ghost_pos[i] {
                ghost[(i, col, row)] = 1.0;
                if g.is_frightened() {
                    state[(2, col, row)] = g.fright_steps as f32 / GHOST_FRIGHT_STEPS as f32;
                    reward[(col, row)] += 2_i32.pow(game_state.ghost_combo as u32) as f32;
                } else {
                    let state_index = if game_state.mode == GameMode::CHASE { 1 } else { 0 };
                    state[(state_index, col, row)] =
                        game_state.get_mode_steps() as f32 / GameMode::CHASE.duration() as f32;
                }
            }
        }

        // The last ghost positions are not useful: between most updates in the real competition
        // the ghosts don't move. These channels hold either a copy of the current positions or,
        // with ghost_next_obs, each ghost's next square: the game moves a ghost one square in the
        // direction it is facing at the next update, and the server broadcasts that direction.
        for (i, g) in game_state.ghosts.iter().enumerate() {
            let pos = if self.ghost_next_obs {
                ghost_next_pos(g.loc).or(new_ghost_pos[i])
            } else {
                new_ghost_pos[i]
            };
            if let Some(pos) = pos {
                last_ghost[(i, pos.0, pos.1)] = 1.0;
            }
        }

        obs_array
            .slice_mut(s![15, .., ..])
            .fill(self.ticks_per_step as f32 / game_state.get_update_period() as f32);

        // Super pellet map
        for row in 0..31 {
            for col in 0..28 {
                let obs_row = 31 - row - 1;
                if !config.obs_ignore_super_pellets
                    && game_state.pellet_at((row as i8, col as i8))
                    && ((row == 3) || (row == 23))
                    && ((col == 1) || (col == 26))
                {
                    obs_array[(16, col, obs_row)] = 1.;
                }
            }
        }

        if config.obs_latency {
            obs_array
                .slice_mut(s![17, .., ..])
                .fill(self.latency_max as f32 / game_state.get_update_period() as f32);
        }

        obs_array
    }

    pub fn calc_ghost_proximities(&self) -> u32 {
        self.game_state
            .ghosts
            .iter()
            .map(|g1| {
                self.game_state
                    .ghosts
                    .iter()
                    .map(|g2| {
                        DISTANCE_MATRIX[coords_to_node(
                            loc_to_pos(g1.loc).map(|(a, b)| (a as i8, b as i8)).unwrap_or((0, 0)),
                        )
                        .unwrap_or(0)][coords_to_node(
                            loc_to_pos(g2.loc).map(|(a, b)| (a as i8, b as i8)).unwrap_or((0, 0)),
                        )
                        .unwrap_or(0)] as u32
                    })
                    .sum::<u32>()
            })
            .sum::<u32>()
    }
}

// Python Wrappers
#[cfg(feature = "python")]
#[pymethods]
impl PacmanGym {
    /// With `seed`, the whole game is repeatable: the start and the game's own randomness come
    /// from it, so the same seed and the same moves give the same game.
    #[new]
    #[pyo3(signature = (config, seed = None))]
    pub fn py_new(config: &PacmanGymConfiguration, seed: Option<u64>) -> Self {
        Self::new_with_seed(config, seed)
    }

    #[pyo3(name = "reset", signature = (config, seed = None))]
    pub fn py_reset(&mut self, config: &PacmanGymConfiguration, seed: Option<u64>) {
        self.reset_with_seed(config, seed)
    }

    #[pyo3(name = "step")]
    pub fn py_step(&mut self, action: Action) -> (i32, bool) {
        self.step(action)
    }

    #[pyo3(name = "score")]
    pub fn py_score(&self) -> u32 {
        self.score()
    }

    #[pyo3(name = "lives")]
    pub fn py_lives(&self) -> u8 {
        self.lives()
    }

    #[pyo3(name = "level")]
    pub fn py_level(&self) -> u8 {
        self.level()
    }

    #[pyo3(name = "is_done")]
    pub fn py_is_done(&self) -> bool {
        self.is_done()
    }

    #[pyo3(name = "first_ai_done")]
    pub fn py_first_ai_done(&self) -> bool {
        self.first_ai_done()
    }

    #[pyo3(name = "all_ghosts_freed")]
    pub fn py_all_ghosts_freed(&self) -> bool {
        self.all_ghosts_freed()
    }

    #[pyo3(name = "all_ghosts_not_frightened")]
    pub fn py_all_ghosts_not_frightened(&self) -> bool {
        self.all_ghosts_not_frightened()
    }

    #[pyo3(name = "are_ghosts_close")]
    pub fn py_are_ghosts_close(&self) -> bool {
        self.are_ghosts_close()
    }

    #[pyo3(name = "nearest_danger_distance")]
    pub fn py_nearest_danger_distance(&self) -> Option<u8> {
        self.nearest_danger_distance()
    }

    #[pyo3(name = "remaining_pellets")]
    pub fn py_remaining_pellets(&self) -> u16 {
        self.remaining_pellets()
    }

    #[pyo3(name = "action_mask")]
    pub fn py_action_mask(&self) -> [bool; 5] {
        self.action_mask()
    }

    #[pyo3(name = "purgatory_action_mask")]
    pub fn py_purgatory_action_mask(&self) -> [bool; 5] {
        self.purgatory_action_mask()
    }

    /// Returns an observation array/tensor constructed from the game state.
    pub fn obs_numpy(&self, py: Python<'_>, config: &PacmanGymConfiguration) -> Py<PyArray3<f32>> {
        self.obs(config).into_pyarray(py).into()
    }

    #[pyo3(name = "print_game_state")]
    pub fn py_print_game_state(&self) {
        self.print_game_state()
    }

    /// Returns the game state serialized in the competition server's wire format,
    /// the same bytes the bot client parses from server updates.
    pub fn game_state_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, pyo3::types::PyBytes> {
        pyo3::types::PyBytes::new(py, &self.game_state.to_bytes())
    }

    /// Replaces the game state with one in the competition server's wire format.
    pub fn set_game_state_bytes(&mut self, state: &[u8], ticks_per_step: u32) -> PyResult<()> {
        let new_state = GameState::from_bytes(state, rand::random())
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.set_state(new_state, ticks_per_step);
        Ok(())
    }

    /// A copy of this environment, for searching ahead. With `reseed` (the default), the copy's
    /// random choices (frightened ghosts' moves) are drawn afresh instead of repeating the
    /// original's, so a search can't see how the real game's randomness will turn out.
    #[pyo3(signature = (reseed = true))]
    pub fn copy(&self, reseed: bool) -> Self {
        let mut env = self.clone();
        if reseed {
            env.game_state.seed = rand::random();
            env.latency_seed = rand::random();
        }
        env
    }

    /// The seed of the game's random choices (frightened ghosts' moves; the start is chosen at
    /// reset, from the seed given to reset or the constructor, or else at random). Setting it
    /// after a reset makes the rest of the game repeatable: the same seed and the same moves
    /// give the same game.
    #[getter]
    pub fn get_seed(&self) -> u64 {
        self.game_state.seed
    }

    #[setter]
    pub fn set_seed(&mut self, seed: u64) {
        self.game_state.seed = seed;
        self.latency_seed = latency_seed_for(seed);
    }

    #[classattr]
    const LATEST_ENV_VERSION: u32 = LATEST_ENV_VERSION;

    #[setter]
    pub fn set_env_version(&mut self, version: u32) -> PyResult<()> {
        if !(1..=LATEST_ENV_VERSION).contains(&version) {
            return Err(PyValueError::new_err(format!(
                "env_version must be 1..={LATEST_ENV_VERSION}, got {version}"
            )));
        }
        self.env_version = version;
        Ok(())
    }

    /// Game ticks per Pacman action (see `NORMAL_TICKS_PER_STEP`).
    #[getter]
    pub fn ticks_per_step(&self) -> u32 {
        self.ticks_per_step
    }

    /// The last step's reward split into its parts (see `NUM_REWARD_PARTS`): pellets, super
    /// pellets, ghosts and fruit, death, clear, shaping. They add up to the step's reward.
    pub fn reward_parts(&self) -> [i32; NUM_REWARD_PARTS] {
        self.last_reward_parts
    }

    #[getter]
    pub fn get_stall_prob(&self) -> f64 {
        self.stall_prob
    }

    #[setter]
    pub fn set_stall_prob(&mut self, prob: f64) -> PyResult<()> {
        if !(0.0..=1.0).contains(&prob) {
            return Err(PyValueError::new_err(format!(
                "stall_prob must be in [0, 1], got {prob}"
            )));
        }
        self.stall_prob = prob;
        Ok(())
    }

    #[classattr]
    const REWARD_PART_NAMES: [&'static str; NUM_REWARD_PARTS] = REWARD_PART_NAMES;

    // ghost_proximities and purgatory_pellets are properties (get, set) on struct, so no need for methods.
}
