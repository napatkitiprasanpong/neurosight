//! Part 3, Response: what the system does with an event.
//!
//! ```text
//! Event -> encoder -> scheduler (rest rules) -> simulated receiver   (software, today)
//!                                            -> tactile link -> FPGA  (hardware, planned)
//! ```
//!
//! * [`encoder`]  - event -> stimulation pattern, safety limits, scheduler (SIMULATION ONLY).
//! * [`receiver`] - simulated phosphenes and the pattern player.
//! * [`tactile`]  - UART packet, pattern ROM, scheduler model and golden vectors for the FPGA.
//! * [`stim`]     - glue: event -> encoder -> scheduler -> player -> simulated flash.
//!
//! This part only reads `Event`s from `neurosight-common`. It never touches the camera.

pub mod encoder;
pub mod receiver;
pub mod stim;
pub mod tactile;
