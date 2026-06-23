//! External UMA (FairChem MLIP) engine.
//!
//! Unlike the in-process [`qm`](crate::engines::qm) engine, UMA inference runs in
//! an external `uma-predict` Python subprocess (the model is PyTorch). This
//! module owns only the Rust glue: the request/outcome types, writing the input
//! structure, spawning `uma-predict` through [`process`](crate::engines::process)
//! (so it inherits cancellation, streamed logs, and the launch/`command_prefix`
//! model), and parsing the JSON outcome — exactly mirroring the GROMACS engine's
//! external-tool pattern, with `gmx` replaced by `uma-predict`.

mod input;
mod output;
mod run;
mod types;

#[cfg(test)]
mod tests;

pub use run::run_uma;
pub use types::*;
