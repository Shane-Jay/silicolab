//! Request/outcome types for the UMA (FairChem MLIP) engine.
//!
//! These mirror the shape of [`crate::engines::qm`]'s [`QmRequest`]/[`QmOutcome`],
//! but the work is performed by an external `uma-predict` subprocess rather than
//! in-process. Energies are in **eV** (UMA/ASE native), not hartree.
//!
//! [`QmRequest`]: crate::engines::qm::QmRequest
//! [`QmOutcome`]: crate::engines::qm::QmOutcome

use serde::{Deserialize, Serialize};

use crate::domain::Structure;

/// Which UMA task head to use. The head is fixed when the model is loaded, so it
/// is part of the request rather than a launch-time setting. `oc20` is the
/// catalysis/adsorption default; `omol` is the only head that consumes charge and
/// spin.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum UmaTask {
    /// Open Catalyst: metal/alloy slabs with small adsorbates (default).
    #[default]
    Oc20,
    /// Materials: bulk inorganic crystals (reports stress).
    Omat,
    /// Molecules: isolated species; honors net charge and spin multiplicity.
    Omol,
    /// Direct air capture: MOF / sorbent frameworks.
    Odac,
    /// Molecular crystals.
    Omc,
}

impl UmaTask {
    /// The lowercase keyword passed to `uma-predict --uma-task`.
    pub fn as_str(self) -> &'static str {
        match self {
            UmaTask::Oc20 => "oc20",
            UmaTask::Omat => "omat",
            UmaTask::Omol => "omol",
            UmaTask::Odac => "odac",
            UmaTask::Omc => "omc",
        }
    }

    /// All task heads, in GUI-dropdown order.
    pub fn all() -> [UmaTask; 5] {
        [
            UmaTask::Oc20,
            UmaTask::Omat,
            UmaTask::Omol,
            UmaTask::Odac,
            UmaTask::Omc,
        ]
    }
}

/// Which calculation to run. Mirrors the energy/optimize split of
/// [`QmKind`](crate::engines::qm::QmKind); UMA has no frequencies path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum UmaKind {
    /// Energy and forces at the current geometry. Does not move atoms.
    SinglePoint,
    /// ASE BFGS relaxation at fixed cell; the optimized geometry is returned.
    Relax,
}

impl UmaKind {
    pub fn label(self) -> &'static str {
        match self {
            UmaKind::SinglePoint => "single point",
            UmaKind::Relax => "relaxation",
        }
    }
}

/// A request to run a UMA calculation on `structure`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UmaRequest {
    #[serde(with = "crate::payload::structure_serde")]
    pub structure: Structure,
    pub task: UmaTask,
    pub kind: UmaKind,
    /// Net charge. Only consumed by the `omol` head.
    pub charge: i32,
    /// Spin multiplicity, `2S + 1` (1 = singlet). Only consumed by the `omol`
    /// head.
    pub multiplicity: u32,
    /// Relaxation force tolerance in eV/Å. Used only when `kind == Relax`.
    pub fmax: f64,
    /// Relaxation step cap. Used only when `kind == Relax`.
    pub max_steps: u32,
    /// Absolute path to the model checkpoint (`uma-*.pt`), resolved on the host
    /// that runs the job (for a remote run it must exist on that host). Required:
    /// `None` causes an immediate run-time error (there is no launch fallback).
    pub checkpoint: Option<String>,
}

impl UmaRequest {
    /// A single-point energy/forces request with default relaxation fields.
    pub fn single_point(structure: Structure, task: UmaTask) -> Self {
        Self {
            structure,
            task,
            kind: UmaKind::SinglePoint,
            charge: 0,
            multiplicity: 1,
            fmax: 0.05,
            max_steps: 100,
            checkpoint: None,
        }
    }
}

/// The result of a UMA calculation. Energies are in **eV** (UMA/ASE native).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UmaOutcome {
    /// Total potential energy, eV.
    pub energy_ev: f64,
    /// Per-atom forces, eV/Å. `None` if the predictor did not report them.
    pub forces_ev_per_angstrom: Option<Vec<[f64; 3]>>,
    /// Whether a relaxation converged (`max|F| <= fmax`, computed by the
    /// predictor). A single point is trivially `true`.
    pub converged: bool,
    /// Present only for [`UmaKind::Relax`]: the relaxed structure (Å).
    #[serde(with = "crate::payload::structure_serde_opt")]
    pub optimized_structure: Option<Structure>,
    /// Pre-formatted, human-readable report of the result.
    pub summary: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_keyword_round_trips_through_serde() {
        for task in UmaTask::all() {
            let json = serde_json::to_string(&task).expect("serialize");
            assert_eq!(json, format!("\"{}\"", task.as_str()));
            let back: UmaTask = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(back, task);
        }
    }

    #[test]
    fn all_tasks_are_distinct_and_complete() {
        assert_eq!(UmaTask::all().len(), 5);
        assert_eq!(UmaTask::default(), UmaTask::Oc20);
    }

    #[test]
    fn single_point_uses_sane_defaults() {
        let request = UmaRequest::single_point(Structure::new("empty", Vec::new()), UmaTask::Oc20);
        assert_eq!(request.kind, UmaKind::SinglePoint);
        assert_eq!(request.charge, 0);
        assert_eq!(request.multiplicity, 1);
        assert!((request.fmax - 0.05).abs() < 1e-12);
        assert!(request.checkpoint.is_none());
    }
}
