//! End-to-end tests that drive the **real** `uma-predict` tool through the full
//! CLI entry point [`crate::wire::exec`] (the same path `silicolab-compute exec`
//! runs). Ignored by default — they need `uma-predict` on PATH, the gated UMA
//! weights, and a GPU — so CI (which has none) skips them, mirroring how the
//! GROMACS WSL e2e is `#[ignore]`-gated.
//!
//! Run them manually with:
//! ```text
//! PATH="<venv>/bin:$PATH" \
//! UMA_PREDICT_CHECKPOINT="<...>/uma-s-1p1.pt" \
//! cargo test -p compute-core uma -- --ignored --nocapture
//! ```

use nalgebra::Point3;

use crate::domain::{Atom, Structure};
use crate::engines::uma::{UmaKind, UmaRequest, UmaTask};
use crate::wire::{Engine, EngineOutcome, EngineRequest, exec};

fn water() -> Structure {
    Structure::new(
        "water",
        vec![
            Atom {
                element: "O".to_string(),
                position: Point3::new(0.0, 0.0, 0.0),
                charge: 0.0,
            },
            Atom {
                element: "H".to_string(),
                position: Point3::new(0.0, 0.0, 0.96),
                charge: 0.0,
            },
            Atom {
                element: "H".to_string(),
                position: Point3::new(0.93, 0.0, -0.24),
                charge: 0.0,
            },
        ],
    )
}

/// Serialize a request, run it through the real `wire::exec` CLI entry, and read
/// the outcome back — exactly the on-disk `request.json`/`outcome.json` contract
/// the headless worker uses.
fn run_through_exec(request: UmaRequest, tag: &str) -> EngineOutcome {
    let engine_request = EngineRequest::new(Engine::Uma(request));
    let dir = std::env::temp_dir().join(format!("uma_e2e_{tag}"));
    std::fs::create_dir_all(&dir).expect("create work dir");
    let request_path = dir.join("request.json");
    let outcome_path = dir.join("outcome.json");
    std::fs::write(
        &request_path,
        serde_json::to_vec(&engine_request).expect("serialize request"),
    )
    .expect("write request.json");

    exec(&request_path, &outcome_path).expect("wire::exec should succeed");

    serde_json::from_slice(&std::fs::read(&outcome_path).expect("read outcome.json"))
        .expect("parse outcome")
}

fn checkpoint() -> String {
    std::env::var("UMA_PREDICT_CHECKPOINT")
        .expect("set UMA_PREDICT_CHECKPOINT to a local uma-*.pt to run the UMA e2e tests")
}

#[test]
#[ignore = "requires uma-predict on PATH, the gated UMA weights, and a GPU"]
fn uma_single_point_runs_end_to_end_through_exec() {
    let request = UmaRequest {
        structure: water(),
        task: UmaTask::Omol,
        kind: UmaKind::SinglePoint,
        charge: 0,
        multiplicity: 1,
        fmax: 0.05,
        max_steps: 100,
        checkpoint: Some(checkpoint()),
    };

    let EngineOutcome::Uma(outcome) = run_through_exec(request, "sp") else {
        panic!("expected a UMA outcome");
    };

    assert!(
        outcome.energy_ev.is_finite(),
        "energy should be finite, got {}",
        outcome.energy_ev
    );
    assert!(outcome.converged, "single point is trivially converged");
    let forces = outcome
        .forces_ev_per_angstrom
        .expect("single point reports forces");
    assert_eq!(forces.len(), 3, "one force vector per atom");
    assert!(outcome.optimized_structure.is_none());
    eprintln!("UMA water single point: E = {:.4} eV", outcome.energy_ev);
}

#[test]
#[ignore = "requires uma-predict on PATH, the gated UMA weights, and a GPU"]
fn uma_relaxation_runs_end_to_end_through_exec() {
    let request = UmaRequest {
        structure: water(),
        task: UmaTask::Omol,
        kind: UmaKind::Relax,
        charge: 0,
        multiplicity: 1,
        fmax: 0.05,
        max_steps: 50,
        checkpoint: Some(checkpoint()),
    };

    let EngineOutcome::Uma(outcome) = run_through_exec(request, "relax") else {
        panic!("expected a UMA outcome");
    };

    assert!(outcome.energy_ev.is_finite());
    let relaxed = outcome
        .optimized_structure
        .expect("relaxation returns the optimized structure");
    assert_eq!(relaxed.atoms.len(), 3, "atom count is preserved");
    // The grafted topology restores the original element labels.
    assert_eq!(relaxed.atoms[0].element, "O");
    eprintln!(
        "UMA water relaxation: E = {:.4} eV, converged = {}",
        outcome.energy_ev, outcome.converged
    );
}
