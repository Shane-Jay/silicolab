//! Parsing the JSON outcome and relaxed structure written by `uma-predict`.

use std::{fs, path::Path};

use anyhow::{Context, Result, bail};
use serde::Deserialize;

use crate::domain::Structure;
use crate::io::{structure_codec::parse_structure, structure_format::StructureFormat};

/// The JSON document `uma-predict once --out <file>` writes. Field names match
/// the Python contract; serde renames map them to idiomatic Rust names.
#[derive(Debug, Deserialize)]
pub(crate) struct UmaOutcomeJson {
    pub status: String,
    #[serde(rename = "energy_eV", default)]
    pub energy_ev: f64,
    #[serde(rename = "forces_eV_per_A", default)]
    pub forces: Option<Vec<[f64; 3]>>,
    #[serde(default)]
    pub converged: bool,
    #[serde(default)]
    pub relaxed_path: Option<String>,
    #[serde(default)]
    pub nsteps: Option<u32>,
    #[serde(default)]
    pub fmax_final: Option<f64>,
    #[serde(default)]
    pub device: Option<String>,
    #[serde(rename = "wall_s", default)]
    pub wall_s: f64,
    #[serde(default)]
    pub error: Option<String>,
    #[serde(default)]
    pub traceback: Option<String>,
}

/// Read and validate `outcome.json`. A `status == "error"` document is turned
/// into an `Err` carrying the Python message and traceback.
pub(crate) fn parse_uma_outcome(path: &Path) -> Result<UmaOutcomeJson> {
    let text = fs::read_to_string(path)
        .with_context(|| format!("failed to read uma-predict outcome {}", path.display()))?;
    let parsed: UmaOutcomeJson = serde_json::from_str(&text)
        .with_context(|| format!("failed to parse uma-predict outcome {}", path.display()))?;
    if parsed.status != "ok" {
        let trace = parsed
            .traceback
            .as_deref()
            .map(|t| format!("\n{t}"))
            .unwrap_or_default();
        if parsed.status == "error" {
            bail!(
                "uma-predict reported an error: {}{}",
                parsed.error.as_deref().unwrap_or("unknown error"),
                trace
            );
        }
        bail!(
            "uma-predict wrote an unexpected status {:?} (expected \"ok\" or \"error\")",
            parsed.status
        );
    }
    Ok(parsed)
}

/// Read the relaxed structure `uma-predict` wrote (CIF or xyz), grafting the
/// original chemistry (elements, charges, bonds, biopolymer metadata, title)
/// back on so the engine round-trip preserves it. Mirrors the GROMACS engine's
/// `graft_topology`, reimplemented here rather than reaching into that module.
pub(crate) fn load_relaxed_structure(path: &Path, original: &Structure) -> Result<Structure> {
    let text = fs::read_to_string(path).with_context(|| {
        format!(
            "failed to read uma-predict relaxed structure {}",
            path.display()
        )
    })?;
    let format = path
        .extension()
        .and_then(|ext| ext.to_str())
        .and_then(StructureFormat::from_extension)
        .unwrap_or(StructureFormat::Cif);
    let mut updated = parse_structure(format, &text)
        .with_context(|| format!("failed to parse relaxed structure {}", path.display()))?;
    graft_uma_topology(&mut updated, original);
    Ok(updated)
}

// Kept behaviorally in sync with `engines::gromacs::output::graft_topology`; if
// one gains residue/secondary-structure handling, update the other.
fn graft_uma_topology(updated: &mut Structure, original: &Structure) {
    if updated.atoms.len() == original.atoms.len() {
        for (new_atom, old_atom) in updated.atoms.iter_mut().zip(original.atoms.iter()) {
            new_atom.element = old_atom.element.clone();
            new_atom.charge = old_atom.charge;
        }
        updated.bonds = original.bonds.clone();
        updated.biopolymer = original.biopolymer.clone();
    }
    if !original.title.trim().is_empty() {
        updated.title = original.title.clone();
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use nalgebra::Point3;

    use super::*;
    use crate::domain::{Atom, Bond, BondType, Structure};

    fn write_tmp(name: &str, content: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(name);
        let mut file = std::fs::File::create(&path).expect("create tmp");
        file.write_all(content.as_bytes()).expect("write tmp");
        path
    }

    #[test]
    fn parses_an_ok_energy_outcome() {
        let path = write_tmp(
            "uma_outcome_ok.json",
            r#"{"status":"ok","energy_eV":-12.5,"forces_eV_per_A":[[0.0,0.0,0.1]],"converged":true,"wall_s":1.2,"device":"cuda"}"#,
        );
        let parsed = parse_uma_outcome(&path).expect("ok outcome parses");
        assert!((parsed.energy_ev + 12.5).abs() < 1e-9);
        assert!(parsed.converged);
        assert_eq!(parsed.forces.expect("forces").len(), 1);
        assert_eq!(parsed.device.as_deref(), Some("cuda"));
    }

    #[test]
    fn an_error_outcome_becomes_err() {
        let path = write_tmp(
            "uma_outcome_err.json",
            r#"{"status":"error","error":"boom","traceback":"trace"}"#,
        );
        let err = parse_uma_outcome(&path).expect_err("error outcome should fail");
        assert!(err.to_string().contains("boom"));
    }

    #[test]
    fn graft_restores_chemistry_when_atom_counts_match() {
        let original = Structure::with_bonds(
            "ethane",
            vec![
                Atom {
                    element: "C".to_string(),
                    position: Point3::new(0.0, 0.0, 0.0),
                    charge: -0.1,
                },
                Atom {
                    element: "C".to_string(),
                    position: Point3::new(1.5, 0.0, 0.0),
                    charge: -0.1,
                },
            ],
            vec![Bond::with_type(0, 1, BondType::Single)],
        );
        let mut relaxed = Structure::new(
            "relaxed",
            vec![
                Atom {
                    element: "X".to_string(),
                    position: Point3::new(0.0, 0.0, 0.0),
                    charge: 0.0,
                },
                Atom {
                    element: "X".to_string(),
                    position: Point3::new(1.52, 0.0, 0.0),
                    charge: 0.0,
                },
            ],
        );
        graft_uma_topology(&mut relaxed, &original);
        assert_eq!(relaxed.atoms[0].element, "C");
        assert_eq!(relaxed.bonds.len(), 1);
        assert_eq!(relaxed.title, "ethane");
    }
}
