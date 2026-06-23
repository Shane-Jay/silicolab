//! Writing a [`Structure`] to disk for the `uma-predict` subprocess.
//!
//! UMA reads the structure back through ASE, so periodic systems must be written
//! as CIF (xyz drops the unit cell); molecules use xyz. This mirrors the format
//! choice [`preferred_save_format`] already encodes (`cell.is_some() → Cif`).

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};

use crate::domain::Structure;
use crate::io::{
    structure_codec::serialize_structure, structure_format::StructureFormat,
    structure_paths::preferred_save_format,
};

/// Pick the on-disk format for a UMA input: CIF for periodic cells (preserves the
/// lattice), xyz for molecules. Always one of those two.
pub(crate) fn uma_input_format(structure: &Structure) -> StructureFormat {
    match preferred_save_format(structure, None) {
        StructureFormat::Cif => StructureFormat::Cif,
        _ => StructureFormat::Xyz,
    }
}

/// Serialize `structure` into `dir` and return the written path.
pub(crate) fn write_uma_input(structure: &Structure, dir: &Path) -> Result<PathBuf> {
    let format = uma_input_format(structure);
    let path = dir.join(format!("input.{}", format.extension()));
    let text = serialize_structure(format, structure)
        .context("failed to serialize structure for uma-predict")?;
    fs::write(&path, text).with_context(|| format!("failed to write {}", path.display()))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use nalgebra::Point3;

    use super::*;
    use crate::domain::{Atom, Structure, UnitCell};

    fn carbon() -> Atom {
        Atom {
            element: "C".to_string(),
            position: Point3::new(0.0, 0.0, 0.0),
            charge: 0.0,
        }
    }

    #[test]
    fn molecule_is_written_as_xyz() {
        let structure = Structure::new("molecule", vec![carbon()]);
        assert_eq!(uma_input_format(&structure), StructureFormat::Xyz);
    }

    #[test]
    fn periodic_cell_is_written_as_cif() {
        let structure = Structure::with_cell(
            "crystal",
            vec![carbon()],
            UnitCell::from_parameters(10.0, 10.0, 10.0, 90.0, 90.0, 90.0),
        );
        assert_eq!(uma_input_format(&structure), StructureFormat::Cif);
    }
}
