//! Composed UMA calculation.
//!
//! A thin workflow-layer wrapper over the [`crate::engines::uma`] engine, giving
//! the frontend an entry point and a progress type while keeping the
//! frontend → workflows → engines layering intact. Mirrors
//! [`crate::workflows::qm`]. The `uma-predict` launch is resolved here (via
//! [`detect_local_uma`]) the same way the GROMACS workflow resolves its launch,
//! so the worker on the node — after its host prelude has activated the Python
//! env — finds `uma-predict` on PATH.

use std::sync::{Arc, atomic::AtomicBool};

use anyhow::Result;

use crate::engines::registry::detect_local_uma;
use crate::engines::uma::{UmaOutcome, UmaRequest, run_uma};

/// A coarse progress update (`"running uma single point"`, …).
pub struct UmaCalculationProgress {
    pub stage: String,
}

/// The completed calculation.
pub struct UmaCalculationResult {
    pub outcome: UmaOutcome,
}

/// Run a UMA calculation, resolving the `uma-predict` launch from PATH.
pub fn run_uma_calculation(
    request: UmaRequest,
    cancel: Arc<AtomicBool>,
    mut progress: impl FnMut(UmaCalculationProgress),
) -> Result<UmaCalculationResult> {
    let launch = detect_local_uma().ok_or_else(|| {
        anyhow::anyhow!(
            "no uma-predict found on PATH; install the uma-predict tool and its \
             Python env, then configure the UMA engine launch"
        )
    })?;
    let mut report = |stage: &str| {
        progress(UmaCalculationProgress {
            stage: stage.to_string(),
        });
    };
    let outcome = run_uma(request, &launch, cancel, &mut report)?;
    Ok(UmaCalculationResult { outcome })
}
