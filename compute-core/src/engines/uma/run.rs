//! Running the external `uma-predict` subprocess for one UMA request.
//!
//! Mirrors the GROMACS engine's external-tool flow: write the input structure,
//! build an argv, and spawn the tool through [`process::spawn_with_cancel`] so it
//! inherits cooperative cancellation (no orphaned GPU processes), streamed logs,
//! the `command_prefix`/WSL launch model, and a wall-clock timeout. Then parse
//! the JSON outcome. `uma-predict` itself runs the PyTorch model.

use std::{
    fmt::Write as _,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    time::Duration,
};

use anyhow::{Context, Result, anyhow, bail};

use crate::engines::process;
use crate::engines::registry::EngineLaunch;

use super::input::{uma_input_format, write_uma_input};
use super::output::{UmaOutcomeJson, load_relaxed_structure, parse_uma_outcome};
use super::types::{UmaKind, UmaOutcome, UmaRequest, UmaTask};

/// Per-job wall-clock cap. Generous: covers a multi-second cold model load plus a
/// long relaxation on a large system.
const UMA_TIMEOUT: Duration = Duration::from_secs(1800);

/// A scratch directory removed when the job ends — on success, on any `?`/`bail!`,
/// and on cancel — via its `Drop`. Mirrors the cleanup the wire subprocess
/// executor performs for its run dir, so batch UMA jobs don't leak `input.*` /
/// `outcome.json` / `relaxed.*` under the temp dir.
struct WorkDir(PathBuf);

impl WorkDir {
    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run one UMA calculation via the external `uma-predict` tool described by
/// `launch`. `report` receives coarse stage strings. `cancel` is honored before
/// the spawn and, in-flight, by [`process::spawn_with_cancel`]'s cancel thread.
pub fn run_uma(
    request: UmaRequest,
    launch: &EngineLaunch,
    cancel: Arc<AtomicBool>,
    mut report: impl FnMut(&str),
) -> Result<UmaOutcome> {
    if request.structure.atoms.is_empty() {
        bail!("the structure has no atoms to compute");
    }
    let checkpoint = request.checkpoint.clone().ok_or_else(|| {
        anyhow!(
            "no UMA checkpoint configured; set the model path in the UMA panel or engine settings"
        )
    })?;
    if cancel.load(Ordering::Relaxed) {
        bail!("cancelled before uma-predict started");
    }

    let work_dir = WorkDir(unique_work_dir());
    let dir = work_dir.path();
    std::fs::create_dir_all(dir)
        .with_context(|| format!("failed to create working directory {}", dir.display()))?;

    report("writing structure");
    let input_path = write_uma_input(&request.structure, dir)?;
    let outcome_path = dir.join("outcome.json");
    let relaxed_path = dir.join(format!(
        "relaxed.{}",
        uma_input_format(&request.structure).extension()
    ));

    let args = build_args(
        &request,
        &checkpoint,
        &input_path,
        &outcome_path,
        &relaxed_path,
    );

    if cancel.load(Ordering::Relaxed) {
        bail!("cancelled before uma-predict started");
    }
    report(match request.kind {
        UmaKind::SinglePoint => "running uma single point",
        UmaKind::Relax => "running uma relaxation",
    });

    let config = launch.to_process_config(dir, args, Some(UMA_TIMEOUT));
    let handle = process::spawn_with_cancel(config, Arc::clone(&cancel))?;
    let result = handle.join()?;

    if result.cancelled {
        bail!("uma-predict was cancelled");
    }
    if result.timed_out {
        bail!("uma-predict timed out after {} s", UMA_TIMEOUT.as_secs());
    }

    report("parsing results");
    // `uma-predict` writes an error outcome.json *and* exits non-zero, so prefer
    // the JSON message; fall back to stderr if the file is missing/unreadable.
    let parsed = parse_uma_outcome(&outcome_path).map_err(|e| {
        if result.success() {
            e
        } else {
            anyhow!(
                "{e}\numa-predict exited with code {}\nstderr:\n{}",
                result.exit_code,
                result.stderr
            )
        }
    })?;

    let optimized_structure = match request.kind {
        UmaKind::Relax => {
            let path = parsed
                .relaxed_path
                .as_deref()
                .map(PathBuf::from)
                .unwrap_or_else(|| relaxed_path.clone());
            // A "status: ok" outcome that nonetheless lacks the relaxed file is a
            // tool-contract break; surface the root cause instead of a bare read
            // error. (GROMACS likewise never assumes its output file exists.)
            if !path.exists() {
                bail!(
                    "uma-predict reported success but did not write the relaxed \
                     structure at {} (converged = {})",
                    path.display(),
                    parsed.converged
                );
            }
            Some(load_relaxed_structure(&path, &request.structure)?)
        }
        UmaKind::SinglePoint => None,
    };

    let summary = format_summary(&request, &parsed);
    Ok(UmaOutcome {
        energy_ev: parsed.energy_ev,
        forces_ev_per_angstrom: parsed.forces,
        // A single point is trivially converged; only a relaxation can fail to.
        // Don't depend on the tool emitting `converged` for energy runs.
        converged: match request.kind {
            UmaKind::SinglePoint => true,
            UmaKind::Relax => parsed.converged,
        },
        optimized_structure,
        summary,
    })
}

/// Build the `uma-predict once ...` argv from a request.
fn build_args(
    request: &UmaRequest,
    checkpoint: &str,
    input_path: &Path,
    outcome_path: &Path,
    relaxed_path: &Path,
) -> Vec<String> {
    let task = match request.kind {
        UmaKind::SinglePoint => "energy",
        UmaKind::Relax => "relax",
    };
    let mut args = vec![
        "once".to_string(),
        "--in".to_string(),
        input_path.display().to_string(),
        "--out".to_string(),
        outcome_path.display().to_string(),
        "--task".to_string(),
        task.to_string(),
        "--uma-task".to_string(),
        request.task.as_str().to_string(),
        "--checkpoint".to_string(),
        checkpoint.to_string(),
    ];
    if request.kind == UmaKind::Relax {
        args.push("--fmax".to_string());
        args.push(request.fmax.to_string());
        args.push("--steps".to_string());
        args.push(request.max_steps.to_string());
        args.push("--relaxed".to_string());
        args.push(relaxed_path.display().to_string());
    }
    // charge/spin are only consumed by the omol head.
    if request.task == UmaTask::Omol {
        args.push("--charge".to_string());
        args.push(request.charge.to_string());
        args.push("--spin".to_string());
        args.push(request.multiplicity.to_string());
    }
    args
}

fn format_summary(request: &UmaRequest, parsed: &UmaOutcomeJson) -> String {
    let mut summary = String::new();
    let _ = writeln!(
        summary,
        "UMA {} ({} head)",
        request.kind.label(),
        request.task.as_str()
    );
    let _ = writeln!(summary, "Energy: {:.6} eV", parsed.energy_ev);
    if let Some(fmax) = parsed.fmax_final {
        let _ = writeln!(
            summary,
            "Max force: {:.4} eV/Å ({})",
            fmax,
            if parsed.converged {
                "converged"
            } else {
                "not converged"
            }
        );
    }
    if let Some(steps) = parsed.nsteps {
        let _ = writeln!(summary, "Relaxation steps: {steps}");
    }
    if let Some(device) = &parsed.device {
        let _ = writeln!(summary, "Device: {device}");
    }
    let _ = writeln!(summary, "Wall time: {:.2} s", parsed.wall_s);
    summary
}

/// A unique per-job working directory under the system temp dir. Uses the process
/// id plus a monotonic counter so concurrent jobs never collide.
fn unique_work_dir() -> PathBuf {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("silicolab-uma-{}-{}", std::process::id(), n))
}
