# Live Remote-GPU Monitor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stream a remote host's live GPU stats (utilization / VRAM / temperature / power) into the GUI by polling `nvidia-smi` over SSH every 2 s, rendered as a per-GPU sparkline + numbers under the `Hardware ▸ Remote host` panel, started/stopped by an explicit toggle button.

**Architecture:** Mirror the two existing mechanisms — the local live sampler (`spawn_metrics_sampler`, mpsc channel, `poll_metrics` drain, `request_repaint_after`) and the one-shot remote probe (`spawn_remote_hardware_fetch` + `run_probe_command` + a pure parser). A new recurring sampler thread SSH-runs a `nvidia-smi` query each tick, parses it with a pure function, and sends `Result<Vec<RemoteGpuStat>, String>` back; the dispatcher drains it into per-GPU ring buffers; the panel renders them with the existing `utilization_chart` sparkline widget.

**Tech Stack:** Rust 2024, eframe/egui 0.34, `std::thread` + `std::sync::mpsc`, existing `engines::remote` SSH transport. No new dependencies.

## Global Constraints

- Rust edition 2024 (toolchain ≥ 1.85; dev box has 1.96).
- No new crate dependencies.
- All SSH/blocking work runs off the UI thread (the `engines::remote::run_probe_command` call blocks).
- Refresh interval: 2 s. Sparkline history cap: reuse `MONITOR_HISTORY_LEN = 120`.
- Reuse existing widgets/helpers — do not duplicate: `crate::frontend::ui::gauge::utilization_chart`, `push_capped` (in `state/app.rs`).
- Privacy: no real host IPs/hostnames/usernames in committed code or tests. Test fixtures use synthetic `nvidia-smi` output. Scrub the diff before committing. See memory `never-commit-personal-data`.
- Graceful degradation: a missing `nvidia-smi` (non-NVIDIA host) yields an empty GPU list, never an error; SSH failures surface as a retryable `last_error`, not a crash; the sampler thread never panics.
- Reference spec: `docs/superpowers/specs/2026-06-21-remote-gpu-live-monitor-design.md`.

---

### Task 1: Pure GPU-stats parser + probe script

**Files:**
- Modify: `src/engines/remote/hardware.rs` (append script const, struct, parser, helper; add tests in the existing `#[cfg(test)] mod tests`)

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `pub const GPU_STATS_SCRIPT: &str`
  - `pub struct RemoteGpuStat { pub index: u32, pub name: String, pub util_pct: Option<f32>, pub vram_used_mib: Option<u64>, pub vram_total_mib: Option<u64>, pub temp_c: Option<u32>, pub power_w: Option<f32> }` (derives `Debug, Clone, PartialEq`)
  - `pub fn parse_remote_gpu_stats(stdout: &str) -> Vec<RemoteGpuStat>`

- [ ] **Step 1: Write the failing tests**

Add to the `#[cfg(test)] mod tests` block at the bottom of `src/engines/remote/hardware.rs`:

```rust
#[test]
fn parses_single_gpu_stats() {
    let out = "0, NVIDIA GeForce RTX 3070 Ti, 23, 436, 8192, 50, 17.66\n";
    let gpus = parse_remote_gpu_stats(out);
    assert_eq!(gpus.len(), 1);
    let g = &gpus[0];
    assert_eq!(g.index, 0);
    assert_eq!(g.name, "NVIDIA GeForce RTX 3070 Ti");
    assert_eq!(g.util_pct, Some(23.0));
    assert_eq!(g.vram_used_mib, Some(436));
    assert_eq!(g.vram_total_mib, Some(8192));
    assert_eq!(g.temp_c, Some(50));
    assert_eq!(g.power_w, Some(17.66));
}

#[test]
fn parses_multi_gpu_and_na_fields() {
    let out = "0, GPU A, 10, 100, 8192, 40, 15.0\n\
               1, GPU B, [N/A], [N/A], 16384, [N/A], [N/A]\n";
    let gpus = parse_remote_gpu_stats(out);
    assert_eq!(gpus.len(), 2);
    assert_eq!(gpus[1].index, 1);
    assert_eq!(gpus[1].name, "GPU B");
    assert_eq!(gpus[1].util_pct, None);
    assert_eq!(gpus[1].vram_used_mib, None);
    assert_eq!(gpus[1].vram_total_mib, Some(16384));
    assert_eq!(gpus[1].temp_c, None);
    assert_eq!(gpus[1].power_w, None);
}

#[test]
fn empty_or_no_nvidia_smi_yields_no_gpus() {
    assert!(parse_remote_gpu_stats("").is_empty());
    assert!(parse_remote_gpu_stats("\n  \n").is_empty());
}

#[test]
fn skips_rows_with_unparseable_index() {
    let out = "some warning line\n0, GPU A, 5, 100, 8192, 30, 10.0\n";
    let gpus = parse_remote_gpu_stats(out);
    assert_eq!(gpus.len(), 1);
    assert_eq!(gpus[0].index, 0);
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p silicolab --lib engines::remote::hardware -- parses_single_gpu_stats parses_multi_gpu_and_na_fields empty_or_no_nvidia_smi_yields_no_gpus skips_rows_with_unparseable_index`
Expected: FAIL — `cannot find function parse_remote_gpu_stats`.

- [ ] **Step 3: Write the script, struct, parser, helper**

Append to `src/engines/remote/hardware.rs` (above the `#[cfg(test)]` block):

```rust
/// Dynamic per-GPU stats for the live remote monitor. `nounits` → bare numbers;
/// `[N/A]` → `None`. The trailing `; true` makes a missing `nvidia-smi` an empty
/// result rather than a non-zero exit (which `run_probe_command` treats as a
/// transport error).
pub const GPU_STATS_SCRIPT: &str =
    "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,\
     temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null; true";

/// One remote GPU's live reading (parsed from one `GPU_STATS_SCRIPT` row).
#[derive(Debug, Clone, PartialEq)]
pub struct RemoteGpuStat {
    pub index: u32,
    pub name: String,
    pub util_pct: Option<f32>,
    pub vram_used_mib: Option<u64>,
    pub vram_total_mib: Option<u64>,
    pub temp_c: Option<u32>,
    pub power_w: Option<f32>,
}

/// Parse the CSV output of [`GPU_STATS_SCRIPT`] (one GPU per line). Tolerant: a row
/// without a parseable leading index is skipped (banner/warning lines); each field
/// is parsed independently with `[N/A]`/empty → `None`.
pub fn parse_remote_gpu_stats(stdout: &str) -> Vec<RemoteGpuStat> {
    stdout
        .lines()
        .filter_map(|line| {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            if fields.len() < 7 {
                return None;
            }
            let index = fields[0].parse::<u32>().ok()?;
            Some(RemoteGpuStat {
                index,
                name: fields[1].to_string(),
                util_pct: parse_gpu_field(fields[2]),
                vram_used_mib: parse_gpu_field(fields[3]),
                vram_total_mib: parse_gpu_field(fields[4]),
                temp_c: parse_gpu_field(fields[5]),
                power_w: parse_gpu_field(fields[6]),
            })
        })
        .collect()
}

/// Parse one `nounits` field; `[N/A]`/`N/A`/empty → `None`.
fn parse_gpu_field<T: std::str::FromStr>(field: &str) -> Option<T> {
    let f = field.trim();
    if f.is_empty() || f.eq_ignore_ascii_case("[n/a]") || f.eq_ignore_ascii_case("n/a") {
        return None;
    }
    f.parse::<T>().ok()
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p silicolab --lib engines::remote::hardware`
Expected: PASS (existing `parse_remote_hardware` tests + the 4 new ones).

- [ ] **Step 5: Commit**

```bash
git add src/engines/remote/hardware.rs
git commit -m "feat(remote): pure parser for live nvidia-smi GPU stats"
```

---

### Task 2: Recurring remote-GPU sampler thread

**Files:**
- Modify: `src/frontend/jobs.rs` (add struct + spawn fn near `spawn_remote_hardware_fetch` ~line 246; add `JobManager` field ~line 566)

**Interfaces:**
- Consumes: `engines::remote::hardware::{GPU_STATS_SCRIPT, RemoteGpuStat, parse_remote_gpu_stats}` (Task 1); `engines::remote::{RemoteTarget, run_probe_command}`.
- Produces:
  - `pub struct RunningRemoteGpuMonitor { pub host_id: String, pub receiver: Receiver<Result<Vec<RemoteGpuStat>, String>>, pub(crate) stop: Arc<AtomicBool> }`
  - `impl RunningRemoteGpuMonitor { pub fn stop(&self) }`
  - `pub fn spawn_remote_gpu_monitor(host: RemoteHost, interval: Duration) -> RunningRemoteGpuMonitor`
  - `JobManager::remote_gpu_monitor: Option<RunningRemoteGpuMonitor>`

> Note: `jobs.rs` already imports `Arc` and `AtomicBool` (used by `RunningAgentTurn`). Use fully-qualified `std::sync::atomic::Ordering::Relaxed` to avoid touching imports.

- [ ] **Step 1: Add the struct, impl, and spawn function**

Insert after `spawn_remote_hardware_fetch` (after line 246) in `src/frontend/jobs.rs`:

```rust
/// Handle to a live remote-GPU sampler. `stop()` ends the loop within ~250 ms;
/// dropping the handle also ends it (the next `send` fails once the receiver is
/// gone). `stop` is `pub(crate)` so dispatcher tests can build a handle.
pub struct RunningRemoteGpuMonitor {
    pub host_id: String,
    pub receiver: Receiver<Result<Vec<crate::engines::remote::hardware::RemoteGpuStat>, String>>,
    pub(crate) stop: Arc<AtomicBool>,
}

impl RunningRemoteGpuMonitor {
    /// Signal the sampler thread to stop before its next poll.
    pub fn stop(&self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Spawn a recurring remote-GPU sampler: every `interval`, SSH-run the nvidia-smi
/// stats query and parse it, sending each `Result` back. The first sample fires
/// immediately. The loop exits when `stop` is set or the receiver is dropped.
pub fn spawn_remote_gpu_monitor(
    host: crate::backend::config::RemoteHost,
    interval: std::time::Duration,
) -> RunningRemoteGpuMonitor {
    use crate::engines::remote::{self, hardware};
    use std::time::Duration;
    let (sender, receiver) = std::sync::mpsc::channel();
    let host_id = host.id.clone();
    let stop = Arc::new(AtomicBool::new(false));
    let thread_stop = stop.clone();
    std::thread::spawn(move || {
        let target = remote::RemoteTarget::for_run(&host, "gpu-monitor");
        loop {
            let msg = match remote::run_probe_command(
                &target,
                hardware::GPU_STATS_SCRIPT,
                Duration::from_secs(15),
            ) {
                Ok(stdout) => Ok(hardware::parse_remote_gpu_stats(&stdout)),
                Err(error) => Err(error.to_string()),
            };
            if sender.send(msg).is_err() {
                break; // receiver dropped (toggled off / app closing)
            }
            // Cancel-responsive sleep so stop() takes effect within ~250 ms.
            let mut slept = Duration::ZERO;
            while slept < interval {
                if thread_stop.load(std::sync::atomic::Ordering::Relaxed) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(250));
                slept += Duration::from_millis(250);
            }
        }
    });
    RunningRemoteGpuMonitor {
        host_id,
        receiver,
        stop,
    }
}
```

- [ ] **Step 2: Add the `JobManager` field**

In `src/frontend/jobs.rs`, inside `pub struct JobManager` (after the `metrics` field, ~line 566):

```rust
    /// Live remote-GPU sampler (Settings ▸ Hardware ▸ Remote host ▸ Live GPU).
    /// Dropping or `stop()`-ing this handle ends the background SSH polling.
    pub remote_gpu_monitor: Option<RunningRemoteGpuMonitor>,
```

- [ ] **Step 3: Verify it compiles**

Run: `cargo check -p silicolab`
Expected: PASS (no warnings about the new field; `JobManager` derives `Default`, so `Option` defaults to `None`).

- [ ] **Step 4: Commit**

```bash
git add src/frontend/jobs.rs
git commit -m "feat(remote): recurring SSH sampler thread for live GPU stats"
```

---

### Task 3: Live state + per-GPU history (`RemoteGpuLive`)

**Files:**
- Modify: `src/frontend/state/app.rs` (add structs near `MonitorHistory` ~line 82; add `SettingsState` field ~line 57; add a test)

**Interfaces:**
- Consumes: `engines::remote::hardware::RemoteGpuStat` (Task 1); `push_capped` (private, same file, line 102).
- Produces:
  - `pub struct RemoteGpuLive { pub host_id: String, pub gpus: Vec<RemoteGpuView>, pub last_error: Option<String> }` (`Default, Clone`)
  - `pub struct RemoteGpuView { pub index: u32, pub name: String, pub latest: RemoteGpuStat, pub util_history: VecDeque<Option<f32>> }` (`Clone`)
  - `impl RemoteGpuLive { pub fn apply(&mut self, stats: Vec<RemoteGpuStat>) }`
  - `SettingsState::remote_gpu_live: Option<RemoteGpuLive>`

> These types live in `state/app.rs`, which is re-exported as `crate::frontend::state::*` (the existing `RemoteHostStatus` is referenced that way). After this task `crate::frontend::state::RemoteGpuLive` must resolve.

- [ ] **Step 1: Write the failing test**

Add to the `#[cfg(test)] mod tests` block in `src/frontend/state/app.rs` (create the block at the file end if none exists):

```rust
#[test]
fn remote_gpu_live_apply_tracks_latest_and_history() {
    use crate::engines::remote::hardware::RemoteGpuStat;
    let mut live = RemoteGpuLive::default();
    live.apply(vec![RemoteGpuStat {
        index: 0, name: "GPU A".into(), util_pct: Some(10.0),
        vram_used_mib: Some(100), vram_total_mib: Some(8192),
        temp_c: Some(40), power_w: Some(15.0),
    }]);
    live.apply(vec![RemoteGpuStat {
        index: 0, name: "GPU A".into(), util_pct: Some(80.0),
        vram_used_mib: Some(200), vram_total_mib: Some(8192),
        temp_c: Some(55), power_w: Some(120.0),
    }]);
    assert_eq!(live.gpus.len(), 1);
    assert_eq!(live.gpus[0].latest.util_pct, Some(80.0));
    assert_eq!(live.gpus[0].util_history.len(), 2);
    assert_eq!(live.gpus[0].util_history.back().copied(), Some(Some(80.0)));
    assert!(live.last_error.is_none());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p silicolab --lib remote_gpu_live_apply_tracks_latest_and_history`
Expected: FAIL — `cannot find type RemoteGpuLive`.

- [ ] **Step 3: Add the structs + `apply`**

Insert after the `MonitorHistory` impl / `push_capped` fn (after line 107) in `src/frontend/state/app.rs`:

```rust
/// Live remote-GPU monitoring data for the one host currently being watched.
#[derive(Default, Clone)]
pub struct RemoteGpuLive {
    pub host_id: String,
    pub gpus: Vec<RemoteGpuView>,
    /// Last transport error, kept while the sampler retries; cleared on a good sample.
    pub last_error: Option<String>,
}

/// One remote GPU's latest reading plus its utilization sparkline history.
#[derive(Clone)]
pub struct RemoteGpuView {
    pub index: u32,
    pub name: String,
    pub latest: crate::engines::remote::hardware::RemoteGpuStat,
    pub util_history: std::collections::VecDeque<Option<f32>>,
}

impl RemoteGpuLive {
    /// Apply one fresh batch of per-GPU stats: update each GPU's latest reading and
    /// push its utilization onto the (capped) sparkline history, creating a view for
    /// a newly-seen GPU and dropping views for GPUs no longer reported.
    pub fn apply(&mut self, stats: Vec<crate::engines::remote::hardware::RemoteGpuStat>) {
        self.gpus.retain(|v| stats.iter().any(|s| s.index == v.index));
        for stat in stats {
            match self.gpus.iter_mut().find(|v| v.index == stat.index) {
                Some(view) => {
                    push_capped(&mut view.util_history, stat.util_pct);
                    view.name = stat.name.clone();
                    view.latest = stat;
                }
                None => {
                    let mut util_history = std::collections::VecDeque::new();
                    push_capped(&mut util_history, stat.util_pct);
                    self.gpus.push(RemoteGpuView {
                        index: stat.index,
                        name: stat.name.clone(),
                        latest: stat,
                        util_history,
                    });
                }
            }
        }
        self.gpus.sort_by_key(|v| v.index);
        self.last_error = None;
    }
}
```

- [ ] **Step 4: Add the `SettingsState` field**

In `src/frontend/state/app.rs`, inside `SettingsState` (after `remote_hardware_host`, line 57):

```rust
    /// Live remote-GPU monitoring data for the host currently being watched
    /// (Hardware ▸ Remote host ▸ Live GPU). `None` when no monitor is running.
    pub remote_gpu_live: Option<RemoteGpuLive>,
```

> `SettingsState` must still derive/construct `Default` — `Option` defaults to `None`, so no constructor change is needed. If `SettingsState` has a manual `Default`/constructor, add `remote_gpu_live: None` there.

- [ ] **Step 5: Run test to verify it passes**

Run: `cargo test -p silicolab --lib remote_gpu_live_apply_tracks_latest_and_history`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/frontend/state/app.rs
git commit -m "feat(remote): live GPU state with per-card sparkline history"
```

---

### Task 4: Toggle action + dispatch + handler

**Files:**
- Modify: `src/frontend/actions.rs` (add variant near `FetchRemoteHardware`, line 238)
- Modify: `src/frontend/dispatcher/mod.rs` (add match arm near line 290)
- Modify: `src/frontend/dispatcher/simulation.rs` (add handler after `fetch_remote_hardware`, line 555)

**Interfaces:**
- Consumes: `jobs::spawn_remote_gpu_monitor` (Task 2), `state::RemoteGpuLive` (Task 3), `engines::remote::ensure_ssh_available`.
- Produces: `AppAction::ToggleRemoteGpuMonitor(String)`; `simulation::toggle_remote_gpu_monitor(state, id)`.

- [ ] **Step 1: Add the action variant**

In `src/frontend/actions.rs`, after `FetchRemoteHardware(String),` (line 238):

```rust
    /// Toggle the live remote-GPU monitor for the host with this id: start it (or
    /// switch from another host) if off, stop it if already monitoring this host.
    ToggleRemoteGpuMonitor(String),
```

- [ ] **Step 2: Add the dispatch arm**

In `src/frontend/dispatcher/mod.rs`, after the `FetchRemoteHardware` arm (line 290):

```rust
        AppAction::ToggleRemoteGpuMonitor(id) => toggle_remote_gpu_monitor(state, id),
```

> `fetch_remote_hardware` resolves unqualified here, so `toggle_remote_gpu_monitor` (added to the same `simulation` module in Step 3) resolves through the same import. If the build reports it unresolved, add it to the `use super::simulation::...` list in `mod.rs`.

- [ ] **Step 3: Add the handler**

In `src/frontend/dispatcher/simulation.rs`, after `fetch_remote_hardware` (after line 555):

```rust
/// Toggle the live remote-GPU sampler for `id`. At most one monitor runs at a time:
/// starting one stops any existing; clicking the already-monitored host stops it.
pub(crate) fn toggle_remote_gpu_monitor(state: &mut AppState, id: String) {
    // Already monitoring this host -> stop.
    if state
        .jobs
        .remote_gpu_monitor
        .as_ref()
        .is_some_and(|m| m.host_id == id)
    {
        if let Some(monitor) = state.jobs.remote_gpu_monitor.take() {
            monitor.stop();
        }
        state.ui.settings.remote_gpu_live = None;
        state.set_message("Stopped remote GPU monitor".to_string());
        return;
    }
    // Otherwise (re)start: stop any other monitor first.
    if let Some(monitor) = state.jobs.remote_gpu_monitor.take() {
        monitor.stop();
    }
    if let Err(error) = crate::engines::remote::ensure_ssh_available() {
        state.set_message(error.to_string());
        return;
    }
    let Some(host) = state.config.remote_hosts.get(&id).cloned() else {
        return;
    };
    state.ui.settings.remote_gpu_live = Some(crate::frontend::state::RemoteGpuLive {
        host_id: id.clone(),
        gpus: Vec::new(),
        last_error: None,
    });
    state.jobs.remote_gpu_monitor = Some(crate::frontend::jobs::spawn_remote_gpu_monitor(
        host,
        std::time::Duration::from_secs(2),
    ));
    state.set_message("Monitoring remote GPU…".to_string());
}
```

- [ ] **Step 4: Verify it compiles**

Run: `cargo check -p silicolab`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/frontend/actions.rs src/frontend/dispatcher/mod.rs src/frontend/dispatcher/simulation.rs
git commit -m "feat(remote): toggle action + handler for the live GPU monitor"
```

---

### Task 5: Drain samples each frame (`poll_remote_gpu_monitor`)

**Files:**
- Modify: `src/frontend/dispatcher/jobs.rs` (add poller after `poll_remote_hardware`, line 138; wire into `poll_jobs` after line 156; add a test in the existing `#[cfg(test)] mod tests`, line 787)

**Interfaces:**
- Consumes: `state.jobs.remote_gpu_monitor` (Task 2), `RemoteGpuLive::apply` (Task 3).
- Produces: `poll_remote_gpu_monitor(state, ctx)`; called from `poll_jobs`.

- [ ] **Step 1: Write the failing test**

Add to the `#[cfg(test)] mod tests` block in `src/frontend/dispatcher/jobs.rs` (after the existing `poll_metrics_drains_latest_into_state`):

```rust
#[test]
fn poll_remote_gpu_monitor_drains_sample_into_state() {
    use crate::engines::remote::hardware::RemoteGpuStat;
    use crate::frontend::jobs::RunningRemoteGpuMonitor;
    use crate::frontend::state::RemoteGpuLive;

    let mut state = AppState::scratch(Default::default(), Vec::new());
    state.ui.settings.remote_gpu_live = Some(RemoteGpuLive {
        host_id: "h".into(),
        gpus: Vec::new(),
        last_error: None,
    });
    let (tx, rx) = std::sync::mpsc::channel();
    tx.send(Ok(vec![RemoteGpuStat {
        index: 0, name: "GPU A".into(), util_pct: Some(33.0),
        vram_used_mib: Some(512), vram_total_mib: Some(8192),
        temp_c: Some(45), power_w: Some(60.0),
    }]))
    .unwrap();
    state.jobs.remote_gpu_monitor = Some(RunningRemoteGpuMonitor {
        host_id: "h".into(),
        receiver: rx,
        stop: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
    });

    let ctx = egui::Context::default();
    poll_remote_gpu_monitor(&mut state, &ctx);

    let live = state.ui.settings.remote_gpu_live.as_ref().unwrap();
    assert_eq!(live.gpus.len(), 1);
    assert_eq!(live.gpus[0].latest.util_pct, Some(33.0));
    assert_eq!(live.gpus[0].util_history.back().copied(), Some(Some(33.0)));
    assert!(live.last_error.is_none());
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p silicolab --lib poll_remote_gpu_monitor_drains_sample_into_state`
Expected: FAIL — `cannot find function poll_remote_gpu_monitor`.

- [ ] **Step 3: Add the poller**

Insert after `poll_remote_hardware` (after line 138) in `src/frontend/dispatcher/jobs.rs`:

```rust
/// Drain live remote-GPU samples into `remote_gpu_live`, then keep frames coming
/// while the monitor runs. The sampler thread polls the host every ~2 s; this just
/// applies whatever has arrived and requests a near-term repaint to render it.
pub(crate) fn poll_remote_gpu_monitor(state: &mut AppState, ctx: &egui::Context) {
    if state.jobs.remote_gpu_monitor.is_none() {
        return;
    }
    let mut disconnected = false;
    while let Some(monitor) = state.jobs.remote_gpu_monitor.as_ref() {
        match monitor.receiver.try_recv() {
            Ok(Ok(stats)) => {
                if let Some(live) = state.ui.settings.remote_gpu_live.as_mut() {
                    live.apply(stats);
                }
            }
            Ok(Err(error)) => {
                if let Some(live) = state.ui.settings.remote_gpu_live.as_mut() {
                    live.last_error = Some(error);
                }
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => break,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                disconnected = true;
                break;
            }
        }
    }
    if disconnected {
        state.jobs.remote_gpu_monitor = None;
        return;
    }
    ctx.request_repaint_after(std::time::Duration::from_millis(500));
}
```

- [ ] **Step 4: Wire it into `poll_jobs`**

In `src/frontend/dispatcher/jobs.rs`, in `poll_jobs`, after `poll_remote_hardware(state, ctx);` (line 156):

```rust
    poll_remote_gpu_monitor(state, ctx);
```

- [ ] **Step 5: Run test to verify it passes**

Run: `cargo test -p silicolab --lib poll_remote_gpu_monitor_drains_sample_into_state`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add src/frontend/dispatcher/jobs.rs
git commit -m "feat(remote): drain live GPU samples into state each frame"
```

---

### Task 6: Panel UI — toggle button + per-GPU sparklines

**Files:**
- Modify: `src/frontend/ui/settings_registry/remote.rs` (append a live section at the end of `render`, after line 98)

**Interfaces:**
- Consumes: `state.ui.settings.remote_gpu_live` (Task 3), `AppAction::ToggleRemoteGpuMonitor` (Task 4), `crate::frontend::ui::gauge::utilization_chart`.
- Produces: UI only (no test).

- [ ] **Step 1: Add the live-monitor UI**

At the end of `render` in `src/frontend/ui/settings_registry/remote.rs` (after the closing of the static-inventory `if let` block, before the function's final `}` at line 99), add:

```rust
    // --- Live GPU monitor (explicit toggle; polls nvidia-smi over SSH ~2 s) ---
    if let Some(id) = state.ui.settings.remote_hardware_host.clone() {
        ui.add_space(8.0);
        ui.separator();

        let monitoring_this = state
            .ui
            .settings
            .remote_gpu_live
            .as_ref()
            .is_some_and(|live| live.host_id == id);
        let button_label = if monitoring_this {
            "Stop GPU monitor"
        } else {
            "Live GPU"
        };
        if ui.button(button_label).clicked() {
            actions.push(AppAction::ToggleRemoteGpuMonitor(id));
        }

        if let Some(live) = state.ui.settings.remote_gpu_live.as_ref() {
            if live.gpus.is_empty() && live.last_error.is_none() {
                ui.label(
                    RichText::new("Waiting for first GPU sample…").color(pal.text_tertiary),
                );
            }
            for view in &live.gpus {
                let value = format!(
                    "{}%",
                    view.latest.util_pct.map(|u| u.round() as i64).unwrap_or(0)
                );
                crate::frontend::ui::gauge::utilization_chart(
                    ui,
                    &view.name,
                    None,
                    &value,
                    &view.util_history,
                    view.latest.util_pct,
                );
                let mut bits: Vec<String> = Vec::new();
                if let (Some(used), Some(total)) =
                    (view.latest.vram_used_mib, view.latest.vram_total_mib)
                {
                    bits.push(format!("VRAM {used} / {total} MiB"));
                }
                if let Some(t) = view.latest.temp_c {
                    bits.push(format!("{t} °C"));
                }
                if let Some(p) = view.latest.power_w {
                    bits.push(format!("{p:.0} W"));
                }
                if !bits.is_empty() {
                    ui.label(RichText::new(bits.join("  ·  ")).color(pal.text_tertiary));
                }
            }
            if let Some(error) = &live.last_error {
                ui.label(
                    RichText::new(format!("Temporarily unreachable, retrying… ({error})"))
                        .color(pal.text_tertiary),
                );
            }
        }
    }
```

> `pal`, `RichText`, `AppAction`, and `state` are already in scope in this function. `utilization_chart` is `pub(crate)` in `crate::frontend::ui::gauge`.

- [ ] **Step 2: Verify it compiles and the suite is green**

Run: `cargo check -p silicolab && cargo test -p silicolab --lib`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add src/frontend/ui/settings_registry/remote.rs
git commit -m "feat(remote): live GPU panel — toggle + per-card sparkline"
```

---

### Task 7: Final verification (fmt/clippy/test + manual integration)

**Files:** none (verification only).

- [ ] **Step 1: Format + lint + test**

Run: `cargo fmt --all && cargo clippy --all-targets -- -D warnings && cargo test -p silicolab`
Expected: clean format, no clippy warnings, all tests pass.

- [ ] **Step 2: Manual integration against a real NVIDIA host**

Build and run the GUI (`cargo run --release`). The reviewer supplies a configured remote host with an NVIDIA GPU. Confirm:
- `Settings ▸ Hardware ▸ Remote host` → select the host → click **Live GPU**.
- A per-GPU sparkline appears and updates ~every 2 s; the % and VRAM/temp/power numbers track `nvidia-smi` on the host (cross-check over SSH).
- Submit a GROMACS job to the host and watch utilization rise on the sparkline.
- Click **Stop GPU monitor**: the section stops updating and no further SSH connections are made (verify with `ss`/`who` or `nvidia-smi` access logs on the host, or simply that CPU on the client settles).
- Switch the selected host while monitoring, click Live GPU on the new one: the old sampler stops and the new one starts (only one runs).
- Quit the app: no leaked thread / hung SSH (the handle drops; the next send fails and the loop exits).
- On a non-NVIDIA host (or one without `nvidia-smi`): the panel shows "Waiting…" then an empty list with no error spam.

- [ ] **Step 3: Scrub + final commit (if any fixups)**

```bash
git grep -nE "<your-host-ip-pattern>" -- 'src/**' 'docs/**'   # expect no matches
git add -A && git commit -m "chore(remote): fmt/clippy fixups for live GPU monitor"   # only if needed
```

---

## Self-Review

**Spec coverage:**
- Toggle start/stop → Task 4 (handler) + Task 6 (button). ✅
- Util sparkline + VRAM/temp/power numbers → Task 6 (reuses `utilization_chart`). ✅
- 2 s interval → Task 4 (`Duration::from_secs(2)`); cap 120 via `push_capped`. ✅
- Multi-GPU parse + per-GPU render → Task 1 (`Vec`), Task 3 (`apply` per index), Task 6 (loop). ✅
- SSH-on-worker-thread → Task 2. ✅
- Error degradation (SSH fail → `last_error`, retry continues) → Task 2 (Err over channel), Task 5 (sets `last_error`), Task 6 (muted line). ✅
- Non-NVIDIA → empty list → Task 1 (`; true`, empty parse), Task 6 ("Waiting…"/empty). ✅
- Teardown (toggle off / host switch / app exit) → Task 4 (`stop()` + take), Task 2 (stop flag + send-fail break). ✅
- Privacy → Global Constraints + Task 7 scrub. ✅

**Placeholder scan:** none — every code step has complete code.

**Type consistency:** `RemoteGpuStat` fields identical across Tasks 1/3/5; `RunningRemoteGpuMonitor { host_id, receiver, stop }` identical in Tasks 2/5; `RemoteGpuLive { host_id, gpus, last_error }` identical in Tasks 3/4/5; `spawn_remote_gpu_monitor(host, Duration)` and `toggle_remote_gpu_monitor(state, id)` signatures consistent.

**Known seam to confirm during impl:** `SettingsState` and `JobManager` both rely on `#[derive(Default)]` / `Option` defaulting to `None`. If either has a hand-written constructor, add the new field there (noted in Tasks 2 & 3).
