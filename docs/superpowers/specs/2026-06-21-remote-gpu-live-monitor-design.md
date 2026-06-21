# Live remote-GPU monitoring in the GUI — design

**Date:** 2026-06-21
**Status:** Approved (design); pending implementation plan
**Branch (suggested):** `feat/remote-gpu-live-monitor`

## Problem

The remote-host panel (`Hardware ▸ Remote host`) shows only a **static** hardware
snapshot (CPU/RAM/GPU model + total VRAM). The **live** GPU monitor (utilization /
VRAM / temperature, NVML-backed, with sparklines) is **local-only**. Users running
real compute on a remote box (e.g. submitting GROMACS over SSH to a desktop with an
NVIDIA GPU) cannot see how hard the remote GPU is working from inside the GUI — they
must SSH in and run `nvidia-smi` by hand.

Goal: stream live remote GPU stats into the GUI by periodically running `nvidia-smi`
over SSH and rendering a per-GPU sparkline + current numbers, reusing the existing
sampler / channel / sparkline machinery.

## Approved decisions

- **Start/stop:** explicit **"Live GPU" toggle button** in the remote-host panel
  (simplest, cleanest thread lifecycle — no background SSH when the user isn't
  looking). NOT implicit panel-visibility lifecycle.
- **Metrics:** utilization **sparkline** + current **VRAM used/total, temperature,
  power** as numbers.
- **Refresh interval:** **2 s** (each tick is a full SSH round trip ~200–400 ms; 2 s
  keeps it live without hammering the connection or the host). 120-sample history ≈ 4 min.
- **Multi-GPU:** parse **all** GPUs (the parser returns a `Vec`); render one row
  (sparkline + numbers) per GPU found. The target box has one card; multi-card is
  free and avoids breaking on multi-GPU hosts.

## Existing architecture this reuses (file:line anchors)

- Local live sampler: `src/frontend/jobs.rs:493` `spawn_metrics_sampler` — dedicated
  background thread, 500 ms loop, `mpsc::Sender<Metrics>`; handle in
  `JobManager::metrics`. NVML GPU sampling: `src/frontend/gpu_monitor.rs:84`
  `GpuSampler::sample` → `GpuSample { pci_bus_id, util_pct, vram_used_bytes,
  vram_total_bytes, temp_c }`.
- Ring buffers: `src/frontend/state/app.rs:78` `MonitorHistory` (cap
  `MONITOR_HISTORY_LEN = 120`), stored at `UiState::monitor_history`.
- Frame drain for live metrics: `src/frontend/dispatcher/jobs.rs:85` `poll_metrics`
  (`try_recv` + `ctx.request_repaint_after`).
- **Remote static fetch (the template to copy):** `src/frontend/jobs.rs:226`
  `spawn_remote_hardware_fetch` → SSH `engines::remote::run_probe_command` +
  `src/engines/remote/hardware.rs:26` `PROBE_SCRIPT` + `:35` `parse_remote_hardware`
  (pure, unit-tested) → `mpsc` → `src/frontend/dispatcher/jobs.rs:112`
  `poll_remote_hardware` → cache at `src/frontend/state/app.rs:55`
  `SettingsState::remote_hardware`. Handle: `RunningRemoteHardwareFetch`
  (`jobs.rs:218`), `RemoteHardwareOutcome` enum.
- Remote panel UI: `src/frontend/ui/settings_registry/remote.rs` (host combo + Fetch
  button + static display).
- Action plumbing: `src/frontend/actions.rs:238` `FetchRemoteHardware`; dispatch
  `src/frontend/dispatcher/mod.rs:290`; handler
  `src/frontend/dispatcher/simulation.rs:540` `fetch_remote_hardware`.
- SSH probe wrapper: `src/engines/remote/mod.rs` `run_probe_command` (applies the
  host prelude, timeout, app-owned `known_hosts`; **blocks** — must run off the UI
  thread). Target built via `RemoteTarget::for_run(&host, <uuid-ish tag>)`.
- Repaint cadence: `src/frontend/app.rs` frame loop calls the poll aggregator;
  background work keeps frames coming via `ctx.request_repaint_after`.

## Components

### 1. Pure parsing layer — `src/engines/remote/hardware.rs`

```rust
/// Dynamic per-GPU stats. nounits → bare numbers; "[N/A]" → None. `; true` so a
/// missing nvidia-smi is an empty result, not a probe failure (run_probe_command
/// treats non-zero exit as a transport error).
pub const GPU_STATS_SCRIPT: &str =
    "nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total,\
     temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null; true";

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

pub fn parse_remote_gpu_stats(stdout: &str) -> Vec<RemoteGpuStat>;
```

Tolerant CSV split (comma-separated, trimmed). A row with an unparseable index is
skipped; individual `[N/A]`/empty fields become `None`. Mirrors the existing
`parse_remote_hardware` style. **Unit-tested** (no network): single card, multi card,
`[N/A]` fields, empty output (no nvidia-smi), malformed row.

### 2. Recurring sampler thread — `src/frontend/jobs.rs`

```rust
pub struct RunningRemoteGpuMonitor {
    pub host_id: String,
    pub receiver: std::sync::mpsc::Receiver<Result<Vec<RemoteGpuStat>, String>>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
}
impl RunningRemoteGpuMonitor { pub fn stop(&self); }  // sets the flag

pub fn spawn_remote_gpu_monitor(
    host: crate::backend::config::RemoteHost,
    interval: std::time::Duration,
) -> RunningRemoteGpuMonitor;
```

Thread loop (mirrors `spawn_metrics_sampler` shape):
1. `RemoteTarget::for_run(&host, "gpu-monitor")`.
2. `run_probe_command(&target, GPU_STATS_SCRIPT, Duration::from_secs(15))` →
   `Ok(stdout)` → `parse_remote_gpu_stats` → `Ok(stats)`; `Err(e)` → `Err(e.to_string())`.
3. `sender.send(msg)`; **break if send fails** (receiver dropped).
4. Cancel-responsive sleep `interval` (poll the `stop` flag on a short tick, e.g.
   250 ms, like `run_remote`'s cancel sleep); break if `stop` is set.

First sample fires immediately (no initial 2 s blank). Handle stored at
`JobManager::remote_gpu_monitor: Option<RunningRemoteGpuMonitor>`.

### 3. State — `src/frontend/state/app.rs` (`SettingsState`)

```rust
pub remote_gpu_live: Option<RemoteGpuLive>,   // the one host currently monitored

pub struct RemoteGpuLive {
    pub host_id: String,
    pub gpus: Vec<RemoteGpuView>,
    pub last_error: Option<String>,           // last transport error, shown muted
}
pub struct RemoteGpuView {
    pub index: u32,
    pub name: String,
    pub latest: RemoteGpuStat,
    pub util_history: std::collections::VecDeque<Option<f32>>,  // cap 120
}
```

`util_history` is `VecDeque<Option<f32>>` to match the local sparkline widget's input.

### 4. Action + dispatch

- `src/frontend/actions.rs`: `AppAction::ToggleRemoteGpuMonitor(String)` (host id).
- `src/frontend/dispatcher/mod.rs`: route to handler.
- `src/frontend/dispatcher/simulation.rs`: `toggle_remote_gpu_monitor(state, id)` —
  if `jobs.remote_gpu_monitor` is monitoring this id → `stop()` + clear handle +
  clear `settings.remote_gpu_live`; else (re)start: stop any existing, spawn for `id`,
  seed `settings.remote_gpu_live = Some(RemoteGpuLive{host_id:id, ..})`. SSH-availability
  guarded like `fetch_remote_hardware`.

### 5. Frame drain — `src/frontend/dispatcher/jobs.rs`

`poll_remote_gpu_monitor(state, ctx)` (copy `poll_remote_hardware` shape), called from
the same aggregator (near `:156`):
- Take the handle; `try_recv()` in a loop to drain all queued samples.
- `Ok(stats)`: for each stat, find/create the matching `RemoteGpuView` by `index`,
  set `latest`, push `Some(util_pct.unwrap_or(0.0))` to `util_history` (cap 120,
  pop_front when full); drop views whose index vanished; clear `last_error`.
- `Err(e)`: set `last_error = Some(e)` (keep last good data + history).
- Re-store the handle; if still active, `ctx.request_repaint_after(2 s)`.
- On `Disconnected`/`stop`: drop handle, leave `remote_gpu_live` as the last frame
  (or clear — implementer's call; prefer keeping last data with a muted "stopped").

### 6. UI — `src/frontend/ui/settings_registry/remote.rs`

Below the static inventory: a **"Live GPU"** toggle button (enabled only when a host
is selected; disabled/greyed when the static probe found no GPUs). Label: `Live GPU`
when off, `Stop` when monitoring this host. Click → push
`AppAction::ToggleRemoteGpuMonitor(selected_id)`.

When `settings.remote_gpu_live` matches the selected host: render per GPU →
`name` · util **sparkline** (reuse the local monitor's sparkline widget — locate it
during impl) · `VRAM {used}/{total} MiB · {temp} °C · {power} W` (omit a field shown
as `N/A`). If `last_error.is_some()`, show a muted "temporarily unreachable, retrying"
line under the rows.

## Error handling / degradation / teardown

- SSH transport failure → `Err` over the channel → panel shows a muted retry notice;
  **monitoring continues** (next tick retries). The thread never panics.
- Non-NVIDIA remote → `nvidia-smi` absent → empty `Vec` → panel shows "No live GPU
  stats (nvidia-smi not found on this host)"; the Live GPU button may be disabled when
  the static probe reported zero GPUs.
- **Thread teardown** (no leaked SSH-looping thread): toggle-off, switching the
  selected host while monitoring, and app exit must all stop the sampler — via the
  `stop` flag and/or dropping the receiver (the send-fails-→-break path). Verify no
  residual thread / hung SSH after stopping. (Consider stopping the monitor when the
  user picks a different host in the combo.)

## Testing

- **Unit (pure, no network):** `parse_remote_gpu_stats` — single card, multi card,
  `[N/A]` fields, empty output, malformed row. Follow the existing test style in
  `hardware.rs`.
- **Manual / integration (real host):** against a configured remote host with an
  NVIDIA GPU — toggle on, confirm the sparkline updates ~every 2 s and numbers track
  `nvidia-smi`; submit a GROMACS job and watch utilization rise; toggle off and confirm
  the SSH polling stops (no further connections), no leaked thread; switch hosts and
  confirm clean restart.
- `cargo fmt`, `clippy`, `test` all green.

## Out of scope (YAGNI)

- Persistent `nvidia-smi --loop` over one long-lived SSH session (more efficient; a
  v2 once the one-shot cadence proves limiting).
- Live remote CPU/memory (this feature is GPU-only).
- Folding remote GPUs into the local system-monitor dock (the remote-host settings
  panel matches the user's workflow better).

## Privacy / repo hygiene

No personal host data in committed code: the host comes from `RemoteHost` config
(outside the repo). Any test fixtures use synthetic `nvidia-smi` output. Scrub the
diff for real IPs/hostnames/usernames before committing. See memory
`never-commit-personal-data`.
