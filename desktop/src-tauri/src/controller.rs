use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicU8, Ordering},
        mpsc::{self, Receiver, Sender, SyncSender},
        Arc, Mutex, RwLock,
    },
    thread,
    time::{Duration, Instant},
};

use serde::Serialize;
#[cfg(target_os = "linux")]
use tauri::{webview::WebviewWindowBuilder, WebviewUrl};
use tauri::{menu::MenuItem, AppHandle, Manager, Wry};
use url::{Host, Url};

use crate::{
    native::{self, HostGuard},
    preferences::{self, Preferences},
    protocol::{
        BeginFailure, BootstrapResult, LifecycleResult, PendingResponse, PipeAdapter,
        FOREGROUND_CONNECTION_HANDLE,
    },
};

#[derive(Clone, Debug, Serialize)]
pub struct Snapshot {
    pub state: String,
    pub code: String,
    pub selected_config: Option<String>,
    pub selected_interpreter: Option<String>,
    pub selected_workspace: Option<String>,
    pub setup_defaults: Option<preferences::SetupDefaults>,
    pub effective_workspace: Option<String>,
    pub tray_available: bool,
    pub selection_locked: bool,
    pub admission_pending: bool,
    pub admission_unknown: bool,
    pub stop_unconfirmed: bool,
    pub retry_allowed: bool,
}

impl Snapshot {
    fn empty() -> Self {
        Self {
            state: "setup".to_owned(),
            code: "setup_required".to_owned(),
            selected_config: None,
            selected_interpreter: None,
            selected_workspace: None,
            setup_defaults: preferences::setup_defaults(),
            effective_workspace: None,
            tray_available: false,
            selection_locked: false,
            admission_pending: false,
            admission_unknown: false,
            stop_unconfirmed: false,
            retry_allowed: false,
        }
    }
}

enum Job {
    Select(Preferences, SyncSender<Result<Snapshot, String>>),
    Retry(SyncSender<Result<Snapshot, String>>),
    OpenChat(SyncSender<Result<Snapshot, String>>),
    ChangeSelection(SyncSender<Result<Snapshot, String>>),
    Quit(Instant),
}

#[derive(Default)]
struct AdmissionGate(AtomicU8);

/// Normal interval between lifecycle status polls of a known gateway.
const STATUS_POLL_INTERVAL: Duration = Duration::from_secs(1);
/// Upper bound for the poll interval while status checks keep failing.
const STATUS_POLL_MAX_BACKOFF: Duration = Duration::from_secs(8);
/// Consecutive failed polls before an outage becomes user-visible.
const STATUS_FAILURE_THRESHOLD: u32 = 3;

/// Separates a transient status miss from a real gateway outage.
///
/// A single slow health probe, a timed-out adapter request, or an adapter
/// process that the OS throttled while the app was in the background is not
/// evidence that the gateway stopped. Only consecutive failures are published,
/// and polling backs off while they continue so a real outage is not hammered.
#[derive(Debug, Default)]
struct StatusHealth {
    consecutive_failures: u32,
}

impl StatusHealth {
    fn reset(&mut self) {
        self.consecutive_failures = 0;
    }

    /// Records one failed poll and reports whether the outage should be published.
    fn record_failure(&mut self) -> bool {
        self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        self.consecutive_failures >= STATUS_FAILURE_THRESHOLD
    }

    fn poll_interval(&self) -> Duration {
        if self.consecutive_failures == 0 {
            return STATUS_POLL_INTERVAL;
        }
        let exponent = (self.consecutive_failures - 1).min(16);
        STATUS_POLL_INTERVAL
            .saturating_mul(1u32 << exponent)
            .min(STATUS_POLL_MAX_BACKOFF)
    }
}

/// A well-formed "unavailable" answer about the gateway we already track is a
/// candidate for debouncing. Anything else (protocol errors, identity changes,
/// confirmed stops) is applied immediately.
fn is_transient_status(result: &LifecycleResult, handle: &str) -> bool {
    result.state == "unavailable" && is_bound_lifecycle(result, handle)
}

impl AdmissionGate {
    fn try_begin(&self) -> bool {
        self.0
            .compare_exchange(0, 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    }

    fn latch_quit(&self) {
        self.0.store(2, Ordering::SeqCst);
    }

    fn release_if_pending(&self) {
        let _ = self
            .0
            .compare_exchange(1, 0, Ordering::SeqCst, Ordering::SeqCst);
    }

    #[cfg(test)]
    fn state(&self) -> u8 {
        self.0.load(Ordering::SeqCst)
    }
}

pub struct Shared {
    snapshot: RwLock<Snapshot>,
    sender: Sender<Job>,
    busy: AtomicBool,
    quit_requested: AtomicBool,
    quit_queued: AtomicBool,
    window_open: AtomicBool,
    lifecycle_gate: AdmissionGate,
    instance_verified: bool,
    _host_guard: Option<HostGuard>,
    tray_status_item: Mutex<Option<MenuItem<Wry>>>,
    setup_url: Mutex<Option<Url>>,
    app: AppHandle<Wry>,
}

impl Shared {
    fn new(app: AppHandle<Wry>, host_guard: Option<HostGuard>) -> (Arc<Self>, Receiver<Job>) {
        let (sender, receiver) = mpsc::channel();
        let instance_verified = host_guard.as_ref().is_some_and(|guard| guard.instance_verified);
        let shared = Arc::new(Self {
            snapshot: RwLock::new(Snapshot::empty()),
            sender,
            busy: AtomicBool::new(false),
            quit_requested: AtomicBool::new(false),
            quit_queued: AtomicBool::new(false),
            window_open: AtomicBool::new(true),
            lifecycle_gate: AdmissionGate::default(),
            instance_verified,
            _host_guard: host_guard,
            tray_status_item: Mutex::new(None),
            setup_url: Mutex::new(None),
            app,
        });
        (shared, receiver)
    }

    pub fn set_setup_url(&self, url: Url) {
        if let Ok(mut guard) = self.setup_url.lock() {
            *guard = Some(url);
        }
    }

    pub fn setup_url(&self) -> Option<Url> {
        self.setup_url.lock().ok().and_then(|guard| guard.clone())
    }

    pub fn snapshot(&self) -> Snapshot {
        self.snapshot
            .read()
            .map(|snapshot| snapshot.clone())
            .unwrap_or_else(|_| Snapshot {
                state: "unavailable".to_owned(),
                code: "desktop_state_unavailable".to_owned(),
                ..Snapshot::empty()
            })
    }

    pub fn set_tray_status_item(&self, item: MenuItem<Wry>) {
        if let Ok(mut slot) = self.tray_status_item.lock() {
            *slot = Some(item);
        }
        self.refresh_tray_label();
    }

    pub fn set_tray_available(&self, available: bool) {
        if let Ok(mut snapshot) = self.snapshot.write() {
            snapshot.tray_available = available;
        }
    }

    pub fn tray_available(&self) -> bool {
        self.snapshot
            .read()
            .map(|snapshot| snapshot.tray_available)
            .unwrap_or(false)
    }

    pub fn set_window_open(&self, open: bool) {
        self.window_open.store(open, Ordering::Release);
    }

    pub fn window_open(&self) -> bool {
        self.window_open.load(Ordering::Acquire)
    }

    pub fn set_error(&self, code: &str) {
        self.update_snapshot("unavailable", code);
    }

    pub fn enqueue_retry_from_tray(self: &Arc<Self>) {
        let _ = self.enqueue_simple(JobKind::Retry);
    }

    pub fn enqueue_quit_from_tray(self: &Arc<Self>) {
        self.enqueue_quit();
    }

    pub fn enqueue_select(
        self: &Arc<Self>,
        preferences: Preferences,
    ) -> Result<Receiver<Result<Snapshot, String>>, String> {
        if !self.instance_verified {
            return Err("singleton_guard".to_owned());
        }
        if self.quit_requested.load(Ordering::Acquire) || self.snapshot().selection_locked {
            return Err("operation_busy".to_owned());
        }
        let (reply, receiver) = mpsc::sync_channel(1);
        self.reserve_job(Job::Select(preferences, reply))?;
        Ok(receiver)
    }

    pub fn enqueue_retry(
        self: &Arc<Self>,
    ) -> Result<Receiver<Result<Snapshot, String>>, String> {
        self.enqueue_simple(JobKind::Retry)
    }

    pub fn enqueue_open_chat(
        self: &Arc<Self>,
    ) -> Result<Receiver<Result<Snapshot, String>>, String> {
        self.enqueue_simple(JobKind::OpenChat)
    }

    pub fn enqueue_change_selection(
        self: &Arc<Self>,
    ) -> Result<Receiver<Result<Snapshot, String>>, String> {
        self.enqueue_simple(JobKind::ChangeSelection)
    }

    pub fn enqueue_quit(self: &Arc<Self>) -> Snapshot {
        self.lifecycle_gate.latch_quit();
        self.quit_requested.store(true, Ordering::Release);
        if !self.quit_queued.swap(true, Ordering::AcqRel) {
            let mut snapshot = self.snapshot();
            snapshot.state = "stopping".to_owned();
            snapshot.code = "gateway_stopping".to_owned();
            snapshot.selection_locked = true;
            snapshot.retry_allowed = false;
            self.replace_snapshot(snapshot);
            let deadline = Instant::now() + Duration::from_secs(25);
            let _ = self.sender.send(Job::Quit(deadline));
        }
        self.snapshot()
    }

    fn enqueue_simple(
        self: &Arc<Self>,
        kind: JobKind,
    ) -> Result<Receiver<Result<Snapshot, String>>, String> {
        if !self.instance_verified {
            return Err("singleton_guard".to_owned());
        }
        if self.quit_requested.load(Ordering::Acquire) {
            let snapshot = self.snapshot();
            if !matches!(kind, JobKind::Retry) || !snapshot.retry_allowed {
                return Err("operation_busy".to_owned());
            }
        } else if self.snapshot().selection_locked
            && matches!(kind, JobKind::ChangeSelection)
        {
            return Err("operation_busy".to_owned());
        }
        let (reply, receiver) = mpsc::sync_channel(1);
        let job = match kind {
            JobKind::Retry => Job::Retry(reply),
            JobKind::OpenChat => Job::OpenChat(reply),
            JobKind::ChangeSelection => Job::ChangeSelection(reply),
        };
        self.reserve_job(job)?;
        Ok(receiver)
    }

    fn reserve_job(&self, job: Job) -> Result<(), String> {
        self.busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| "operation_busy".to_owned())?;
        if self.sender.send(job).is_err() {
            self.busy.store(false, Ordering::Release);
            return Err("desktop_unavailable".to_owned());
        }
        Ok(())
    }

    fn latch_admission(&self) -> bool {
        self.lifecycle_gate.try_begin()
    }

    fn release_admission(&self) {
        self.lifecycle_gate.release_if_pending();
    }

    fn replace_snapshot(&self, snapshot: Snapshot) {
        let Ok(mut current) = self.snapshot.write() else {
            return;
        };
        let state_changed = current.state != snapshot.state;
        *current = snapshot;
        drop(current);
        if state_changed {
            self.refresh_tray_label();
        }
    }

    fn update_snapshot(&self, state: &str, code: &str) {
        let Ok(mut snapshot) = self.snapshot.write() else {
            return;
        };
        let state_changed = snapshot.state != state;
        snapshot.state = state.to_owned();
        snapshot.code = code.to_owned();
        drop(snapshot);
        if state_changed {
            self.refresh_tray_label();
        }
    }

    fn refresh_tray_label(&self) {
        let Some(item) = self
            .tray_status_item
            .lock()
            .ok()
            .and_then(|item| item.clone())
        else {
            return;
        };
        let snapshot = self.snapshot();
        let label = match snapshot.state.as_str() {
            "setup" => "Setup required",
            "starting" => "Starting",
            "running" => "Running",
            "stopping" => "Stopping",
            "stopped" => "Stopped",
            _ => "Unavailable",
        }
        .to_owned();
        #[cfg(target_os = "macos")]
        let app = self.app.clone();
        let _ = self.app.run_on_main_thread(move || {
            let _ = item.set_text(label);
            #[cfg(target_os = "macos")]
            if let Some(tray) = app.tray_by_id(native::GATEWAY_TRAY_ID) {
                let _ = tray.set_visible(snapshot.state == "running");
            }
        });
    }
}

#[derive(Clone, Copy)]
enum JobKind {
    Retry,
    OpenChat,
    ChangeSelection,
}

pub fn initialize(
    app: AppHandle<Wry>,
    guard: Option<HostGuard>,
    initial: Result<Option<Preferences>, &'static str>,
) -> Arc<Shared> {
    let (shared, receiver) = Shared::new(app.clone(), guard);
    #[cfg(target_os = "macos")]
    shared.set_setup_url(native::macos_setup_url());
    if let Some(guard) = shared._host_guard.as_ref() {
        native::initialize_primary(&app, guard, shared.clone());
    }
    start_worker(shared.clone(), receiver, initial);
    shared
}

fn start_worker(
    shared: Arc<Shared>,
    receiver: Receiver<Job>,
    initial: Result<Option<Preferences>, &'static str>,
) {
    let app = shared.app.clone();
    thread::spawn(move || {
        let mut controller = Controller::new(app, shared.clone());
        match initial {
            Ok(Some(preferences)) if shared.instance_verified => {
                controller.start_selected(preferences, false);
            }
            Ok(Some(_)) => shared.set_error("singleton_guard"),
            Ok(None) if shared.instance_verified => {
                if let Some(defaults) = preferences::setup_defaults() {
                    if let Some(interpreter_path) = defaults.interpreter_path {
                        controller.start_selected(
                            Preferences {
                                config_path: defaults.config_path,
                                interpreter_path,
                                workspace: None,
                            },
                            true,
                        );
                    }
                }
            }
            Ok(None) => {}
            Err(code) => shared.set_error(code),
        }
        loop {
            match receiver.recv_timeout(Duration::from_millis(100)) {
                Ok(job) => {
                    if controller.handle_job(job) {
                        break;
                    }
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
            controller.advance();
            if controller.exit_requested {
                break;
            }
        }
    });
}

struct Controller {
    app: AppHandle<Wry>,
    shared: Arc<Shared>,
    preferences: Option<Preferences>,
    adapter: Option<PipeAdapter>,
    handle: Option<String>,
    origin: Option<Url>,
    effective_workspace: Option<String>,
    pending_start: Option<PendingResponse>,
    admission_pending: bool,
    admission_unknown: bool,
    readiness_deadline: Option<Instant>,
    last_status_poll: Instant,
    status_health: StatusHealth,
    uncertain_stop: bool,
    pending_stop: Option<PendingResponse>,
    stop_handle: Option<String>,
    quit_deadline: Option<Instant>,
    quit_ui_expired: bool,
    exit_requested: bool,
    load_chat_when_ready: bool,
    chat_origin: Option<Url>,
}

impl Controller {
    fn new(app: AppHandle<Wry>, shared: Arc<Shared>) -> Self {
        Self {
            app,
            shared,
            preferences: None,
            adapter: None,
            handle: None,
            origin: None,
            effective_workspace: None,
            pending_start: None,
            admission_pending: false,
            admission_unknown: false,
            readiness_deadline: None,
            last_status_poll: Instant::now(),
            status_health: StatusHealth::default(),
            uncertain_stop: false,
            pending_stop: None,
            stop_handle: None,
            quit_deadline: None,
            quit_ui_expired: false,
            exit_requested: false,
            load_chat_when_ready: true,
            chat_origin: None,
        }
    }

    fn handle_job(&mut self, job: Job) -> bool {
        match job {
            Job::Select(preferences, reply) => {
                let result = if self.shared.quit_requested.load(Ordering::Acquire) {
                    Err("operation_busy".to_owned())
                } else {
                    self.select_and_start(preferences)
                };
                let snapshot = result.map(|_| self.shared.snapshot());
                let _ = reply.send(snapshot);
                self.shared.busy.store(false, Ordering::Release);
                false
            }
            Job::Retry(reply) => {
                let result = if self.shared.quit_requested.load(Ordering::Acquire) {
                    self.reconcile_quit()
                } else {
                    self.retry()
                };
                let snapshot = result.map(|_| self.shared.snapshot());
                let _ = reply.send(snapshot);
                self.shared.busy.store(false, Ordering::Release);
                false
            }
            Job::OpenChat(reply) => {
                let result = self.load_chat();
                if result.is_ok() {
                    native::focus_existing_window(&self.app);
                }
                let snapshot = result.map(|_| self.shared.snapshot());
                let _ = reply.send(snapshot);
                self.shared.busy.store(false, Ordering::Release);
                false
            }
            Job::ChangeSelection(reply) => {
                let result = self.change_selection();
                let snapshot = result.map(|_| self.shared.snapshot());
                let _ = reply.send(snapshot);
                self.shared.busy.store(false, Ordering::Release);
                false
            }
            Job::Quit(deadline) => {
                self.quit_deadline = Some(deadline);
                self.advance_quit();
                self.exit_requested
            }
        }
    }

    fn select_and_start(&mut self, preferences: Preferences) -> Result<(), String> {
        if self.is_selection_locked() {
            return Err("gateway_conflict".to_owned());
        }
        let preferences = normalize_selection(preferences)?;
        if self.preferences.as_ref().is_some_and(|old| old != &preferences) {
            native::return_to_setup(&self.app, &self.shared);
            self.chat_origin = None;
        }
        if let Some(mut adapter) = self.adapter.take() {
            adapter.shutdown();
        }
        self.start_selected(preferences, true);
        if self.shared.snapshot().state == "starting" || self.shared.snapshot().state == "running" {
            Ok(())
        } else {
            Err(self.shared.snapshot().code)
        }
    }

    fn start_selected(&mut self, preferences: Preferences, persist: bool) {
        if !self.shared.instance_verified {
            self.shared.set_error("singleton_guard");
            return;
        }
        if self.shared.quit_requested.load(Ordering::Acquire)
            || self.pending_start.is_some()
            || self.admission_unknown
            || self.handle.is_some()
        {
            self.publish("unavailable", "operation_busy");
            return;
        }
        self.preferences = Some(preferences.clone());
        self.status_health.reset();
        self.mark_selection(&preferences, "starting", "gateway_starting");
        if let Err(code) = self.ensure_new_adapter(&preferences, persist) {
            self.admission_pending = false;
            self.publish("unavailable", &code);
            return;
        }
        if persist {
            if let Err(code) = preferences::store(&preferences) {
                self.adapter.take();
                self.admission_pending = false;
                self.publish("unavailable", code);
                return;
            }
        }
        self.preferences = Some(preferences);
        match self.connect_foreground() {
            Ok(true) => return,
            Ok(false) => {}
            Err(code) => {
                // A failed attach is read-only, not an uncertain process start.
                self.adapter.take();
                self.admission_pending = false;
                self.publish("unavailable", &code);
                return;
            }
        }
        if !self.shared.latch_admission() {
            self.adapter.take();
            self.admission_pending = false;
            self.publish("stopping", "gateway_stopping");
            return;
        }
        self.admission_pending = true;
        self.admission_unknown = false;
        self.load_chat_when_ready = true;
        self.publish("starting", "gateway_starting");
        let dispatch = self
            .adapter
            .as_mut()
            .expect("adapter initialized")
            .dispatch_start();
        match dispatch {
            Ok(pending) => {
                self.pending_start = Some(pending);
                self.readiness_deadline = Some(Instant::now() + Duration::from_secs(30));
            }
            Err(BeginFailure::BeforeDispatch(error)) => {
                self.admission_pending = false;
                self.shared.release_admission();
                self.publish("unavailable", &error.0);
            }
            Err(BeginFailure::DispatchUncertain(pending, _error)) => {
                self.pending_start = Some(pending);
                self.admission_unknown = true;
                self.admission_pending = false;
                self.publish("unavailable", "stop_unconfirmed");
            }
        }
    }

    fn connect_foreground(&mut self) -> Result<bool, String> {
        let result = self.adapter.as_mut().expect("adapter initialized")
            .connect_foreground().map_err(|error| error.0)?;
        let Some(result) = result else {
            return Ok(false);
        };
        self.load_chat_when_ready = true;
        self.apply_lifecycle(result);
        Ok(true)
    }

    fn ensure_new_adapter(
        &mut self,
        preferences: &Preferences,
        _allow_default_creation: bool,
    ) -> Result<(), String> {
        if !Path::new(&preferences.interpreter_path).is_file() {
            return Err("interpreter_invalid".to_owned());
        }
        let interpreter_metadata = fs::metadata(&preferences.interpreter_path)
            .map_err(|_| "interpreter_invalid".to_owned())?;
        if interpreter_metadata.permissions().mode() & 0o111 == 0 {
            return Err("interpreter_invalid".to_owned());
        }
        let config = Path::new(&preferences.config_path);
        let create_default = _allow_default_creation && preferences::missing_default_config(config);
        if !create_default && !config.is_file() {
            return Err("config_invalid".to_owned());
        }
        let mut adapter = PipeAdapter::spawn(Path::new(&preferences.interpreter_path))
            .map_err(|error| error.0)?;
        if create_default {
            adapter.prepare_default_config(config).map_err(|error| error.0)?;
        }
        let hello = adapter
            .hello(
                &preferences.config_path,
                preferences.workspace.as_deref(),
            )
            .map_err(|error| error.0)?;
        let expected_config = fs::canonicalize(&preferences.config_path)
            .map_err(|_| "config_invalid".to_owned())?;
        if Path::new(&hello.config_path) != expected_config {
            return Err("config_invalid".to_owned());
        }
        self.effective_workspace = Some(hello.workspace);
        self.adapter = Some(adapter);
        Ok(())
    }

    fn ensure_adapter(&mut self) -> Result<(), String> {
        if self.adapter.is_some() {
            return Ok(());
        }
        let preferences = self
            .preferences
            .clone()
            .ok_or_else(|| "setup_required".to_owned())?;
        self.ensure_new_adapter(&preferences, false)
    }

    fn retry(&mut self) -> Result<(), String> {
        if !self.shared.instance_verified {
            return Err("singleton_guard".to_owned());
        }
        if self.pending_start.is_some() || self.admission_unknown {
            return Err("stop_unconfirmed".to_owned());
        }
        let Some(preferences) = self.preferences.clone() else {
            return Err("setup_required".to_owned());
        };
        if self.uncertain_stop {
            let handle = self
                .handle
                .clone()
                .ok_or_else(|| "stop_unconfirmed".to_owned())?;
            self.ensure_adapter()?;
            let status = match self
                .adapter
                .as_mut()
                .expect("adapter initialized")
                .status(&handle)
            {
                Ok(status) => status,
                Err(error) => {
                    self.adapter.take();
                    return Err(error.0);
                }
            };
            if confirms_stopped(&status, &handle) {
                self.handle = None;
                self.uncertain_stop = false;
                self.shared.release_admission();
                self.publish("stopped", "gateway_stopped");
                return Ok(());
            }
            self.apply_lifecycle(status);
            if self.uncertain_stop {
                self.publish("unavailable", "stop_unconfirmed");
            }
            return Ok(());
        }
        if let Some(handle) = self.handle.clone() {
            self.ensure_adapter()?;
            let status = self
                .adapter
                .as_mut()
                .expect("adapter initialized")
                .status(&handle)
                .map_err(|error| error.0)?;
            if status.state == "running" {
                // apply_lifecycle reloads chat itself when leaving a non-running
                // state; only an already-running window needs an explicit load.
                let reload_pending = self.shared.snapshot().state != "running";
                self.apply_lifecycle(status);
                if !reload_pending && !self.chat_window_on_origin() {
                    self.load_chat()?;
                }
                return Ok(());
            }
            if status.state != "stopped" {
                self.apply_lifecycle(status);
                return Ok(());
            }
            if status.handle.as_deref() != Some(handle.as_str()) {
                self.admission_unknown = true;
                self.publish("unavailable", "gateway_identity_mismatch");
                return Err("gateway_identity_mismatch".to_owned());
            }
            self.handle = None;
            self.admission_unknown = false;
            self.shared.release_admission();
        }
        self.start_selected(preferences, false);
        if self.shared.snapshot().state == "running" || self.shared.snapshot().state == "starting" {
            Ok(())
        } else {
            Err(self.shared.snapshot().code)
        }
    }

    fn reconcile_quit(&mut self) -> Result<(), String> {
        if self.pending_start.is_some() || self.pending_stop.is_some() || self.admission_unknown {
            return Err("stop_unconfirmed".to_owned());
        }
        if !self.uncertain_stop {
            return Err("operation_busy".to_owned());
        }
        let handle = self.handle.clone().ok_or_else(|| "stop_unconfirmed".to_owned())?;
        self.ensure_adapter()?;
        let result = match self
            .adapter
            .as_mut()
            .expect("adapter initialized")
            .status(&handle)
        {
            Ok(result) => result,
            Err(error) => {
                self.adapter.take();
                return Err(error.0);
            }
        };
        if confirms_stopped(&result, &handle) {
            self.handle = None;
            self.uncertain_stop = false;
            self.publish("stopped", "gateway_stopped");
            self.exit_after_quit();
            return Ok(());
        }
        self.apply_lifecycle(result);
        self.uncertain_stop = true;
        self.publish("unavailable", "stop_unconfirmed");
        Err("stop_unconfirmed".to_owned())
    }

    fn load_chat(&mut self) -> Result<(), String> {
        if self.shared.snapshot().state != "running" {
            return Err("gateway_unavailable".to_owned());
        }
        let handle = self
            .handle
            .clone()
            .ok_or_else(|| "gateway_identity_unavailable".to_owned())?;
        // A transient status miss may have retired the adapter while the
        // gateway itself kept running; recreate it rather than failing.
        self.ensure_adapter()?;
        let bootstrap = match self
            .adapter
            .as_mut()
            .ok_or_else(|| "adapter_unavailable".to_owned())?
            .bootstrap(&handle)
        {
            Ok(bootstrap) => bootstrap,
            Err(error) => {
                self.adapter.take();
                self.publish("unavailable", &error.0);
                return Err(error.0);
            }
        };
        self.load_bootstrapped_chat(bootstrap)
    }

    fn chat_window_on_origin(&self) -> bool {
        let Some(origin) = self.chat_origin.as_ref() else {
            return false;
        };
        self.app
            .get_webview_window("chat")
            .and_then(|window| window.url().ok())
            .is_some_and(|url| url.origin() == origin.origin())
    }

    // Gateway readiness can arrive after the user switches away or closes the
    // window. Load the page without changing that window's presentation.
    fn load_bootstrapped_chat(&mut self, bootstrap: BootstrapResult) -> Result<(), String> {
        if self.shared.quit_requested.load(Ordering::Acquire) {
            return Err("operation_busy".to_owned());
        }
        let expected_origin = self
            .origin
            .clone()
            .ok_or_else(|| "gateway_origin_mismatch".to_owned())?;
        if bootstrap.secret.is_empty()
            || bootstrap.secret.len() > 4096
            || bootstrap.secret.chars().any(char::is_control)
        {
            return Err("gateway_origin_mismatch".to_owned());
        }
        let origin = parse_loopback_origin(&bootstrap.origin)?;
        if origin.origin() != expected_origin.origin() {
            return Err("gateway_origin_mismatch".to_owned());
        }
        let ws_url = Url::parse(&bootstrap.ws_url).map_err(|_| "gateway_origin_mismatch".to_owned())?;
        if ws_url.scheme() != "ws"
            || ws_url.host_str() != origin.host_str()
            || ws_url.port_or_known_default() != origin.port_or_known_default()
            || !ws_url.username().is_empty()
            || ws_url.password().is_some()
            || ws_url.query().is_some()
            || ws_url.fragment().is_some()
        {
            return Err("gateway_origin_mismatch".to_owned());
        }
        #[cfg(target_os = "linux")]
        let setup_url = self.shared.setup_url();
        #[cfg(target_os = "linux")]
        let window_was_open = self.shared.window_open();
        let mut reuse_existing = None;
        if let Some(existing) = self.app.get_webview_window("chat") {
            let current = existing.url().ok();
            let on_chat_origin = self
                .chat_origin
                .as_ref()
                .is_some_and(|old| old.origin() == origin.origin())
                && current
                    .as_ref()
                    .is_some_and(|url| url.origin() == origin.origin());
            if on_chat_origin {
                // A long outage can exhaust the page's WebSocket retries.
                // Wake the existing client without navigating or losing drafts.
                return existing
                    .eval("window.dispatchEvent(new Event('nanobot:desktop-gateway-ready'));")
                    .map_err(|_| "chat_window_unavailable".to_owned());
            }
            #[cfg(target_os = "macos")]
            {
                // Retained WKWebView already has the navigation policy installed
                // and keeps website data in its nonpersistent store.
                reuse_existing = Some(existing);
            }
            #[cfg(target_os = "linux")]
            {
                let on_setup = setup_url
                    .as_ref()
                    .is_some_and(|setup| current.as_ref().is_some_and(|url| url == setup));
                if on_setup || self.chat_origin.is_none() {
                    reuse_existing = Some(existing);
                } else if !native::destroy_chat_after_hide(&self.app, &self.shared, &existing) {
                    return Err("chat_cleanup_unconfirmed".to_owned());
                } else {
                    self.shared.set_window_open(false);
                }
            }
        }
        #[cfg(target_os = "linux")]
        let data_directory = {
            let preferences = self
                .preferences
                .as_ref()
                .ok_or_else(|| "setup_required".to_owned())?;
            preferences::profile_directory(preferences).map_err(str::to_owned)?
        };
        let secret = url::form_urlencoded::byte_serialize(bootstrap.secret.as_bytes()).collect::<String>();
        let mut chat_url = origin.clone();
        chat_url.set_fragment(Some(&format!("/?bootstrapSecret={secret}")));
        let origin_for_policy = origin.clone();
        let (sender, receiver) = mpsc::sync_channel(1);
        #[cfg(target_os = "linux")]
        let setup_for_reuse = setup_url.clone();
        if let Some(existing) = reuse_existing {
            let app_for_reuse = self.app.clone();
            let _ = self.app.run_on_main_thread(move || {
                let _ = existing.set_title("Kohaku");
                let _ = native::set_window_icon(&existing);
                #[cfg(target_os = "linux")]
                let policy = native::install_navigation_policy(
                    &existing,
                    origin_for_policy.clone(),
                    setup_for_reuse,
                    app_for_reuse.clone(),
                )
                .and_then(|()| native::allow_gateway_origin(&app_for_reuse, origin_for_policy));
                #[cfg(target_os = "macos")]
                let policy = native::allow_gateway_origin(&app_for_reuse, origin_for_policy);
                if policy.is_err() {
                    let _ = sender.send(Err("navigation_policy_install_failed".to_owned()));
                    return;
                }
                if existing.navigate(chat_url).is_err() {
                    native::clear_gateway_origin(&app_for_reuse);
                    let _ = sender.send(Err("chat_window_unavailable".to_owned()));
                    return;
                }
                let _ = sender.send(Ok(()));
            });
        } else {
            #[cfg(target_os = "macos")]
            return Err("chat_window_unavailable".to_owned());
            #[cfg(target_os = "linux")]
            {
                let app_for_create = self.app.clone();
                let shared_for_event = self.shared.clone();
                let shared_for_flag = self.shared.clone();
                let setup_for_policy = setup_url.clone();
                let target_origin = origin.clone();
                let _ = self.app.run_on_main_thread(move || {
                    let builder = WebviewWindowBuilder::new(
                        &app_for_create,
                        "chat",
                        WebviewUrl::External(chat_url),
                    )
                    .title("Kohaku")
                    // Default only: the window-state plugin applies the saved size
                    // when this window becomes ready.
                    .inner_size(1120.0, 780.0)
                    .visible(window_was_open)
                    .focused(false)
                    .data_directory(data_directory)
                    .on_navigation({
                        let selected = target_origin.clone();
                        let setup = setup_for_policy.clone();
                        move |target| native::navigation_allowed(target, &selected, setup.as_ref())
                    })
                    .on_new_window(|_url, _features| native::new_window_response());
                    let chat = match builder.build() {
                        Ok(chat) => chat,
                        Err(_) => {
                            let _ = sender.send(Err("chat_window_unavailable".to_owned()));
                            return;
                        }
                    };
                    let _ = native::set_window_icon(&chat);
                    if native::install_navigation_policy(
                        &chat,
                        origin_for_policy.clone(),
                        setup_for_policy,
                        app_for_create.clone(),
                    )
                    .and_then(|()| native::allow_gateway_origin(&app_for_create, origin_for_policy))
                    .is_err()
                    {
                        let _ = chat.destroy();
                        let _ = sender.send(Err("navigation_policy_install_failed".to_owned()));
                        return;
                    }
                    let _ = crate::microphone::install(&chat);
                    let _ = crate::rendering::install(&chat);
                    native::install_hide_on_close(&app_for_create, shared_for_event, &chat);
                    shared_for_flag.set_window_open(window_was_open);
                    let _ = sender.send(Ok(()));
                });
            }
        }
        receiver
            .recv_timeout(Duration::from_secs(5))
            .map_err(|_| "chat_window_unavailable".to_owned())??;
        self.chat_origin = Some(origin);
        self.publish("running", "gateway_ready");
        Ok(())
    }

    fn apply_lifecycle(&mut self, result: LifecycleResult) {
        if !valid_code(&result.code) {
            self.publish("unavailable", "protocol_invalid");
            return;
        }
        let Some(state) = allowed_state(&result.state) else {
            self.publish("unavailable", "protocol_invalid");
            return;
        };
        if let Some(handle) = &result.handle {
            if handle.is_empty() || handle.len() > 2048 || handle.chars().any(char::is_control) {
                self.publish("unavailable", "protocol_invalid");
                return;
            }
            if self.handle.as_ref().is_some_and(|known| known != handle) {
                self.admission_unknown = true;
                self.publish("unavailable", "gateway_identity_mismatch");
                return;
            }
            self.handle = Some(handle.clone());
        } else if self.handle.is_some() || state != "stopped" {
            self.publish("unavailable", "gateway_identity_unavailable");
            return;
        }
        if state != "unavailable" {
            // A definitive answer ends any run of transient status failures.
            self.status_health.reset();
        }
        match state {
            "running" => {
                let Some(origin) = result.origin.as_deref() else {
                    self.publish("unavailable", "gateway_origin_mismatch");
                    return;
                };
                match parse_loopback_origin(origin) {
                    Ok(origin) => self.origin = Some(origin),
                    Err(code) => {
                        self.publish("unavailable", &code);
                        return;
                    }
                }
                self.admission_pending = false;
                self.admission_unknown = false;
                self.uncertain_stop = false;
                self.readiness_deadline = None;
                if self.shared.quit_requested.load(Ordering::Acquire) {
                    self.publish("stopping", "gateway_stopping");
                    return;
                }
                // Returning from any non-running state (startup, or a sustained
                // outage of a managed or attached gateway) brings the chat back.
                // When the window still shows chat, load_chat only wakes the
                // page's WebSocket client and never navigates away from drafts.
                if self.shared.snapshot().state != "running" {
                    self.load_chat_when_ready = true;
                }
                self.publish("running", &result.code);
                if self.load_chat_when_ready && !self.shared.quit_requested.load(Ordering::Acquire) {
                    if self.load_chat().is_ok() {
                        self.load_chat_when_ready = false;
                    } else {
                        self.publish("unavailable", "gateway_bootstrap_failed");
                    }
                }
            }
            "stopped" => {
                if self.handle.is_none() {
                    self.admission_unknown = true;
                    self.publish("unavailable", "gateway_identity_unavailable");
                    return;
                }
                self.handle = None;
                self.origin = None;
                self.admission_pending = false;
                self.admission_unknown = false;
                self.uncertain_stop = false;
                self.readiness_deadline = None;
                self.shared.release_admission();
                self.publish("stopped", &result.code);
            }
            other => {
                if state == "starting" {
                    self.admission_pending = false;
                    self.admission_unknown = false;
                    if self.readiness_deadline.is_none() {
                        self.readiness_deadline = Some(Instant::now() + Duration::from_secs(30));
                    }
                }
                if self.shared.quit_requested.load(Ordering::Acquire) {
                    self.publish("stopping", "gateway_stopping");
                } else {
                    self.publish(other, &result.code);
                }
            }
        }
        if let Ok(mut snapshot) = self.shared.snapshot.write() {
            snapshot.effective_workspace = self.effective_workspace.clone();
        }
    }

    fn mark_selection(&self, preferences: &Preferences, state: &str, code: &str) {
        let mut snapshot = self.shared.snapshot();
        snapshot.state = state.to_owned();
        snapshot.code = code.to_owned();
        snapshot.selected_config = Some(preferences.config_path.clone());
        snapshot.selected_interpreter = Some(preferences.interpreter_path.clone());
        snapshot.selected_workspace = preferences.workspace.clone();
        snapshot.effective_workspace = self.effective_workspace.clone();
        snapshot.selection_locked = true;
        snapshot.admission_pending = true;
        snapshot.admission_unknown = false;
        snapshot.stop_unconfirmed = false;
        snapshot.retry_allowed = false;
        self.shared.replace_snapshot(snapshot);
    }

    fn change_selection(&mut self) -> Result<(), String> {
        if self.is_selection_locked() {
            return Err("gateway_conflict".to_owned());
        }
        preferences::remove().map_err(str::to_owned)?;
        if let Some(mut adapter) = self.adapter.take() {
            adapter.shutdown();
        }
        self.preferences = None;
        self.chat_origin = None;
        self.effective_workspace = None;
        self.status_health.reset();
        self.shared.release_admission();
        let mut snapshot = Snapshot::empty();
        snapshot.tray_available = self.shared.tray_available();
        self.shared.replace_snapshot(snapshot);
        native::return_to_setup(&self.app, &self.shared);
        Ok(())
    }

    fn advance(&mut self) {
        self.advance_start_response();
        self.advance_stop_response();

        let now = Instant::now();
        if self.pending_start.is_none()
            && self.pending_stop.is_none()
            && !self.shared.quit_requested.load(Ordering::Acquire)
            && !self.uncertain_stop
            && self.handle.is_some()
            && now.duration_since(self.last_status_poll) >= self.status_health.poll_interval()
        {
            self.poll_known_status();
        }

        self.advance_quit();
        if self.quit_deadline.is_some_and(|deadline| now >= deadline) && !self.quit_ui_expired {
            self.quit_ui_expired = true;
            if self.shared.quit_requested.load(Ordering::Acquire) && !self.exit_requested {
                self.publish("unavailable", "stop_unconfirmed");
                // Fedora retains its explicit Quit failure recovery window.
                #[cfg(target_os = "linux")]
                if self.shared.window_open() {
                    native::open_setup(&self.app, &self.shared);
                }
            }
        }
        if self.readiness_deadline.is_some_and(|deadline| now >= deadline)
            && self.handle.is_some()
            && !self.shared.quit_requested.load(Ordering::Acquire)
        {
            self.readiness_deadline = None;
            self.publish("unavailable", "gateway_unavailable");
        }
    }

    fn advance_start_response(&mut self) {
        let Some(pending) = self.pending_start else {
            return;
        };
        if self.admission_pending && Instant::now() >= pending.deadline {
            self.admission_pending = false;
            self.admission_unknown = true;
            self.publish("unavailable", "stop_unconfirmed");
        }
        let response = match self.adapter.as_mut() {
            Some(adapter) => adapter.poll_lifecycle(pending),
            None => Err(crate::protocol::AdapterFailure("adapter_unavailable".to_owned())),
        };
        match response {
            Ok(None) => {}
            Ok(Some(result)) => {
                self.pending_start = None;
                self.admission_pending = false;
                if is_start_conflict(&result) {
                    self.admission_unknown = false;
                    self.shared.release_admission();
                    // A CLI gateway could have claimed the profile since our
                    // first attach check. Recheck without starting anything.
                    if !self.shared.quit_requested.load(Ordering::Acquire) {
                        match self.connect_foreground() {
                            Ok(true) => return,
                            Ok(false) => {}
                            Err(code) => {
                                self.adapter.take();
                                self.publish("unavailable", &code);
                                return;
                            }
                        }
                    }
                    self.publish("unavailable", &result.code);
                    return;
                }
                if captured_start_handle(&result).is_none() {
                    self.admission_unknown = true;
                    self.publish("unavailable", "stop_unconfirmed");
                    return;
                }
                self.admission_unknown = false;
                self.apply_lifecycle(result);
                if self.shared.quit_requested.load(Ordering::Acquire) {
                    self.load_chat_when_ready = false;
                    self.advance_quit();
                }
            }
            Err(_error) => {
                self.pending_start = None;
                self.admission_pending = false;
                self.admission_unknown = true;
                self.publish("unavailable", "stop_unconfirmed");
            }
        }
    }

    fn advance_stop_response(&mut self) {
        let Some(pending) = self.pending_stop else {
            return;
        };
        let response = match self.adapter.as_mut() {
            Some(adapter) => adapter.poll_lifecycle(pending),
            None => Err(crate::protocol::AdapterFailure("adapter_unavailable".to_owned())),
        };
        match response {
            Ok(None) => {
                if Instant::now() >= pending.deadline {
                    self.uncertain_stop = true;
                    self.publish("unavailable", "stop_unconfirmed");
                }
            }
            Ok(Some(result)) => {
                self.pending_stop = None;
                let expected = self.stop_handle.as_deref();
                if expected.is_none_or(|handle| !is_bound_lifecycle(&result, handle)) {
                    self.uncertain_stop = true;
                    self.publish("unavailable", "stop_unconfirmed");
                    return;
                }
                if result.state == "stopped" {
                    self.handle = None;
                    self.stop_handle = None;
                    self.uncertain_stop = false;
                    self.admission_unknown = false;
                    self.readiness_deadline = None;
                    if self.shared.quit_requested.load(Ordering::Acquire) {
                        self.exit_after_quit();
                    } else {
                        self.publish("stopped", "gateway_stopped");
                    }
                } else {
                    self.apply_lifecycle(result);
                    self.uncertain_stop = true;
                    self.publish("unavailable", "stop_unconfirmed");
                }
            }
            Err(_error) => {
                self.pending_stop = None;
                self.uncertain_stop = true;
                self.adapter.take();
                self.publish("unavailable", "stop_unconfirmed");
            }
        }
    }

    fn poll_known_status(&mut self) {
        self.last_status_poll = Instant::now();
        let Some(handle) = self.handle.clone() else {
            return;
        };
        // An adapter crash or timeout is not the same as a gateway exit. For
        // both desktop-managed and attached gateways, recreate the private
        // adapter pipe using the same saved profile and ask again.
        if let Err(code) = self.ensure_adapter() {
            self.record_status_failure(None, &code);
            return;
        }
        let result = self
            .adapter
            .as_mut()
            .expect("adapter initialized")
            .status(&handle);
        match result {
            Ok(result) if is_transient_status(&result, &handle) => {
                let code = result.code.clone();
                self.record_status_failure(Some(result), &code);
            }
            Ok(result) => self.apply_lifecycle(result),
            Err(error) => {
                // The pipe may still owe a late response; never reuse it.
                self.adapter.take();
                self.record_status_failure(None, &error.0);
            }
        }
    }

    /// Publish a failed poll only once it is a sustained outage. Until then the
    /// last published state (normally "running") stays in place, so the tray,
    /// the chat window, and activation of the app are not disturbed by a blip.
    fn record_status_failure(&mut self, result: Option<LifecycleResult>, code: &str) {
        if !self.status_health.record_failure() {
            return;
        }
        match result {
            Some(result) => self.apply_lifecycle(result),
            None => self.publish("unavailable", code),
        }
    }

    fn advance_quit(&mut self) {
        if !self.shared.quit_requested.load(Ordering::Acquire) || self.exit_requested {
            return;
        }
        if self.admission_unknown {
            self.publish("unavailable", "stop_unconfirmed");
            return;
        }
        if self.pending_start.is_some() || self.admission_pending || self.pending_stop.is_some() {
            if self.pending_start.is_some() || self.admission_pending {
                self.publish("stopping", "gateway_stopping");
            }
            return;
        }
        if self.uncertain_stop {
            self.publish("unavailable", "stop_unconfirmed");
            return;
        }
        let Some(handle) = managed_stop_handle(self.handle.as_deref()).map(str::to_owned) else {
            self.exit_after_quit();
            return;
        };
        if self.adapter.is_none() {
            if let Err(code) = self.ensure_adapter() {
                self.uncertain_stop = true;
                self.stop_handle = Some(handle);
                self.publish("unavailable", &code);
                return;
            }
        }
        let Some(adapter) = self.adapter.as_mut() else {
            self.uncertain_stop = true;
            self.stop_handle = Some(handle);
            self.publish("unavailable", "stop_unconfirmed");
            return;
        };
        let deadline = Instant::now() + Duration::from_secs(25);
        match adapter.dispatch_stop_until(&handle, deadline) {
            Ok(pending) => {
                self.pending_stop = Some(pending);
                self.stop_handle = Some(handle);
                self.publish("stopping", "gateway_stopping");
            }
            Err(BeginFailure::DispatchUncertain(pending, _error)) => {
                self.pending_stop = Some(pending);
                self.stop_handle = Some(handle);
                self.uncertain_stop = true;
                self.publish("stopping", "gateway_stopping");
            }
            Err(BeginFailure::BeforeDispatch(_error)) => {
                self.uncertain_stop = true;
                self.stop_handle = Some(handle);
                self.publish("unavailable", "stop_unconfirmed");
            }
        }
    }

    fn is_selection_locked(&self) -> bool {
        self.handle.is_some()
            || self.pending_start.is_some()
            || self.admission_pending
            || self.admission_unknown
            || self.pending_stop.is_some()
            || self.uncertain_stop
            || self.shared.quit_requested.load(Ordering::Acquire)
    }

    fn publish(&self, state: &str, code: &str) {
        let mut snapshot = self.shared.snapshot();
        snapshot.state = state.to_owned();
        snapshot.code = code.to_owned();
        snapshot.selection_locked = self.is_selection_locked();
        snapshot.admission_pending = self.admission_pending || self.pending_start.is_some();
        snapshot.admission_unknown = self.admission_unknown;
        snapshot.stop_unconfirmed =
            self.admission_unknown || self.uncertain_stop || self.quit_ui_expired;
        snapshot.retry_allowed = self.preferences.is_some()
            && self.pending_start.is_none()
            && self.pending_stop.is_none()
            && !self.admission_pending
            && !self.admission_unknown
            && (if self.shared.quit_requested.load(Ordering::Acquire) {
                self.uncertain_stop
            } else {
                state == "unavailable" || state == "stopped"
            });
        snapshot.effective_workspace = self.effective_workspace.clone();
        self.shared.replace_snapshot(snapshot);
    }

    fn exit_after_quit(&mut self) {
        if let Some(mut adapter) = self.adapter.take() {
            adapter.shutdown();
        }
        self.shared.busy.store(false, Ordering::Release);
        self.shared.quit_queued.store(false, Ordering::Release);
        self.exit_requested = true;
        let _ = self.app.run_on_main_thread({
            let app = self.app.clone();
            move || app.exit(0)
        });
    }
}

fn normalize_selection(mut value: Preferences) -> Result<Preferences, String> {
    value.validate().map_err(str::to_owned)?;
    let config = Path::new(&value.config_path);
    let create_default = preferences::missing_default_config(config);
    if !create_default {
        let config = fs::canonicalize(config).map_err(|_| "config_invalid".to_owned())?;
        if !config.is_file() {
            return Err("config_invalid".to_owned());
        }
        value.config_path = config.to_string_lossy().into_owned();
    }
    if let Some(workspace) = &value.workspace {
        if Path::new(workspace).exists() {
            value.workspace = Some(
                fs::canonicalize(workspace)
                    .map_err(|_| "workspace_invalid".to_owned())?
                    .to_string_lossy()
                    .into_owned(),
            );
        }
    }
    Ok(value)
}

fn allowed_state(state: &str) -> Option<&'static str> {
    match state {
        "starting" => Some("starting"),
        "running" => Some("running"),
        "unavailable" => Some("unavailable"),
        "stopped" => Some("stopped"),
        _ => None,
    }
}

fn valid_code(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value.as_bytes()[0].is_ascii_lowercase()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
}

fn valid_handle(value: &str) -> bool {
    !value.is_empty() && value.len() <= 2048 && !value.chars().any(char::is_control)
}

fn captured_start_handle(result: &LifecycleResult) -> Option<&str> {
    if !valid_code(&result.code) || allowed_state(&result.state).is_none() {
        return None;
    }
    result.handle.as_deref().filter(|handle| valid_handle(handle))
}

fn is_start_conflict(result: &LifecycleResult) -> bool {
    result.state == "unavailable" && result.handle.is_none()
        && matches!(result.code.as_str(),
            "gateway_identity_conflict" | "gateway_listener_conflict" | "gateway_selector_conflict")
}

fn managed_stop_handle(handle: Option<&str>) -> Option<&str> {
    handle.filter(|handle| *handle != FOREGROUND_CONNECTION_HANDLE)
}

fn confirms_stopped(result: &LifecycleResult, original_handle: &str) -> bool {
    result.state == "stopped" && is_bound_lifecycle(result, original_handle)
}

fn is_bound_lifecycle(result: &LifecycleResult, original_handle: &str) -> bool {
    valid_code(&result.code)
        && allowed_state(&result.state).is_some()
        && result.handle.as_deref() == Some(original_handle)
}

fn parse_loopback_origin(value: &str) -> Result<Url, String> {
    let url = Url::parse(value).map_err(|_| "gateway_origin_mismatch".to_owned())?;
    if url.scheme() != "http"
        || url.username() != ""
        || url.password().is_some()
        || url.path() != "/"
        || url.query().is_some()
        || url.fragment().is_some()
        || !url.host().is_some_and(|host| match host {
            Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
            Host::Ipv4(address) => address.is_loopback(),
            Host::Ipv6(address) => address.is_loopback(),
        })
        || url.port_or_known_default().is_none()
    {
        return Err("gateway_origin_mismatch".to_owned());
    }
    Ok(url)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_origin_is_loopback_only_and_exact_http() {
        assert!(parse_loopback_origin("http://127.0.0.1:8765/").is_ok());
        assert!(parse_loopback_origin("http://[::1]:8765/").is_ok());
        assert!(parse_loopback_origin("http://localhost:8765/").is_ok());
        assert!(parse_loopback_origin("https://127.0.0.1:8765/").is_err());
        assert!(parse_loopback_origin("http://example.invalid:8765/").is_err());
        assert!(parse_loopback_origin("http://user:pass@127.0.0.1:8765/").is_err());
        assert!(parse_loopback_origin("http://127.0.0.1:8765/path").is_err());
    }

    #[test]
    fn quit_latch_prevents_a_start_after_quit_and_survives_late_admission() {
        let gate = AdmissionGate::default();
        gate.latch_quit();
        assert!(!gate.try_begin());

        let racing = AdmissionGate::default();
        assert!(racing.try_begin());
        racing.latch_quit();
        racing.release_if_pending();
        assert_eq!(racing.state(), 2);
        assert!(!racing.try_begin());
    }

    #[test]
    fn initial_start_response_must_carry_a_valid_identity() {
        let mut result = LifecycleResult {
            state: "starting".to_owned(),
            code: "gateway_starting".to_owned(),
            origin: None,
            handle: None,
        };
        assert!(captured_start_handle(&result).is_none());

        result.handle = Some("process-birth-selector-fingerprint".to_owned());
        assert_eq!(captured_start_handle(&result), result.handle.as_deref());
        result.handle = Some("bad\nhandle".to_owned());
        assert!(captured_start_handle(&result).is_none());
    }

    #[test]
    fn quit_confirmation_requires_the_original_handle() {
        let result = LifecycleResult {
            state: "stopped".to_owned(),
            code: "gateway_stopped".to_owned(),
            origin: None,
            handle: Some("original".to_owned()),
        };
        assert!(confirms_stopped(&result, "original"));
        assert!(!confirms_stopped(&result, "replacement"));
    }

    #[test]
    fn foreground_connection_does_not_have_stop_authority() {
        assert!(managed_stop_handle(None).is_none());
        assert!(managed_stop_handle(Some(FOREGROUND_CONNECTION_HANDLE)).is_none());
        assert_eq!(managed_stop_handle(Some("managed-handle")), Some("managed-handle"));
    }

    #[test]
    fn only_unowned_start_conflicts_can_retry_attachment() {
        let mut result = LifecycleResult {
            state: "unavailable".to_owned(),
            code: "gateway_identity_conflict".to_owned(),
            origin: None,
            handle: None,
        };
        assert!(is_start_conflict(&result));
        result.handle = Some("maybe-owned".to_owned());
        assert!(!is_start_conflict(&result));
        result.handle = None;
        result.code = "gateway_start_failed".to_owned();
        assert!(!is_start_conflict(&result));
    }

    #[test]
    fn a_single_failed_poll_is_not_published() {
        let mut health = StatusHealth::default();
        for _ in 1..STATUS_FAILURE_THRESHOLD {
            assert!(!health.record_failure());
        }
        assert!(health.record_failure());
        // A sustained outage keeps publishing so the failure code stays current.
        assert!(health.record_failure());
    }

    #[test]
    fn a_definitive_status_resets_the_failure_run() {
        let mut health = StatusHealth::default();
        assert!(!health.record_failure());
        assert!(!health.record_failure());
        health.reset();
        for _ in 1..STATUS_FAILURE_THRESHOLD {
            assert!(!health.record_failure());
        }
    }

    #[test]
    fn status_polling_backs_off_while_failing_and_recovers() {
        let mut health = StatusHealth::default();
        assert_eq!(health.poll_interval(), STATUS_POLL_INTERVAL);
        health.record_failure();
        assert_eq!(health.poll_interval(), Duration::from_secs(1));
        health.record_failure();
        assert_eq!(health.poll_interval(), Duration::from_secs(2));
        health.record_failure();
        assert_eq!(health.poll_interval(), Duration::from_secs(4));
        for _ in 0..64 {
            health.record_failure();
        }
        assert_eq!(health.poll_interval(), STATUS_POLL_MAX_BACKOFF);
        health.reset();
        assert_eq!(health.poll_interval(), STATUS_POLL_INTERVAL);
    }

    #[test]
    fn only_bound_unavailable_answers_are_debounced() {
        let mut result = LifecycleResult {
            state: "unavailable".to_owned(),
            code: "gateway_unavailable".to_owned(),
            origin: None,
            handle: Some("managed-handle".to_owned()),
        };
        assert!(is_transient_status(&result, "managed-handle"));

        // Attached CLI gateways share the same debounce.
        result.handle = Some(FOREGROUND_CONNECTION_HANDLE.to_owned());
        assert!(is_transient_status(&result, FOREGROUND_CONNECTION_HANDLE));

        // An answer about another gateway is an identity change, not a blip.
        result.handle = Some("replacement".to_owned());
        assert!(!is_transient_status(&result, "managed-handle"));
        result.handle = None;
        assert!(!is_transient_status(&result, "managed-handle"));

        // A confirmed stop or a malformed code is applied immediately.
        result.handle = Some("managed-handle".to_owned());
        result.state = "stopped".to_owned();
        assert!(!is_transient_status(&result, "managed-handle"));
        result.state = "unavailable".to_owned();
        result.code = "Bad Code".to_owned();
        assert!(!is_transient_status(&result, "managed-handle"));
    }
}
