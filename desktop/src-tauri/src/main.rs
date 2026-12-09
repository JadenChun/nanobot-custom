use std::{
    env,
    sync::{mpsc::Receiver, Arc},
    time::Duration,
};

use kohaku_desktop::{
    controller::{self, Shared, Snapshot},
    microphone,
    native::{self, HostStart},
    preferences::{self, Preferences},
};
#[cfg(target_os = "linux")]
use kohaku_desktop::rendering;
use serde_json::Value;
use tauri::{webview::PageLoadEvent, AppHandle, Manager, State, Wry};
use tauri_plugin_dialog::DialogExt;

const INSTALL_MANIFEST: &str = include_str!("../resources/backend-compat.json");
const OPERATION_TIMEOUT: Duration = Duration::from_secs(40);

#[tauri::command]
fn desktop_state(shared: State<'_, Arc<Shared>>) -> Snapshot {
    shared.snapshot()
}

#[tauri::command(rename_all = "camelCase")]
async fn choose_path(app: AppHandle<Wry>, kind: String) -> Result<Option<String>, String> {
    let mut dialog = app.dialog().file().set_title(match kind.as_str() {
        "config" => "Select Kohaku config",
        "python" => "Select Python interpreter",
        "workspace" => "Select workspace",
        _ => return Err("selection_invalid".to_owned()),
    });
    let selected = match kind.as_str() {
        "config" => {
            dialog = dialog.add_filter("JSON configuration", &["json"]);
            dialog.blocking_pick_file()
        }
        "python" => dialog.blocking_pick_file(),
        "workspace" => dialog.blocking_pick_folder(),
        _ => return Err("selection_invalid".to_owned()),
    };
    selected
        .map(|path| {
            path.into_path()
                .map(|path| path.to_string_lossy().into_owned())
                .map_err(|_| "selection_invalid".to_owned())
        })
        .transpose()
}

#[tauri::command(rename_all = "camelCase")]
async fn select_backend(
    shared: State<'_, Arc<Shared>>,
    config_path: String,
    interpreter_path: String,
    workspace: Option<String>,
) -> Result<Snapshot, String> {
    let receiver = shared.enqueue_select(Preferences {
        config_path,
        interpreter_path,
        workspace,
    })?;
    await_operation(receiver, OPERATION_TIMEOUT).await
}

#[tauri::command]
async fn retry_backend(shared: State<'_, Arc<Shared>>) -> Result<Snapshot, String> {
    let receiver = shared.enqueue_retry()?;
    await_operation(receiver, OPERATION_TIMEOUT).await
}

#[tauri::command]
async fn open_chat(shared: State<'_, Arc<Shared>>) -> Result<Snapshot, String> {
    let receiver = shared.enqueue_open_chat()?;
    await_operation(receiver, Duration::from_secs(8)).await
}

#[tauri::command]
async fn change_selection(shared: State<'_, Arc<Shared>>) -> Result<Snapshot, String> {
    let receiver = shared.enqueue_change_selection()?;
    await_operation(receiver, Duration::from_secs(8)).await
}

#[tauri::command]
fn quit_desktop(shared: State<'_, Arc<Shared>>) -> Snapshot {
    shared.enqueue_quit()
}

async fn await_operation(
    receiver: Receiver<Result<Snapshot, String>>,
    timeout: Duration,
) -> Result<Snapshot, String> {
    tauri::async_runtime::spawn_blocking(move || {
        receiver.recv_timeout(timeout).map_err(|error| match error {
            std::sync::mpsc::RecvTimeoutError::Timeout => "adapter_timeout".to_owned(),
            std::sync::mpsc::RecvTimeoutError::Disconnected => "desktop_unavailable".to_owned(),
        })?
    })
    .await
    .map_err(|_| "desktop_unavailable".to_owned())?
}

fn select_initial(guard: Option<&native::HostGuard>) -> Result<Option<Preferences>, &'static str> {
    match guard {
        Some(guard) if guard.instance_verified => preferences::load(),
        Some(_) => Err("singleton_guard"),
        None => Err("host_lock_unavailable"),
    }
}

fn register_commands(app: tauri::Builder<Wry>) -> tauri::Builder<Wry> {
    app.invoke_handler(tauri::generate_handler![
        desktop_state,
        choose_path,
        select_backend,
        retry_backend,
        open_chat,
        change_selection,
        quit_desktop
    ])
}

fn run() {
    let builder = register_commands(tauri::Builder::default()).on_page_load(|view, payload| {
        let app = view.app_handle();
        if payload.event() == PageLoadEvent::Finished
            && view.label() == "chat"
            && native::is_gateway_page(app, payload.url())
        {
            if let Some(window) = app.get_webview_window("chat") {
                microphone::request_on_first_chat(&window);
            }
            #[cfg(target_os = "linux")]
            rendering::show_fps_overlay_if_requested(view);
        }
    });
    #[cfg(target_os = "macos")]
    let builder = builder.on_permission_request(microphone::macos_permission);
    #[cfg(target_os = "linux")]
    let builder = builder.plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
        native::focus_existing_window(app);
    }));
    #[cfg(target_os = "macos")]
    let builder = builder.menu(native::macos_menu).on_menu_event(|app, event| {
        if event.id().as_ref() == "managed-quit" {
            if let Some(shared) = app.try_state::<Arc<Shared>>() {
                shared.inner().enqueue_quit();
            }
        }
    });
    let app = builder
        .plugin(
            tauri_plugin_opener::Builder::new()
                .open_js_links_on_click(false)
                .build(),
        )
        .plugin(tauri_plugin_dialog::init())
        // Restores each window's saved geometry as it is created (including the
        // Linux chat window rebuilt by the controller) and saves it on exit.
        .plugin(
            tauri_plugin_window_state::Builder::new()
                .with_state_flags(native::WINDOW_STATE_FLAGS)
                .build(),
        )
        .setup(|app| {
            let app_handle = app.handle().clone();
            let guard = match native::acquire_host_guard(&app_handle) {
                Ok(HostStart::Primary(guard)) => Some(guard),
                Ok(HostStart::Secondary) => {
                    app.handle().exit(0);
                    return Ok(());
                }
                Err(_) => None,
            };
            native::initialize_gateway_navigation(&app_handle);
            #[cfg(target_os = "macos")]
            native::create_setup_window(&app_handle)?;
            let initial = select_initial(guard.as_ref());
            let shared = controller::initialize(app_handle.clone(), guard, initial);
            app.manage(shared.clone());
            if let Some(window) = app.get_webview_window("chat") {
                #[cfg(target_os = "linux")]
                if let Ok(url) = window.url() {
                    shared.set_setup_url(url);
                }
                native::set_window_icon(&window)?;
                native::install_hide_on_close(&app_handle, shared.clone(), &window);
                #[cfg(target_os = "linux")]
                let _ = microphone::install(&window);
                #[cfg(target_os = "linux")]
                let _ = rendering::install(&window);
            }
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("failed to initialize Kohaku Desktop");
    app.run(|_app, _event| {
        #[cfg(target_os = "macos")]
        match _event {
            tauri::RunEvent::Reopen { .. } => native::focus_existing_window(_app),
            // Controller-driven exit has an explicit code. An attached
            // foreground gateway is not owned by Desktop.
            tauri::RunEvent::ExitRequested { code: None, api, .. } => {
                if let Some(shared) = _app.try_state::<Arc<Shared>>() {
                    api.prevent_exit();
                    shared.inner().enqueue_quit();
                }
            }
            _ => {}
        }
    });
}

fn main() {
    let mut args = env::args_os();
    let _program = args.next();
    match args.next().as_deref() {
        Some(arg) if arg == "--version" => {
            println!("kohaku-desktop {}", env!("CARGO_PKG_VERSION"));
            return;
        }
        Some(arg) if arg == "--check-install" => {
            if verify_install_manifest().is_ok() {
                println!("kohaku-desktop install metadata available");
            } else {
                eprintln!("kohaku-desktop install metadata invalid");
                std::process::exit(1);
            }
            return;
        }
        _ => {}
    }
    run();
}

fn verify_install_manifest() -> Result<(), ()> {
    let manifest: Value = serde_json::from_str(INSTALL_MANIFEST).map_err(|_| ())?;
    let protocol = manifest
        .get("protocol_version")
        .and_then(Value::as_u64)
        .ok_or(())?;
    let backend_versions = manifest
        .get("backend_versions")
        .and_then(Value::as_array)
        .ok_or(())?;
    let required_capabilities = manifest
        .get("required_capabilities")
        .and_then(Value::as_array)
        .ok_or(())?;
    if protocol != 1
        || !backend_versions
            .iter()
            .any(|version| version.as_str() == Some("0.3.0"))
        || !required_capabilities
            .iter()
            .any(|capability| capability.as_str() == Some("managed-gateway-v1"))
    {
        return Err(());
    }
    Ok(())
}
