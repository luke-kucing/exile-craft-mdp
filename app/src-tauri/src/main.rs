#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use exile_craft_mdp::data::spec::CraftSpec;
use exile_craft_mdp::service::{
    BaseItemCatalogEntry, BaseModsResponse, CompileGoalRequest, CompileGoalResponse, CraftService,
    EmulateAutoRunRequest, EmulateAutoRunResponse, EmulateInitRequest, EmulateResponse,
    EmulateStepRequest, InspectClipboardRequest, InspectClipboardResponse, NextRequest,
    NextResponse, PresetSummary, PriceSnapshot, ProfitScanRequest, ProfitScanResponse,
    SolveRequest, SolveResponse, SyncPricesRequest, TradeSearchRequest, TradeSearchResponse,
    WasmDatasetBundle,
};
use serde::Serialize;
use tauri::{AppHandle, Emitter, Manager, State};
use tauri_plugin_clipboard_manager::ClipboardExt;
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};

struct DesktopState {
    svc: Arc<CraftService>,
    watch_clipboard: Arc<AtomicBool>,
    active_preset_id: Arc<Mutex<Option<String>>>,
    scan_cancel_tokens: Arc<Mutex<Vec<Arc<AtomicBool>>>>,
}

#[derive(Debug, Clone, Serialize)]
struct OverlayStatus {
    visible: bool,
    watching_clipboard: bool,
    active_preset_id: Option<String>,
    hotkeys: Vec<String>,
}

fn looks_like_poe_item(text: &str) -> bool {
    let trimmed = text.trim();
    trimmed.contains("--------")
        && (trimmed.contains("Item Class:") || trimmed.contains("Rarity:"))
}

#[tauri::command]
async fn get_presets(state: State<'_, DesktopState>) -> Result<Vec<PresetSummary>, String> {
    let svc = Arc::clone(&state.svc);
    tokio::task::spawn_blocking(move || svc.list_presets())
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
async fn get_bases(state: State<'_, DesktopState>) -> Result<Vec<BaseItemCatalogEntry>, String> {
    let svc = Arc::clone(&state.svc);
    tokio::task::spawn_blocking(move || svc.list_bases())
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
async fn inspect_base_mods(
    state: State<'_, DesktopState>,
    base_item: String,
    ilvl: u32,
    repoe_dir: Option<String>,
) -> Result<BaseModsResponse, String> {
    let svc = Arc::clone(&state.svc);
    tokio::task::spawn_blocking(move || {
        svc.inspect_base_mods(&base_item, ilvl, repoe_dir.as_deref())
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
fn get_prices(state: State<'_, DesktopState>) -> PriceSnapshot {
    state.svc.get_prices()
}

#[tauri::command]
fn update_price(
    state: State<'_, DesktopState>,
    key: String,
    value: f64,
) -> Result<PriceSnapshot, String> {
    state
        .svc
        .update_price(&key, value)
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
async fn sync_live_prices(
    state: State<'_, DesktopState>,
    req: SyncPricesRequest,
) -> Result<PriceSnapshot, String> {
    let svc = Arc::clone(&state.svc);
    tokio::task::spawn_blocking(move || svc.sync_live_prices(&req))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
async fn solve_craft(
    state: State<'_, DesktopState>,
    req: SolveRequest,
) -> Result<SolveResponse, String> {
    let svc = Arc::clone(&state.svc);
    tokio::task::spawn_blocking(move || svc.solve(&req))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
async fn advise_next(
    state: State<'_, DesktopState>,
    req: NextRequest,
) -> Result<NextResponse, String> {
    let svc = Arc::clone(&state.svc);
    tokio::task::spawn_blocking(move || svc.advise_next(&req))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
async fn emulate_init(
    state: State<'_, DesktopState>,
    req: EmulateInitRequest,
) -> Result<EmulateResponse, String> {
    let svc = Arc::clone(&state.svc);
    tokio::task::spawn_blocking(move || svc.emulate_init(&req))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
async fn emulate_step(
    state: State<'_, DesktopState>,
    req: EmulateStepRequest,
) -> Result<EmulateResponse, String> {
    let svc = Arc::clone(&state.svc);
    tokio::task::spawn_blocking(move || svc.emulate_step(&req))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
async fn emulate_auto_run(
    state: State<'_, DesktopState>,
    req: EmulateAutoRunRequest,
) -> Result<EmulateAutoRunResponse, String> {
    let svc = Arc::clone(&state.svc);
    tokio::task::spawn_blocking(move || svc.emulate_auto_run(&req))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
async fn compile_natural_goal(
    state: State<'_, DesktopState>,
    req: CompileGoalRequest,
) -> Result<CompileGoalResponse, String> {
    let svc = Arc::clone(&state.svc);
    tokio::task::spawn_blocking(move || svc.compile_natural_goal(&req))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
async fn create_trade_search_link(
    state: State<'_, DesktopState>,
    req: TradeSearchRequest,
) -> Result<TradeSearchResponse, String> {
    let svc = Arc::clone(&state.svc);
    tokio::task::spawn_blocking(move || svc.create_trade_search_link(&req))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
async fn get_wasm_dataset_bundle(
    state: State<'_, DesktopState>,
    repoe_dir: Option<String>,
) -> Result<WasmDatasetBundle, String> {
    let svc = Arc::clone(&state.svc);
    tokio::task::spawn_blocking(move || svc.wasm_dataset_bundle(repoe_dir.as_deref()))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
async fn inspect_clipboard_item(
    state: State<'_, DesktopState>,
    req: InspectClipboardRequest,
) -> Result<InspectClipboardResponse, String> {
    let svc = Arc::clone(&state.svc);
    tokio::task::spawn_blocking(move || svc.inspect_clipboard_item(&req.item_text))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
fn cancel_profit_scan(state: State<'_, DesktopState>) -> Result<(), String> {
    let mut tokens = state.scan_cancel_tokens.lock().unwrap();
    for tok in tokens.drain(..) {
        tok.store(true, Ordering::Relaxed);
    }
    Ok(())
}

#[tauri::command]
async fn profit_scan(
    state: State<'_, DesktopState>,
    req: ProfitScanRequest,
) -> Result<ProfitScanResponse, String> {
    let svc = Arc::clone(&state.svc);
    let cancel = Arc::new(AtomicBool::new(false));
    state
        .scan_cancel_tokens
        .lock()
        .unwrap()
        .push(Arc::clone(&cancel));
    let res = tokio::task::spawn_blocking(move || {
        let _guard = exile_craft_mdp::solver::cancel::CancelGuard::enter(Some(cancel));
        svc.profit_scan(&req)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| format!("{e:#}"));
    res
}

#[tauri::command]
fn spec_to_toml(state: State<'_, DesktopState>, spec: CraftSpec) -> Result<String, String> {
    state.svc.spec_to_toml(&spec).map_err(|e| format!("{e:#}"))
}

#[tauri::command]
fn spec_from_toml(state: State<'_, DesktopState>, toml: String) -> Result<CraftSpec, String> {
    state
        .svc
        .spec_from_toml(&toml)
        .map_err(|e| format!("{e:#}"))
}

#[tauri::command]
fn toggle_overlay(app: AppHandle) -> Result<bool, String> {
    let Some(win) = app.get_webview_window("overlay") else {
        return Err("overlay window not found".into());
    };
    let currently_visible = win.is_visible().unwrap_or(false);
    if currently_visible {
        win.hide().map_err(|e| e.to_string())?;
        Ok(false)
    } else {
        win.show().map_err(|e| e.to_string())?;
        let _ = win.set_always_on_top(true);
        Ok(true)
    }
}

#[tauri::command]
fn set_overlay_clickthrough(app: AppHandle, ignore: bool) -> Result<(), String> {
    let Some(win) = app.get_webview_window("overlay") else {
        return Err("overlay window not found".into());
    };
    win.set_ignore_cursor_events(ignore)
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn set_active_preset(
    app: AppHandle,
    state: State<'_, DesktopState>,
    preset_id: String,
) -> Result<(), String> {
    *state.active_preset_id.lock().unwrap() = Some(preset_id.clone());
    let _ = app.emit("active-preset-changed", preset_id);
    Ok(())
}

#[tauri::command]
fn set_clipboard_watch(
    state: State<'_, DesktopState>,
    enabled: bool,
) -> Result<bool, String> {
    state.watch_clipboard.store(enabled, Ordering::Relaxed);
    Ok(enabled)
}

#[tauri::command]
fn get_overlay_status(app: AppHandle, state: State<'_, DesktopState>) -> OverlayStatus {
    let visible = app
        .get_webview_window("overlay")
        .and_then(|w| w.is_visible().ok())
        .unwrap_or(false);
    OverlayStatus {
        visible,
        watching_clipboard: state.watch_clipboard.load(Ordering::Relaxed),
        active_preset_id: state.active_preset_id.lock().unwrap().clone(),
        hotkeys: vec![
            "CmdOrCtrl+Shift+D — Toggle Overlay HUD".into(),
            "CmdOrCtrl+Shift+E — Read Clipboard Item into Overlay".into(),
        ],
    }
}

#[tauri::command]
fn read_system_clipboard(app: AppHandle) -> Result<String, String> {
    app.clipboard().read_text().map_err(|e| e.to_string())
}

#[tauri::command]
fn open_external_url(url: String) -> Result<(), String> {
    let trimmed = url.trim();
    if !(trimmed.starts_with("https://") || trimmed.starts_with("http://")) {
        return Err("Only http(s) URLs can be opened externally".into());
    }
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        std::process::Command::new("cmd")
            .args(["/C", "start", "", trimmed])
            .creation_flags(0x0800_0000)
            .spawn()
            .map_err(|e| format!("Failed to open browser: {e}"))?;
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open")
            .arg(trimmed)
            .spawn()
            .map_err(|e| format!("Failed to open browser: {e}"))?;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        std::process::Command::new("xdg-open")
            .arg(trimmed)
            .spawn()
            .map_err(|e| format!("Failed to open browser: {e}"))?;
    }
    Ok(())
}

fn push_clipboard_to_windows(app: &AppHandle, show_overlay: bool) {
    if let Ok(text) = app.clipboard().read_text() {
        if !text.trim().is_empty() {
            let _ = app.emit("clipboard-item", text);
            if show_overlay {
                if let Some(win) = app.get_webview_window("overlay") {
                    let _ = win.show();
                    let _ = win.set_always_on_top(true);
                }
            }
        }
    }
}

fn resolve_tauri_root(app: &tauri::App) -> std::path::PathBuf {
    if let Ok(res_dir) = app.path().resource_dir() {
        for cand in [res_dir.join("resources"), res_dir.clone()] {
            if cand.join("examples").is_dir() && cand.join("data").is_dir() {
                return cand;
            }
        }
    }
    CraftService::discover_root()
}

fn main() {
    let watch_clipboard = Arc::new(AtomicBool::new(true));
    let last_clip = Arc::new(Mutex::new(String::new()));
    let active_preset_id = Arc::new(Mutex::new(None));

    let watch_bg = Arc::clone(&watch_clipboard);
    let last_bg = Arc::clone(&last_clip);

    tauri::Builder::default()
        .plugin(tauri_plugin_clipboard_manager::init())
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .plugin(tauri_plugin_process::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .setup(move |app| {
            let root_dir = resolve_tauri_root(app);
            let svc = Arc::new(
                CraftService::new(root_dir).expect("failed to initialize ExileCraft CraftService"),
            );
            app.manage(DesktopState {
                svc,
                watch_clipboard,
                active_preset_id,
                scan_cancel_tokens: Arc::new(Mutex::new(Vec::new())),
            });
            // Register cross-platform hotkeys (Windows + macOS).
            let handle_toggle = app.handle().clone();
            let _ = app.global_shortcut().on_shortcut(
                "CmdOrCtrl+Shift+D",
                move |_app, _shortcut, event| {
                    if event.state() == ShortcutState::Pressed {
                        if let Some(win) = handle_toggle.get_webview_window("overlay") {
                            let vis = win.is_visible().unwrap_or(false);
                            if vis {
                                let _ = win.hide();
                            } else {
                                let _ = win.show();
                                let _ = win.set_always_on_top(true);
                            }
                        }
                    }
                },
            );

            let handle_eval = app.handle().clone();
            let _ = app.global_shortcut().on_shortcut(
                "CmdOrCtrl+Shift+E",
                move |_app, _shortcut, event| {
                    if event.state() == ShortcutState::Pressed {
                        push_clipboard_to_windows(&handle_eval, true);
                    }
                },
            );

            // Background PoE Ctrl+C clipboard watcher (400ms poll when enabled).
            let handle_watch = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                let mut ticker = tokio::time::interval(Duration::from_millis(400));
                loop {
                    ticker.tick().await;
                    if !watch_bg.load(Ordering::Relaxed) {
                        continue;
                    }
                    if let Ok(text) = handle_watch.clipboard().read_text() {
                        if looks_like_poe_item(&text) {
                            let mut prev = last_bg.lock().unwrap();
                            if *prev != text {
                                *prev = text.clone();
                                drop(prev);
                                let _ = handle_watch.emit("clipboard-item", text);
                            }
                        }
                    }
                }
            });

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            get_presets,
            get_bases,
            inspect_base_mods,
            get_prices,
            update_price,
            sync_live_prices,
            solve_craft,
            inspect_clipboard_item,
            advise_next,
            emulate_init,
            emulate_step,
            emulate_auto_run,
            compile_natural_goal,
            create_trade_search_link,
            get_wasm_dataset_bundle,
            profit_scan,
            cancel_profit_scan,
            spec_to_toml,
            spec_from_toml,
            toggle_overlay,
            set_overlay_clickthrough,
            set_active_preset,
            set_clipboard_watch,
            get_overlay_status,
            read_system_clipboard,
            open_external_url,
        ])
        .run(tauri::generate_context!())
        .expect("error while running ExileCraft Studio");
}
