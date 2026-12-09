//! Rendering preferences for the Linux chat webview.
//!
//! WebKit enables `PreferPageRenderingUpdatesNear60FPS` by default, so a
//! page renders at about 60 fps (or the divisor of the display rate nearest 60)
//! even on a high-refresh monitor. WebKitGTK 2.42 added a public feature API
//! that can turn the preference off. The pinned `webkit2gtk` crate predates that
//! API, so the symbols are looked up at runtime in the already-loaded WebKit
//! library; an older WebKitGTK keeps its default instead of failing to start.

#[cfg(target_os = "linux")]
use std::env;
use std::ffi::OsStr;

#[cfg(target_os = "linux")]
use gio::prelude::*;
#[cfg(target_os = "linux")]
use tauri::{webview::WebviewWindow, Webview, Wry};
#[cfg(target_os = "linux")]
use webkit2gtk::WebViewExt;

/// Set to `1` to keep WebKit's ~60 fps rendering preference (for comparison, or
/// as a fallback if a driver misbehaves at higher rates).
pub const KEEP_60FPS_ENV: &str = "KOHAKU_DESKTOP_WEBKIT_60FPS";
/// Set to `1` to show a frame-rate readout on gateway pages.
pub const FPS_OVERLAY_ENV: &str = "KOHAKU_DESKTOP_FPS_OVERLAY";

const NEAR_60FPS_FEATURE_PREFIX: &str = "PreferPageRenderingUpdatesNear60FPS";

/// Counts requestAnimationFrame callbacks and reports the rate and the longest
/// frame gap of the last second. The loop itself keeps rendering active, so it
/// is only installed on request.
#[cfg(target_os = "linux")]
const FPS_OVERLAY_SCRIPT: &str = r##"(() => {
  if (document.getElementById("kohaku-fps-overlay")) return;
  const el = document.createElement("div");
  el.id = "kohaku-fps-overlay";
  Object.assign(el.style, {
    position: "fixed", right: "8px", bottom: "8px", zIndex: "2147483647",
    padding: "2px 6px", borderRadius: "4px", background: "rgba(0,0,0,0.72)",
    color: "#7CFC00", font: "12px/1.4 monospace", pointerEvents: "none",
  });
  el.textContent = "-- fps";
  document.documentElement.appendChild(el);
  let frames = 0, start = performance.now(), prev = start, worst = 0;
  const tick = (now) => {
    frames += 1;
    worst = Math.max(worst, now - prev);
    prev = now;
    if (now - start >= 1000) {
      const fps = Math.round((frames * 1000) / (now - start));
      el.textContent = fps + " fps | worst " + worst.toFixed(1) + " ms";
      frames = 0; worst = 0; start = now;
    }
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
})();"##;

pub fn env_flag(value: Option<&OsStr>) -> bool {
    value.is_some_and(|value| value == "1")
}

pub fn is_near_60fps_feature(identifier: &str) -> bool {
    identifier.starts_with(NEAR_60FPS_FEATURE_PREFIX)
}

/// Outcome of trying to lift the ~60 fps preference on one webview.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HighRefresh {
    Enabled,
    KeptByEnvironment,
    /// WebKitGTK older than 2.42, or the preference no longer exists.
    Unavailable,
}

/// Lifts WebKit's ~60 fps preference on the chat webview. Install it before the
/// gateway page loads where possible: WebKit hands preferences to a page when
/// the page is created.
#[cfg(target_os = "linux")]
pub fn install(window: &WebviewWindow<Wry>) -> tauri::Result<()> {
    let keep = env_flag(env::var_os(KEEP_60FPS_ENV).as_deref());
    let report = env_flag(env::var_os(FPS_OVERLAY_ENV).as_deref());
    window.with_webview(move |platform| {
        let outcome = if keep {
            HighRefresh::KeptByEnvironment
        } else {
            match WebViewExt::settings(&platform.inner()) {
                // SAFETY: the pointer is a live WebKitSettings held by
                // `settings` for the duration of the call.
                Some(settings) => unsafe {
                    feature_api::disable_near_60fps(settings.as_ptr().cast())
                },
                None => HighRefresh::Unavailable,
            }
        };
        if report {
            eprintln!("kohaku-desktop: WebKit high-refresh rendering: {outcome:?}");
        }
    })
}

/// Shows the frame-rate readout when `KOHAKU_DESKTOP_FPS_OVERLAY=1`.
#[cfg(target_os = "linux")]
pub fn show_fps_overlay_if_requested(view: &Webview<Wry>) {
    if env_flag(env::var_os(FPS_OVERLAY_ENV).as_deref()) {
        let _ = view.eval(FPS_OVERLAY_SCRIPT);
    }
}

#[cfg(target_os = "linux")]
mod feature_api {
    use std::ffi::{c_char, c_int, c_void, CStr};

    use super::{is_near_60fps_feature, HighRefresh};

    type GetAllFeatures = unsafe extern "C" fn() -> *mut c_void;
    type ListLength = unsafe extern "C" fn(*mut c_void) -> usize;
    type ListGet = unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void;
    type ListUnref = unsafe extern "C" fn(*mut c_void);
    type FeatureIdentifier = unsafe extern "C" fn(*mut c_void) -> *const c_char;
    type SetFeatureEnabled = unsafe extern "C" fn(*mut c_void, *mut c_void, c_int);

    struct Api {
        get_all_features: GetAllFeatures,
        list_length: ListLength,
        list_get: ListGet,
        list_unref: ListUnref,
        feature_identifier: FeatureIdentifier,
        set_feature_enabled: SetFeatureEnabled,
    }

    fn symbol(name: &CStr) -> Option<*mut c_void> {
        // SAFETY: dlsym with RTLD_DEFAULT only reads the global symbol table.
        let pointer = unsafe { libc::dlsym(libc::RTLD_DEFAULT, name.as_ptr()) };
        (!pointer.is_null()).then_some(pointer)
    }

    impl Api {
        fn load() -> Option<Self> {
            // SAFETY: each symbol is the WebKitGTK >= 2.42 function with the
            // matching C signature (gsize = usize, gboolean = int).
            unsafe {
                Some(Self {
                    get_all_features: std::mem::transmute::<*mut c_void, GetAllFeatures>(
                        symbol(c"webkit_settings_get_all_features")?,
                    ),
                    list_length: std::mem::transmute::<*mut c_void, ListLength>(symbol(
                        c"webkit_feature_list_get_length",
                    )?),
                    list_get: std::mem::transmute::<*mut c_void, ListGet>(symbol(
                        c"webkit_feature_list_get",
                    )?),
                    list_unref: std::mem::transmute::<*mut c_void, ListUnref>(symbol(
                        c"webkit_feature_list_unref",
                    )?),
                    feature_identifier: std::mem::transmute::<*mut c_void, FeatureIdentifier>(
                        symbol(c"webkit_feature_get_identifier")?,
                    ),
                    set_feature_enabled: std::mem::transmute::<*mut c_void, SetFeatureEnabled>(
                        symbol(c"webkit_settings_set_feature_enabled")?,
                    ),
                })
            }
        }
    }

    /// # Safety
    /// `settings` must point to a live `WebKitSettings`.
    pub unsafe fn disable_near_60fps(settings: *mut c_void) -> HighRefresh {
        let Some(api) = Api::load() else {
            return HighRefresh::Unavailable;
        };
        let list = (api.get_all_features)();
        if list.is_null() {
            return HighRefresh::Unavailable;
        }
        let mut outcome = HighRefresh::Unavailable;
        for index in 0..(api.list_length)(list) {
            let feature = (api.list_get)(list, index);
            if feature.is_null() {
                continue;
            }
            let identifier = (api.feature_identifier)(feature);
            if identifier.is_null() {
                continue;
            }
            if is_near_60fps_feature(&CStr::from_ptr(identifier).to_string_lossy()) {
                (api.set_feature_enabled)(settings, feature, 0);
                outcome = HighRefresh::Enabled;
                break;
            }
        }
        (api.list_unref)(list);
        outcome
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn env_flag_accepts_only_one() {
        assert!(env_flag(Some(OsStr::new("1"))));
        assert!(!env_flag(Some(OsStr::new("0"))));
        assert!(!env_flag(Some(OsStr::new(""))));
        assert!(!env_flag(Some(OsStr::new("true"))));
        assert!(!env_flag(None));
    }

    #[test]
    fn matches_only_the_near_60fps_preference() {
        assert!(is_near_60fps_feature("PreferPageRenderingUpdatesNear60FPSEnabled"));
        assert!(!is_near_60fps_feature("PreferPageRenderingUpdates"));
        assert!(!is_near_60fps_feature("WebGLEnabled"));
        assert!(!is_near_60fps_feature(""));
    }
}
