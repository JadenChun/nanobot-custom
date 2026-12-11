// Field names are snake_case to match what the Tauri shell serializes with serde.

export type SetupDefaults = {
  config_path: string;
  interpreter_path: string | null;
};

export type Snapshot = {
  state: string;
  code: string;
  selected_config: string | null;
  selected_interpreter: string | null;
  selected_workspace: string | null;
  setup_defaults: SetupDefaults | null;
  effective_workspace: string | null;
  tray_available: boolean;
  selection_locked: boolean;
  admission_pending: boolean;
  admission_unknown: boolean;
  stop_unconfirmed: boolean;
  retry_allowed: boolean;
};

export type BackendSelection = {
  config_path: string;
  interpreter_path: string;
  workspace: string | null;
};

/** Operations reject with a plain string error code. */
export interface DesktopController {
  snapshot(): Snapshot;
  select(selection: BackendSelection): Promise<Snapshot>;
  retry(): Promise<Snapshot>;
  openChat(): Promise<Snapshot>;
  changeSelection(): Promise<Snapshot>;
  quit(): Promise<Snapshot>;
  /** Registers a snapshot listener and returns its unsubscribe function. */
  subscribe(listener: (snapshot: Snapshot) => void): () => void;
}
