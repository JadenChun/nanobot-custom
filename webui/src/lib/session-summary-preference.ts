/**
 * Device-local visibility choice for the Session summary gutter card.
 *
 * `null` means the user has not chosen yet: the card shows automatically when
 * the chat pane has spare room beside the message column. Once the user
 * toggles or closes the card, that explicit choice wins wherever the gutter card
 * can show. Narrower panes ignore it: the header button opens the summary menu
 * there instead (SessionSummaryMenu).
 */
export type SessionSummaryPreference = "shown" | "hidden" | null;

export const SESSION_SUMMARY_PREF_STORAGE_KEY = "nanobot-webui.session-summary";

export function readSessionSummaryPreference(): SessionSummaryPreference {
  try {
    const raw = window.localStorage.getItem(SESSION_SUMMARY_PREF_STORAGE_KEY);
    return raw === "shown" || raw === "hidden" ? raw : null;
  } catch {
    return null;
  }
}

export function writeSessionSummaryPreference(value: Exclude<SessionSummaryPreference, null>): void {
  try {
    window.localStorage.setItem(SESSION_SUMMARY_PREF_STORAGE_KEY, value);
  } catch {
    // Browser-only preference; never block the UI.
  }
}
