import { useEffect, useLayoutEffect, useRef } from "react";
import { useTranslation } from "react-i18next";

import { readLocalPreferences } from "@/lib/local-preferences";
import { showTaskNotification } from "@/lib/task-notifications";
import { useClient } from "@/providers/ClientProvider";

/**
 * Global completion/failure notification subscriber.
 *
 * Living above the chat view means a run still notifies after the user leaves
 * its thread or navigates elsewhere in the app. Focus and preference checks
 * keep the existing "notify only while the app is not focused" contract.
 */
export function useTaskNotifications(thread?: (id: string) => { threadTitle?: string; temporary?: boolean }): void {
  const { client } = useClient();
  const { t } = useTranslation();

  const threadRef = useRef(thread);
  useLayoutEffect(() => { threadRef.current = thread; }, [thread]);

  useEffect(() => client.onTaskNotification((event) => {
    const mobile = window.nanobotMobileNotifications;
    // A reconnect may have queried the receipt before the run committed.
    // Ask again after completion, even when alerts are muted.
    if (mobile && event.kind === "turn_end" && client.hasUnknownMessageSend(event.chatId)) {
      client.attach(event.chatId);
    }
    const prefs = readLocalPreferences();
    if (!prefs.browserNotifications) return;
    const notify = () => showTaskNotification({
      ...threadRef.current?.(event.chatId),
      sound: prefs.notificationSound,
      event,
      t,
      requestMutation: (action, payload) => client.requestMutation(action, payload),
    });
    if (document.visibilityState === "visible" && document.hasFocus()) {
      // Android can pause the activity before WebView updates its focus.
      void mobile?.isBackground?.().then((paused) => {
        if (paused) void notify();
      }).catch(() => {});
      return;
    }
    void notify();
  }), [client, t]);
}
