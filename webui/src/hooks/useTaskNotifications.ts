import { useEffect, useLayoutEffect, useRef } from "react";
import { useTranslation } from "react-i18next";

import { LOCAL_PREFS_CHANGED_EVENT, readLocalPreferences } from "@/lib/local-preferences";
import { mobilePushCapability } from "@/lib/mobile-runtime";
import { showTaskNotification } from "@/lib/task-notifications";
import { useClient } from "@/providers/ClientProvider";

/**
 * Global completion/failure notification subscriber.
 *
 * Living above the chat view means a run still notifies after the user leaves
 * its thread or navigates elsewhere in the app. Focus and preference checks
 * keep the existing "notify only while the app is not focused" contract.
 */
export function useTaskNotifications(thread?: (id: string) => { threadTitle?: string }): void {
  const { client } = useClient();
  const { t } = useTranslation();

  const threadRef = useRef(thread);
  useLayoutEffect(() => { threadRef.current = thread; }, [thread]);

  useLayoutEffect(() => {
    const bridge = window.nanobotMobileRunKeepAlive;
    if (!bridge) return;
    bridge.setTitleResolver?.((chatId) => thread?.(chatId)?.threadTitle);
    return () => bridge.setTitleResolver?.();
  }, [thread]);

  useEffect(() => {
    const mobile = window.nanobotMobileNotifications;
    if (!mobile?.syncPush) return;
    const refresh = () => {
      const prefs = readLocalPreferences();
      if (client.status !== "open" && prefs.browserNotifications) return;
      const categories = [
        ...(prefs.pushCompleted !== false ? ["completed"] : []),
        ...(prefs.pushFailed !== false ? ["failed"] : []),
        ...(prefs.pushAttention !== false ? ["attention"] : []),
        ...(prefs.pushOtherDevices !== false ? ["other"] : []),
      ];
      void mobile.syncPush?.({
        enabled: prefs.browserNotifications && mobilePushCapability(), categories, sound: prefs.notificationSound,
      }, (data) => mobilePushCapability()
        ? client.requestMutation("mobile.push", data) : Promise.resolve({})).catch(() => {});
    };
    const resume = () => {
      if (client.status !== "open") return;
      void mobile.openPush?.().catch(() => {});
      refresh();
    };
    const unsubscribe = client.onStatus(status => { if (status === "open") resume(); });
    window.addEventListener(LOCAL_PREFS_CHANGED_EVENT, refresh);
    window.addEventListener("kohaku-push-token", refresh);
    window.addEventListener("nanobot-native-resume", resume);
    return () => {
      unsubscribe();
      window.removeEventListener(LOCAL_PREFS_CHANGED_EVENT, refresh);
      window.removeEventListener("kohaku-push-token", refresh);
      window.removeEventListener("nanobot-native-resume", resume);
    };
  }, [client]);

  useEffect(() => client.onTaskNotification(async (event) => {
    const mobile = window.nanobotMobileNotifications;
    // A reconnect may have queried the receipt before the run committed.
    // Ask again after completion, even when alerts are muted.
    if (mobile && event.kind === "turn_end" && client.hasUnknownMessageSend(event.chatId)) {
      client.attach(event.chatId);
    }
    const prefs = readLocalPreferences();
    if (!prefs.browserNotifications) return;
    if (mobile) {
      const kind = event.kind === "turn_end" ? event.outcome ?? "completed"
        : event.status === "failed" ? "failed" : "attention";
      if ((kind === "completed" && prefs.pushCompleted === false)
        || (kind === "failed" && prefs.pushFailed === false)
        || (kind === "attention" && prefs.pushAttention === false)
        || !["completed", "failed", "attention"].includes(kind)) return;
      if (mobile.pushActive) {
        if (event.kind === "recovery") return;
        if (event.turnId && mobile.livePush
          && await mobile.livePush(event.chatId, event.turnId, kind).catch(() => false)) return;
      }
    }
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
