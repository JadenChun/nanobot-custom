Status: in-progress
Area: mobile | remote | webui | desktop
Updated: 2026-12-28

# Android session notifications and connection recovery

## Implementation status

The gateway and Android APK support optional direct FCM delivery.
See the [setup guide](../../mobile/README.md#android-session-notifications).
The physical phone checks and live Firebase delivery remain open.
A gateway test alert enables the transition away from the foreground service on each phone.
The app retains local delivery for temporary chats.

## Outcome

A user starts a task on Desktop, locks the paired phone, and receives one Android alert when the task finishes.
The user taps the alert to open the correct session and see the final answer.
The same behavior applies when the phone starts the task.
If the phone misses an alert, the app still shows the correct state when the user returns.

Keep the Capacitor APK. The gateway sends encrypted events directly to Firebase Cloud Messaging (FCM) over outbound HTTPS.
The app uses the existing private Tailscale connection for registration, history, live updates, and user actions.
This design needs no public gateway endpoint, hosted relay, or PWA.

## Current behavior and first investigation

The [Android service](../../mobile/android/app/src/main/java/ai/kohaku/mobile/RunKeepAliveService.kt) displays a static alert during phone-started runs.
The [shared client](../../webui/src/lib/kohaku-client.ts) filters most events by local run ownership.
The [notification hook](../../webui/src/hooks/useTaskNotifications.ts) needs a running WebView to schedule a local alert.
The [thread view](../../webui/src/components/thread/ThreadShell.tsx) already refreshes history on return when the socket reports an open connection.

Before changes, reproduce the issue on a physical phone with the screen locked.
Compare a phone-started run with a Desktop-started run.
Record the gateway outcome, socket state, Android alert, and first visible session state after resume.
Repeat after a network change. Separate missed delivery from a stale connection or a stale running indicator.
The exact failure on the reported device remains unverified.

## Proposed notification rules

| Event | Android behavior |
| --- | --- |
| Successful user turn | Show “Task completed” once after the gateway confirms the result. |
| Final failure | Show “Task failed” once. Ignore intermediate retries. |
| Pending approval or request for input | Show “Action required” once per request. Open the session for the user to respond. |
| User stops a task | Clear the running indicator and obsolete alerts. Omit the success alert. |
| User views the same session in the foreground | Update the session silently. Mark the event as seen. |
| User views another session | Mark the affected session as updated in the app. Keep foreground system alerts muted. |
| Duplicate, expired, or superseded event | Discard it. Never replace a newer alert with an older event. |

Preserve the existing task notification and sound preferences. Propose separate controls for completion, failure, attention, and Desktop-started tasks.
Enable those categories only under the master switch. Keep message previews off.
Use generic text on the lock screen. Keep approvals inside the authenticated app.
Exclude internal tool steps and child completions. Preserve authorized Home session alerts.
Keep Desktop notifications and unrelated Android reminders unchanged.

## Implementation sequence

### 1. Define the event and device contracts

- Trace terminal, recovery, and approval events through the gateway. Select one authoritative source for each outcome.
- Check [send_payload](../../kohaku/channels/websocket/runtime.py) before its early return for zero subscribers. Confirm persistence and coverage for each producer.
- Use the confirmed session result for completion. Never infer success from an idle socket, replay, or missing subscription.
- Define a versioned event with a stable ID, session reference, turn or request ID, kind, sequence, and expiry.
- Use the same event identity for live and push delivery. Define how a new turn or resolved request invalidates an earlier alert.
- Define authenticated operations to register, update, disable, and test push for the current installation.
- Update both copies of `operations-v1.json`, the remote registry, edge checks, and applicable mobile parity records together.
- Bind registration to the authenticated installation and current pairing. Reject attempts to change another device.
- Check current session access before each send. Restrict approval alerts to authorized owners.

**Exit check** — Confirm one eligible event for a completed Desktop turn with zero mobile subscribers.
Confirm that revoked devices and unauthorized sessions receive no events.

### 2. Establish a private delivery path

- Register the release app `ai.kohaku.mobile` in Firebase. Register `ai.kohaku.mobile.debug` separately for debug builds.
- Enable the FCM HTTP v1 API. Supply the matching Android client configuration to the build.
- Give the gateway an identity with permission to send messages only to the selected project.
- Keep server credentials outside the repository, APK, WebUI, and logs. Preserve builds and gateway startup without Firebase configuration.
- Use a maintained encryption library with a common authenticated format on Python and Android.
- Exchange public keys over the authenticated pairing channel. Keep device private keys in Android Keystore.
- Verify interoperability, sender authentication, tamper rejection, key replacement, and replay handling before production use.
- Store the current FCM token and public key per pairing. Refresh them after token rotation or reinstallation.
- Remove registration and pending sends on unpair or revocation. Clear local keys and alerts on local unpair.
- Send one encrypted test event through FCM to the native Android receiver with the WebView closed.

**Exit check** — Confirm a visible test alert on a locked phone. Distinguish FCM acceptance from actual display.
Keep session text, titles, file paths, tool arguments, and credentials out of the payload.
FCM still sees delivery metadata. Revocation cannot recall messages that FCM already accepted.

### 3. Connect gateway events to native Android alerts

- Queue eligible events after the gateway confirms the state change. Keep network calls outside the turn and WebSocket delivery paths.
- Persist pending sends with a unique event and device key. Resume unexpired work after a gateway restart.
- Recheck pairing, access, preferences, and event validity before retries. Use bounded backoff and honor provider retry intervals.
- Remove invalid tokens only if they still match the failed registration. Report configuration failures separately.
- Send data-only messages. Reserve high priority for time-sensitive alerts that should produce a visible notification.
- In the native receiver, validate and decrypt locally. Display the alert without a WebView or a Tailscale history request.
- Route mobile local alerts and FCM events through one native duplicate check. Persist recent IDs across process restarts.
- Reuse the existing Android sound channels and icon. Replace obsolete alerts for the same session.
- Route warm and cold taps through the existing session navigation flow. Preserve temporary session handling.
- Validate the current pairing and access before opening history. Show a safe unavailable state for a deleted or inaccessible session.

**Exit check** — Deliver one alert for each eligible event even when the socket and FCM deliver it in either order.
Verify that a provider outage cannot delay or fail a task.

### 4. Restore session state on return

- Use the existing native resume, notification tap, network change, and WebSocket reconnect handlers.
- Merge overlapping refresh requests. Check socket health after sleep even if the client still reports an open connection.
- If the connection is stale, reconnect with fresh authorization. Preserve explicit logout and revocation.
- Refresh the session list, active runs, pending requests, and selected transcript from the gateway.
- Preserve unsent drafts and uncertain sends. Never resubmit a prompt because the user tapped an alert.
- If Tailscale is offline, retain the destination and show a reconnect state. Retry after connectivity returns.
- Clear obsolete alerts and running indicators after reconciliation. Never replay historical completion alerts on resume.

**Exit check** — With push disabled or deliberately missed, the correct session and status return without a manual reload.
Verify Desktop hide and focus behavior separately.

### 5. Roll out and retire the persistent alert

- Release gateway support first. Keep old APKs compatible.
- Enable push on one paired phone. Show registration status, permission status, and a test action in mobile settings.
- Keep the existing local path for unconfigured builds or unavailable Play services. Respect muted notifications in every mode.
- Verify that other features do not depend on the foreground service before removing it for push-enabled runs.
- After device validation, stop the persistent “Kohaku is working” alert for those runs.
- Document setup and fallback in the mobile README. Report counts and failure categories without tokens or session content.

**Rollback** — Disable gateway push and return the APK to the existing local mode on its next authenticated sync.
Cancel queued sends for disabled registrations. Preserve pairing, session history, and preferences.
Local mode retains its current background limitations.

## Release checks

Use focused gateway, remote contract, WebUI, and Android checks for each phase.
Use the repository's isolated requirements-only process for new behavior tests.
Run the applicable migration validation gates for strict-type repairs.

| Physical device scenario | Required result |
| --- | --- |
| Desktop and phone start separate tasks with the screen locked | Each eligible turn produces one alert. No persistent working alert remains in verified push mode. |
| App in background, device idle, or app removed from Recents | Record actual delivery and tap behavior for each state. Check cold start on the release APK. |
| Wi-Fi changes to mobile data during a turn | The app recovers the session without duplicate alerts or duplicate sends. |
| Internet works while Tailscale is disconnected | The generic alert can appear. The session opens after private connectivity returns. |
| Phone misses a push or Android force-stops the app | On the next launch, the app reads the correct state. Immediate delivery is not guaranteed. |
| Two paired phones, one muted or revoked | Only the eligible phone receives new alerts. A stale tap cannot restore access. |
| Approval resolves before a delayed alert arrives | Suppress known stale alerts. A tap always reads current state before the app offers an action. |
| Firebase unavailable, token rotated, or older APK connected | Tasks continue. Registration recovers when possible. Existing clients retain their current behavior. |

Record Android version, APK variant, start device, delivery delay, alert count, and state after tap.
Do not claim reliable background delivery from unit tests alone.

## References

- [Firebase Android setup](https://firebase.google.com/docs/cloud-messaging/android/get-started)
- [FCM HTTP v1 authorization and delivery](https://firebase.google.com/docs/cloud-messaging/send/v1-api)
- [Android message priority and processing limits](https://firebase.google.com/docs/cloud-messaging/android/message-priority)
- [End-to-end encryption for FCM data](https://firebase.google.com/docs/cloud-messaging/encryption)
