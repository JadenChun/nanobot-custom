import { useCallback, useEffect, useRef, useState } from "react";
import { Server } from "lucide-react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import type { McpOAuthFlowPayload } from "@/lib/types";
import {
  cancelMcpOAuth, completeMcpOAuth, fetchMcpChangeCards, fetchMcpOAuthStatus, startMcpOAuth,
  type McpChangeCard, type WebUIMutationTransport,
} from "@/lib/api";

/** Owner cards for MCP server changes. Typed keys live only in this component's state. */
export function McpChangeCards({
  transport,
  getToken,
  connected,
  sessionKey = null,
}: {
  sessionKey?: string | null;
  transport: WebUIMutationTransport;
  getToken: () => string;
  connected: boolean;
}) {
  const { t } = useTranslation();
  const [activated, setActivated] = useState("");
  useEffect(() => {
    if (!activated) return;
    const timer = window.setTimeout(() => setActivated(""), 5000);
    return () => window.clearTimeout(timer);
  }, [activated]);
  const [items, setItems] = useState<McpChangeCard[]>([]);
  const version = useRef(0);
  const refresh = useCallback(async () => {
    if (!connected || document.hidden) return;
    const read = ++version.current;
    try {
      const data = await fetchMcpChangeCards(getToken());
      if (read === version.current) setItems(Array.isArray(data?.items) ? data.items : []);
    } catch {
      // Keep the last list; focus, reconnect and the next invalidation re-read it.
    }
  }, [connected, getToken]);

  useEffect(() => {
    void refresh();
    // The gateway announces card changes with the questions event.
    window.addEventListener("questions-invalidated", refresh);
    window.addEventListener("focus", refresh);
    document.addEventListener("visibilitychange", refresh);
    return () => {
      version.current++;
      window.removeEventListener("questions-invalidated", refresh);
      window.removeEventListener("focus", refresh);
      document.removeEventListener("visibilitychange", refresh);
    };
  }, [refresh]);

  return (
    <>
      {activated && !items.length && <p role="status" className="mb-2 text-sm">
        {activated} · <span>{t("settings.mcp.connected")}</span>
      </p>}
      {items.filter(item => sessionKey === null || (item.action === "approve_call" && item.session_key === sessionKey)).map((item) => {
        const reply = async (approve: boolean, values: Record<string, string> = {}) => {
          try {
            await transport.requestMutation("mcp.change.reply", {
              request_id: item.request_id, session_key: item.session_key, approve, values,
            });
            setActivated(item.action === "sign_in" && approve ? item.name : "");
            version.current++;
            setItems((prev) => prev.filter((row) => row.request_id !== item.request_id));
          } finally {
            void refresh();
          }
        };
        return item.action === "sign_in" ? (
          <HomeMcpSignIn key={item.request_id} card={item} transport={transport}
            connected={connected} getToken={getToken} onReply={reply} />
        ) : (
          <McpChangeCardView key={item.request_id} card={item} disabled={!connected} onReply={reply} />
        );
      })}
    </>
  );
}

function HomeMcpSignIn({
  card, transport, getToken, connected, onReply,
}: {
  card: McpChangeCard;
  transport: WebUIMutationTransport;
  getToken: () => string;
  connected: boolean;
  onReply: (approved: boolean) => Promise<void>;
}) {
  const { t } = useTranslation();
  const [flow, setFlow] = useState<McpOAuthFlowPayload | null>(null);
  const [callback, setCallback] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const popup = useRef<Window | null>(null);
  const active = flow && ["starting", "authorization_required", "connecting"].includes(flow.status);

  useEffect(() => {
    if (!active || !connected || busy || !flow) return;
    let stale = false;
    let timer: number;
    const poll = async () => {
      try {
        const next = await fetchMcpOAuthStatus(getToken(), flow.flow_id);
        if (!stale) { setError(""); setFlow(next); }
      } catch {
        if (!stale) {
          setError(t("settings.mcp.oauthFailed"));
          timer = window.setTimeout(poll, 3000);
        }
      }
    };
    timer = window.setTimeout(poll, 900);
    return () => { stale = true; window.clearTimeout(timer); };
  }, [active, connected, busy, flow, getToken, t]);

  useEffect(() => {
    if (flow?.authorization_url && popup.current) {
      try {
        popup.current.location.replace(flow.authorization_url);
      } catch {
        // The owner can use the link if the browser blocked the popup.
      }
      popup.current = null;
    } else if (flow && !active) {
      popup.current?.close();
      popup.current = null;
    }
  }, [flow, active]);

  async function run(action: () => Promise<McpOAuthFlowPayload>) {
    setBusy(true);
    setError("");
    try {
      setFlow(await action());
      setCallback("");
    } catch {
      popup.current?.close();
      popup.current = null;
      setError(t("settings.mcp.oauthFailed"));
    } finally {
      setBusy(false);
    }
  }

  const disabled = busy || !connected;
  const done = flow?.status === "connected";
  const reply = useRef(onReply);
  reply.current = onReply;
  useEffect(() => {
    if (!done || !connected) return;
    void reply.current(true).catch(() => setError(t("mcpCard.failed")));
  }, [done, connected, t]);
  return (
    <div className="mx-0 mb-2 max-h-[45dvh] space-y-2 overflow-auto rounded-xl border bg-card p-3 text-sm [overflow-wrap:anywhere] sm:mx-4">
      <div role="status">{card.name} ({card.url}) · {done ? t("settings.mcp.connected")
        : flow?.status === "authorized" ? t("settings.mcp.reloadFailed")
        : flow?.status === "starting" ? t("settings.mcp.preparingSignIn")
        : flow?.status === "authorization_required" ? t("settings.mcp.finishSignInInBrowser")
        : flow?.status === "connecting" ? t("settings.mcp.activatingTools")
        : flow?.status === "cancelled" ? t("settings.mcp.connectionCancelled")
        : t("settings.oauth.signInRequired")}</div>
      {(error || flow?.error) && <p role="alert">{error || flow?.error}</p>}
      {flow?.authorization_url && (
        <a className="block underline" href={flow.authorization_url} target="_blank" rel="noreferrer">
          {t("settings.mcp.continueSignIn")}
        </a>
      )}
      {flow?.authorization_url && flow.completion_input === "callback_url" && (
        <label className="block">
          {t("settings.mcp.manualCallbackHelp")}
          <Input type="password" autoComplete="off" value={callback}
            onChange={(event) => setCallback(event.target.value)} />
        </label>
      )}
      <div className="flex flex-wrap gap-2">
        {active && flow && callback.trim() && (
          <Button type="button" disabled={disabled} onClick={() => void run(() =>
            completeMcpOAuth(transport, flow.flow_id, callback.trim()))}>
            {t("settings.oauth.finishSignIn")}
          </Button>
        )}
        {active && flow && (
          <Button type="button" variant="outline" disabled={disabled} onClick={() => void run(() =>
            cancelMcpOAuth(transport, flow.flow_id))}>{t("deleteConfirm.cancel")}</Button>
        )}
        {(!active || error) && !done && (
          <Button type="button" disabled={disabled} onClick={() => {
            try {
              popup.current = window.open("about:blank", "_blank", "popup,width=560,height=720");
              if (popup.current) popup.current.opener = null;
            } catch {
              popup.current = null;
            }
            void run(() => startMcpOAuth(transport, card.name));
          }}>{t("settings.oauth.signIn")}</Button>
        )}
        {!active && (!done || error) && (
          <Button type="button" disabled={disabled} variant="outline" onClick={async () => {
            setBusy(true);
            try { await onReply(done); } catch { setError(t("mcpCard.failed")); setBusy(false); }
          }}>{done ? t("board.retry") : t("mcpCard.decline")}</Button>
        )}
      </div>
    </div>
  );
}

export function McpChangeCardView({
  card,
  disabled,
  onReply,
}: {
  card: McpChangeCard;
  disabled: boolean;
  onReply: (approve: boolean, values: Record<string, string>) => Promise<void>;
}) {
  const { t } = useTranslation();
  const [values, setValues] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [failed, setFailed] = useState(false);
  const missing = card.fields.some((field) => field.required && !values[field.id]?.trim());
  const isCall = card.action === "approve_call";
  const title = isCall ? t("mcpCard.call", { defaultValue: "Approve one call to {{name}}?", name: card.name }) : t(`mcpCard.title.${card.action}`, { name: card.name });

  async function reply(approve: boolean) {
    if (busy) return;
    setBusy(true);
    setFailed(false);
    try {
      await onReply(approve, approve ? values : {});
    } catch {
      setFailed(true);
      setBusy(false);
    }
  }

  return (
    <form
      aria-label={title}
      className="mx-0 mb-2 max-h-[45dvh] min-w-0 space-y-3 overflow-auto overscroll-contain rounded-xl border bg-card p-3.5 text-sm [overflow-wrap:anywhere] sm:mx-4 sm:p-4"
      onSubmit={(event) => {
        event.preventDefault();
        if (!missing && !disabled) void reply(true);
      }}
    >
      <div role="status" className="flex items-center gap-2 font-medium">
        <Server className="size-4 shrink-0" aria-hidden />
        <span className="min-w-0">{title}</span>
      </div>
      {isCall ? (
        <div className="space-y-1">
          <p className="text-xs text-muted-foreground">{card.session_key}</p>
          <code className="block font-semibold">{card.tool}</code>
          <pre className="max-h-[20dvh] overflow-auto whitespace-pre-wrap rounded-control bg-muted p-2 text-xs">{card.arguments}</pre>
        </div>
      ) : <p className="text-xs text-muted-foreground">
        {card.catalog ? t("mcpCard.catalog") : t("mcpCard.custom")}
      </p>}
      {card.command.length > 0 && (
        <div>
          <p className="text-xs font-medium">{t("mcpCard.runs")}</p>
          {/* One argument per line, so spaces inside an argument cannot mislead. */}
          <ol className="rounded-control bg-muted p-2 font-mono text-xs">
            {card.command.map((part, index) => (
              <li key={index} className="whitespace-pre-wrap">{part}</li>
            ))}
          </ol>
        </div>
      )}
      {card.url && (
        <div>
          <p className="text-xs font-medium">{t("mcpCard.connects")} {card.transport}</p>
          <p className="rounded-control bg-muted p-2 font-mono text-xs">{card.url}</p>
        </div>
      )}
      {card.replaces && <p className="font-medium text-destructive">{t("mcpCard.replaces")}</p>}
      {card.oauth && card.action !== "remove" && <p>{t("settings.oauth.signInRequired")}</p>}
      {card.kept_keys.length > 0 && (
        <p className="text-xs">{t("mcpCard.kept", { keys: card.kept_keys.join(", ") })}</p>
      )}
      {card.fields.map((field) => (
        <label key={field.id} className="block space-y-1">
          <span className="text-xs font-medium">
            {field.required ? field.label : t("mcpCard.optional", { name: field.label })}
          </span>
          <Input
            type={field.secret ? "password" : "text"}
            autoComplete="off"
            autoCapitalize="none"
            spellCheck={false}
            disabled={busy}
            value={values[field.id] ?? ""}
            onChange={(event) => setValues((prev) => ({ ...prev, [field.id]: event.target.value }))}
          />
        </label>
      ))}
      {failed && <p role="alert" className="text-destructive">{t("mcpCard.failed")}</p>}
      <div className="flex justify-end gap-2">
        <Button type="button" variant="ghost" disabled={busy || disabled} onClick={() => void reply(false)}>
          {t("mcpCard.decline")}
        </Button>
        <Button
          type="submit"
          variant={card.action === "remove" ? "destructive" : "default"}
          disabled={busy || disabled || missing}
        >
          {isCall ? t("mcpCard.once", { defaultValue: "Approve once" }) : t(`mcpCard.approve.${card.action}`)}
        </Button>
      </div>
    </form>
  );
}
