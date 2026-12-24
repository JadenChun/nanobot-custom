import { useCallback, useEffect, useRef, useState } from "react";
import { Server } from "lucide-react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { fetchMcpChangeCards, type McpChangeCard, type WebUIMutationTransport } from "@/lib/api";

/** Owner cards for MCP server changes. Typed keys live only in this component's state. */
export function McpChangeCards({
  transport,
  getToken,
  connected,
}: {
  transport: WebUIMutationTransport;
  getToken: () => string;
  connected: boolean;
}) {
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
      {items.map((item) => (
        <McpChangeCardView
          key={item.request_id}
          card={item}
          disabled={!connected}
          onReply={async (approve, values) => {
            try {
              await transport.requestMutation("mcp.change.reply", {
                request_id: item.request_id,
                session_key: item.session_key,
                approve,
                values,
              });
              version.current++;
              setItems((prev) => prev.filter((row) => row.request_id !== item.request_id));
            } finally {
              void refresh();
            }
          }}
        />
      ))}
    </>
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
  const title = t(`mcpCard.title.${card.action}`, { name: card.name });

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
      <p className="text-xs text-muted-foreground">
        {card.catalog ? t("mcpCard.catalog") : t("mcpCard.custom")}
      </p>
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
          <p className="text-xs font-medium">{t("mcpCard.connects")}</p>
          <p className="rounded-control bg-muted p-2 font-mono text-xs">{card.url}</p>
        </div>
      )}
      {card.replaces && <p className="font-medium text-destructive">{t("mcpCard.replaces")}</p>}
      {card.oauth && card.action !== "remove" && <p>{t("mcpCard.oauth")}</p>}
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
          {t(`mcpCard.approve.${card.action}`)}
        </Button>
      </div>
    </form>
  );
}
