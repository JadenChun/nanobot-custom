import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useRef,
  type ReactNode,
} from "react";

import type { KohakuClient } from "@/lib/kohaku-client";
import type { WebUIIngressLimits } from "@/lib/types";

interface ClientContextValue {
  client: KohakuClient;
  token: string;
  getToken: () => string;
  modelName: string | null;
  ingressLimits: WebUIIngressLimits | null;
  /** Gateway ``runtime_capabilities.superagent``: Projects / Kohaku Home UI. */
  superAgent: boolean;
  board?: boolean;
}

const ClientContext = createContext<ClientContextValue | null>(null);

export function ClientProvider({
  client,
  token,
  modelName = null,
  ingressLimits = null,
  superAgent = false,
  board = false,
  children,
}: {
  client: KohakuClient;
  token: string;
  modelName?: string | null;
  ingressLimits?: WebUIIngressLimits | null;
  superAgent?: boolean;
  board?: boolean;
  children: ReactNode;
}) {
  const tokenRef = useRef(token);
  tokenRef.current = token;
  const getToken = useCallback(() => tokenRef.current, []);
  const value = useMemo(
    () => ({ client, token, getToken, modelName, ingressLimits, superAgent, board }),
    [board, client, getToken, ingressLimits, modelName, superAgent, token],
  );

  return (
    <ClientContext.Provider value={value}>
      {children}
    </ClientContext.Provider>
  );
}

/** Like ``useClient`` but returns null outside a provider (isolated components and tests). */
export function useOptionalClient(): ClientContextValue | null {
  return useContext(ClientContext);
}

/**
 * Whether the gateway enabled SuperAgent (Projects, Kohaku Home, model routing).
 * Off outside a provider and whenever the capability is missing (e.g. Mobile).
 */
export function useSuperAgentEnabled(): boolean {
  return useContext(ClientContext)?.superAgent === true;
}

export function useClient(): ClientContextValue {
  const ctx = useContext(ClientContext);
  if (!ctx) {
    throw new Error("useClient must be used within a ClientProvider");
  }
  return ctx;
}
