import { useCallback, useEffect, useState } from "react";

import { usePageVisibility } from "@/hooks/usePageVisibility";
import type { SessionProcess, SessionProcessOutput } from "@/lib/types";

/** Output is re-read this often while the process is running and the tab is on screen. */
export const LIVE_OUTPUT_POLL_MS = 2_500;
/** The most the gateway returns for one read (kohaku exec_session MAX_OUTPUT_CHARS). */
export const PROCESS_OUTPUT_TAIL_CHARS = 50_000;

export type ReadProcessOutput = (
  processId: string,
  signal: AbortSignal,
  maxChars?: number,
) => Promise<SessionProcessOutput>;

export interface ProcessOutputState {
  /** Last successfully read output, kept while a refresh is in flight. */
  output: SessionProcessOutput | null;
  /** A read is in flight. */
  pending: boolean;
  /** The latest read failed. Earlier output, if any, is still shown. */
  failed: boolean;
  refresh: () => void;
}

/**
 * Reads a process's output tail and keeps it fresh while the process runs.
 *
 * Polling and in-flight reads stop when the process stops running, when the
 * page is hidden, when `active` is false (the tab is not on screen), and on unmount.
 */
export function useProcessOutput({
  processId,
  state,
  readOutput,
  active = true,
  maxChars = PROCESS_OUTPUT_TAIL_CHARS,
}: {
  processId: string;
  state: SessionProcess["state"];
  readOutput: ReadProcessOutput;
  active?: boolean;
  maxChars?: number;
}): ProcessOutputState {
  const visible = usePageVisibility();
  const [revision, setRevision] = useState(0);
  const [result, setResult] = useState<{
    processId: string;
    revision: number;
    output: SessionProcessOutput | null;
    failed: boolean;
  }>();
  const current = result?.processId === processId ? result : undefined;
  const pending = active && current?.revision !== revision;

  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    void readOutput(processId, controller.signal, maxChars).then(
      (output) => {
        if (!controller.signal.aborted) setResult({ processId, revision, output, failed: false });
      },
      () => {
        if (controller.signal.aborted) return;
        setResult((previous) => ({
          processId,
          revision,
          output: previous?.processId === processId ? previous.output : null,
          failed: true,
        }));
      },
    );
    return () => controller.abort();
    // A state change (for example running -> exited) re-reads once for the final output.
  }, [active, maxChars, processId, readOutput, revision, state]);

  useEffect(() => {
    if (!active || state !== "running" || !visible) return;
    const timer = window.setInterval(() => setRevision((value) => value + 1), LIVE_OUTPUT_POLL_MS);
    return () => window.clearInterval(timer);
  }, [active, state, visible]);

  const refresh = useCallback(() => setRevision((value) => value + 1), []);

  return {
    output: current?.output ?? null,
    pending,
    failed: !pending && (current?.failed ?? false),
    refresh,
  };
}

