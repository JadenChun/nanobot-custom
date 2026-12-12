// The setup bridge, kept free of Electron imports so it can be unit-tested.
import { isSetupCommand, STATE_CHANNEL, type CommandReply } from "../shared/commands";

export type IpcRendererLike = {
  invoke: (channel: string, args?: unknown) => Promise<unknown>;
  on: (channel: string, listener: (event: unknown, snapshot: unknown) => void) => unknown;
};

export function createSetupBridge(ipc: IpcRendererLike) {
  return {
    /** Resolves with the command result or rejects with a plain string code. */
    async invoke(command: string, args?: Record<string, unknown>): Promise<unknown> {
      if (!isSetupCommand(command)) throw "desktop_unavailable";
      const reply = (await ipc.invoke(command, args)) as CommandReply;
      if (!reply.ok) throw reply.error;
      return reply.value;
    },
    onState(callback: (snapshot: unknown) => void): void {
      // The IPC event object stays in the preload.
      ipc.on(STATE_CHANNEL, (_event, snapshot) => callback(snapshot));
    },
  };
}
