// Electron's single-instance lock. It is scoped to the user data directory, so it does not
// cover a start that points somewhere else. A "primary" result is a verified instance.

export type InstanceResult = { kind: "secondary" } | { kind: "primary" };

export type SingleInstanceDeps = {
  app: {
    requestSingleInstanceLock(): boolean;
    on(event: "second-instance", listener: () => void): unknown;
  };
  focus: () => void;
};

/**
 * The `focus` callback for `acquire`, which is registered before there is a window to reveal.
 * A request made before `attach` is remembered and applied by it.
 */
export function createPendingFocus(): {
  focus: () => void;
  attach: (reveal: () => void) => void;
} {
  let reveal: (() => void) | null = null;
  let pending = false;
  return {
    focus() {
      if (reveal === null) pending = true;
      else reveal();
    },
    attach(next) {
      reveal = next;
      if (pending) next();
      pending = false;
    },
  };
}

export function acquire({ app, focus }: SingleInstanceDeps): InstanceResult {
  if (!app.requestSingleInstanceLock()) return { kind: "secondary" };
  app.on("second-instance", () => focus());
  return { kind: "primary" };
}
