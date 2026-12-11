// `bun run smoke`: the built app against a real gateway. Not part of `bun run test`.
import { fileURLToPath } from "node:url";
import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    root: fileURLToPath(new URL("..", import.meta.url)),
    environment: "node",
    include: ["tests/e2e.smoke.ts"],
    testTimeout: 90_000,
    hookTimeout: 90_000,
    // The scenarios share one temporary home and run in order.
    bail: 1,
  },
});
