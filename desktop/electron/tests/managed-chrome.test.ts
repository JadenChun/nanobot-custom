import { execFileSync } from "node:child_process";
import { rm, stat } from "node:fs/promises";
import { createServer } from "node:http";
import { join } from "node:path";
import { expect, it } from "vitest";
import { discoverLinuxChrome, ManagedChrome } from "../src/main/browser/managed-chrome";

// Opt in on a Linux desktop with Chrome installed. Use only a disposable profile and a local page.
it.runIf(process.env.KOHAKU_CHROME_SMOKE === "1")("keeps managed pages separate and persists the profile", async () => {
  const installations = await discoverLinuxChrome();
  expect(installations.length).toBeGreaterThan(0);
  const root = execFileSync("mktemp", ["-d", "/tmp/review.XXXXXXXX"], { encoding: "utf8" }).trim();
  const server = createServer((_request, response) => {
    response.setHeader("Content-Type", "text/html");
    response.end("<input autofocus><title>Kohaku</title>");
  });
  try {
    await new Promise<void>((resolve, reject) => {
      server.once("error", reject);
      server.listen(0, "127.0.0.1", resolve);
    });
    const address = server.address();
    if (!address || typeof address === "string") throw new Error("No local test server.");
    const url = `http://127.0.0.1:${address.port}/`;
    const open = async (chrome: ManagedChrome) => {
      const page = await chrome.createPage();
      const evaluate = async (expression: string) => {
        const { result } = await page.send("Runtime.evaluate", { expression });
        return (result as { value: unknown }).value;
      };
      await page.send("Page.navigate", { url });
      await expect.poll(() => evaluate("document.title")).toBe("Kohaku");
      return { ...page, evaluate };
    };
    for (const installation of installations) {
      const chrome = await ManagedChrome.launch(installation, root);
      try {
        await expect(stat(join(root, "managed-chrome", installation.kind, "DevToolsActivePort")))
          .rejects.toMatchObject({ code: "ENOENT" });
        const first = await open(chrome);
        const second = await open(chrome);
        await first.evaluate("document.querySelector('input').value='one'");
        await second.evaluate("document.querySelector('input').value='two'");
        await first.send("Page.navigate", { url: "about:blank" });
        await expect(ManagedChrome.launch(installation, root)).rejects.toThrow(/locked/);
        expect(await second.evaluate("document.querySelector('input').value")).toBe("two");
        await second.evaluate("localStorage.setItem('preference', 'saved')");
        await first.close();
        await second.close();
      } finally {
        await chrome.close();
      }
      const restarted = await ManagedChrome.launch(installation, root);
      try {
        const page = await open(restarted);
        expect(await page.evaluate("localStorage.getItem('preference')")).toBe("saved");
      } finally {
        await restarted.close();
      }
    }
  } finally {
    server.close();
    await rm(root, { recursive: true, force: true });
  }
}, 60000);
