// Lets the smoke test keep a run away from real data. Ignored in packaged builds.

export type TestOverrides = {
  /** Replaces Electron's user data directory, which also scopes the single-instance lock. */
  userData?: string;
};

export function testOverrides(
  isPackaged: boolean,
  env: Readonly<Record<string, string | undefined>>,
): TestOverrides {
  if (isPackaged) return {};
  const absolute = (value: string | undefined) => (value?.startsWith("/") ? value : undefined);
  return { userData: absolute(env.KOHAKU_DESKTOP_TEST_USER_DATA) };
}
