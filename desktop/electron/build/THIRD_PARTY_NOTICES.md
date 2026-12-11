Kohaku uses the following open source components:

- Electron: MIT; see `LICENSE.electron.txt`
- Chromium, Node.js and the other components Electron is built from: BSD-style and other
  licenses; see `LICENSES.chromium.html`

GTK, GLib, NSS and the other system libraries used on Linux are not bundled; they come from
the distribution's packages under their own licenses.

The Kohaku project and desktop shell are licensed under the MIT License; `LICENSE` is
included with the package. `desktop/electron/bun.lock` is the authoritative list of JavaScript
dependencies (the setup page in `desktop/ui` has none).
