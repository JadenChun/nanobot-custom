const byId = id => document.getElementById(id);
const api = window.gateways;

let mode = location.hash === "#boot" ? "boot" : "picker";
document.body.dataset.mode = mode;

function setMode(next) {
  mode = next;
  document.body.dataset.mode = next;
}

function progress(message, login = false, busy = true) {
  if (mode === "boot") {
    if (message) byId("boot-status").textContent = message;
    byId("boot-login").hidden = !login;
    if (!busy && message) {
      // Connection failed or requires user choice: reveal the picker cleanly with the error.
      setMode("picker");
      showPickerStatus(message, login, false, true);
    }
    return;
  }
  showPickerStatus(message, login, busy, !busy && Boolean(message));
}

function showPickerStatus(message, login, busy, isError) {
  const bar = byId("status-bar");
  const msg = byId("message");
  msg.textContent = message || "";
  if (isError) msg.dataset.tone = "error";
  else delete msg.dataset.tone;
  byId("login").hidden = !login;
  byId("cancel").hidden = !busy;
  bar.hidden = !message && !login && !busy;
  document.querySelector("form button").disabled = busy;
  byId("list").inert = busy;
}

api.listen(progress);

async function invoke(action, ...args) {
  try {
    return await api.invoke(action, ...args);
  } catch (error) {
    const text = error.message.split("Error: ").pop();
    if (mode === "boot") {
      setMode("picker");
      void render();
    }
    showPickerStatus(text, false, false, true);
  }
}

async function render() {
  const state = await invoke("list");
  if (!state) return;
  const list = byId("list");
  list.replaceChildren();
  byId("close").hidden = !state.connected;
  for (const { id, name, host } of state.items) {
    const row = document.createElement("div");
    row.className = "row";

    const select = document.createElement("button");
    select.type = "button";
    select.className = "select-btn";
    select.title = host;
    select.onclick = () => {
      if (id === state.active && state.connected) {
        void invoke("select", id);
        return;
      }
      // Transition cleanly into the minimal boot splash while switching gateways.
      byId("boot-status").textContent = id ? `Connecting to ${name}…` : "Switching to This computer…";
      byId("boot-login").hidden = true;
      setMode("boot");
      void invoke("select", id);
    };

    const titleLine = document.createElement("span");
    titleLine.className = "title-line";
    if (state.active === id) {
      row.classList.add("active");
      select.setAttribute("aria-current", "true");
      const dot = document.createElement("span");
      dot.className = "active-dot";
      dot.setAttribute("aria-hidden", "true");
      titleLine.append(dot);
    }
    const titleText = document.createElement("span");
    titleText.className = "title-text";
    titleText.textContent = name;
    titleLine.append(titleText);

    const subtitle = document.createElement("small");
    subtitle.textContent = host;
    select.append(titleLine, subtitle);
    row.append(select);

    const addAction = (label, action) => {
      const control = document.createElement("button");
      control.type = "button";
      control.className = "row-action";
      control.textContent = label;
      control.onclick = action;
      row.append(control);
      return control;
    };

    if (id) {
      addAction("Rename", () => {
        row.replaceChildren();
        const input = document.createElement("input");
        input.maxLength = 48;
        input.value = name;
        input.setAttribute("aria-label", "Gateway display name");
        input.placeholder = "Use device name";
        row.append(input);
        const save = addAction("Save", async () => {
          if (await invoke("rename", id, input.value)) await render();
        });
        addAction("Cancel", () => void render());
        input.onkeydown = event => {
          if (event.isComposing) return;
          if (event.key === "Enter") save.click();
          if (event.key === "Escape") {
            event.stopPropagation();
            void render();
          }
        };
        input.select();
      });
      if (id !== state.active || !state.connected) {
        addAction("Forget", async () => {
          await invoke("forget", id);
          await render();
        });
      }
    }
    list.append(row);
  }
}

const dismiss = () => {
  if (mode === "picker" && !byId("close").hidden) void invoke("dismiss");
};
byId("close").onclick = dismiss;
document.onkeydown = event => {
  if (event.key === "Escape") dismiss();
};
byId("picker-backdrop").onclick = event => {
  if (event.target === byId("picker-backdrop")) dismiss();
};

api.onDisconnect(() => {
  setMode("picker");
  showPickerStatus("Connection lost. Select a gateway to reconnect.", false, false, true);
  void render();
});

byId("address").oninput = () => {
  byId("codeField").hidden = byId("address").value.trim().startsWith("kohaku:");
};

document.querySelector("form").onsubmit = event => {
  event.preventDefault();
  invoke("pair", byId("address").value, byId("code").value);
};

byId("login").onclick = () => invoke("login");
byId("boot-login").onclick = () => invoke("login");
byId("boot-choose").onclick = () => {
  void invoke("cancel");
  setMode("picker");
  showPickerStatus("", false, false, false);
  void render();
};
byId("cancel").onclick = () => {
  void invoke("cancel");
  showPickerStatus("", false, false, false);
};

render().then(() => invoke("ready"));
