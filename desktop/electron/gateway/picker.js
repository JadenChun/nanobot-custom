const byId = id => document.getElementById(id);
const api = window.gateways;
function progress(message, login = false, busy = true) {
  byId("message").textContent = message;
  byId("login").hidden = !login;
  byId("cancel").hidden = !busy;
  document.querySelector("form button").disabled = busy;
  byId("list").inert = busy;
}
api.listen(progress);
async function invoke(action, ...args) {
  try {
    return await api.invoke(action, ...args);
  } catch (error) {
    progress(error.message.split("Error: ").pop(), false, false);
  }
}
async function render() {
  const state = await invoke("list");
  if (!state) return;
  const list = byId("list");
  list.replaceChildren();
  byId("close").hidden = !state.connected;
  for (const {id, name, host} of state.items) {
    const row = document.createElement("div");
    row.className = "row";
    const button = (label, action) => {
      const control = document.createElement("button");
      control.textContent = label;
      control.onclick = action;
      row.append(control);
      return control;
    };
    const select = button("", () => invoke("select", id));
    const title = document.createElement("span");
    const subtitle = document.createElement("small");
    title.textContent = name;
    subtitle.textContent = host;
    select.title = host;
    if (state.active === id) {
      row.classList.add("active");
      select.setAttribute("aria-current", "true");
      title.textContent = "✓  " + name;
    }
    select.append(title, subtitle);
    if (id) {
      button("Rename", () => {
        row.replaceChildren();
        const input = document.createElement("input");
        input.maxLength = 48;
        input.value = name;
        input.setAttribute("aria-label", "Gateway display name");
        input.placeholder = "Use device name";
        row.append(input);
        const save = button("Save", async () => {
          if (await invoke("rename", id, input.value)) await render();
        });
        button("Cancel", render);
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
        button("Forget", async () => { await invoke("forget", id); await render(); });
      }
    }
    list.append(row);
  }
}
const dismiss = () => {
  if (!byId("close").hidden) void invoke("dismiss");
};
byId("close").onclick = dismiss;
document.onkeydown = event => { if (event.key === "Escape") dismiss(); };
document.body.onclick = event => { if (event.target === document.body) dismiss(); };
api.onDisconnect(() => {
  progress("Connection lost. Select a gateway to reconnect.", false, false);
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
byId("cancel").onclick = () => { invoke("cancel"); progress("", false, false); };
render().then(() => invoke("ready"));
