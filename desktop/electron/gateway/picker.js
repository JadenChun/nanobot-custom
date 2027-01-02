const byId = id => document.getElementById(id);
const api = window.gateways;
function progress(message, login = false, busy = true) {
  byId("message").textContent = message;
  byId("login").hidden = !login;
  byId("cancel").hidden = !busy;
  document.querySelector("form button").disabled = busy;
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
  for (const {id, name} of state.items) {
    const row = document.createElement("div");
    row.className = "row";
    const select = document.createElement("button");
    select.textContent = (state.active === id ? "✓  " : "") + name;
    if (state.active === id) select.className = "active";
    select.onclick = () => invoke("select", id);
    row.append(select);
    if (id && (id !== state.active || !state.connected)) {
      const forget = document.createElement("button");
      forget.textContent = "Forget";
      forget.onclick = async () => { await invoke("forget", id); await render(); };
      row.append(forget);
    }
    list.append(row);
  }
}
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
