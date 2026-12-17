// Follows `prefers-color-scheme`, which the desktop app sets from the saved theme
// (nativeTheme.themeSource), with the WebUI's `dark` class on <html>.
(function () {
  var query = window.matchMedia("(prefers-color-scheme: dark)");
  function apply() {
    document.documentElement.classList.toggle("dark", query.matches);
  }
  apply();
  query.addEventListener("change", apply);
})();
