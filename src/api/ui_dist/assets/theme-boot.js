;(function () {
  try {
    var stored = localStorage.getItem("arc-theme")
    var theme = stored === "light" || stored === "dark" ? stored : "dark"
    document.documentElement.setAttribute("data-theme", theme)
    document.documentElement.style.colorScheme = theme
  } catch (_) {
    document.documentElement.setAttribute("data-theme", "dark")
    document.documentElement.style.colorScheme = "dark"
  }
})()
