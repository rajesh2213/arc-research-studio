import { createRoot } from "react-dom/client"
import { App } from "./App"
import { applyTheme, readStoredTheme } from "./theme"
import "./styles.css"

applyTheme(readStoredTheme())

const root = document.getElementById("root")
if (root) createRoot(root).render(<App />)
