import { afterEach, describe, expect, it } from "vitest"
import { THEME_STORAGE_KEY, applyTheme, readStoredTheme, setTheme, toggleTheme } from "./theme"

afterEach(() => {
  localStorage.clear()
  document.documentElement.removeAttribute("data-theme")
  document.documentElement.style.colorScheme = ""
})

describe("theme", () => {
  it("defaults to dark when nothing is stored", () => {
    expect(readStoredTheme()).toBe("dark")
  })

  it("persists and applies the selected theme", () => {
    setTheme("light")
    expect(localStorage.getItem(THEME_STORAGE_KEY)).toBe("light")
    expect(document.documentElement.dataset.theme).toBe("light")
    expect(document.documentElement.style.colorScheme).toBe("light")
    expect(readStoredTheme()).toBe("light")
  })

  it("toggles between dark and light", () => {
    applyTheme("dark")
    expect(toggleTheme("dark")).toBe("light")
    expect(document.documentElement.dataset.theme).toBe("light")
    expect(toggleTheme("light")).toBe("dark")
  })
})
