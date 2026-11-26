

export type ResearchSourcePrefs = {
  
  uploads: boolean
  
  web: boolean
}

const KEY = "arc-research-source-prefs"

export const DEFAULT_RESEARCH_SOURCE_PREFS: ResearchSourcePrefs = {
  uploads: true,
  web: true,
}

export function readResearchSourcePrefs(): ResearchSourcePrefs {
  try {
    const raw = localStorage.getItem(KEY)
    if (!raw) return { ...DEFAULT_RESEARCH_SOURCE_PREFS }
    const parsed = JSON.parse(raw) as Partial<ResearchSourcePrefs>
    return {
      uploads: parsed.uploads !== false,
      web: parsed.web !== false,
    }
  } catch {
    return { ...DEFAULT_RESEARCH_SOURCE_PREFS }
  }
}

export function writeResearchSourcePrefs(next: ResearchSourcePrefs): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(next))
    window.dispatchEvent(new Event("arc-research-source-prefs"))
  } catch {
    
  }
}
