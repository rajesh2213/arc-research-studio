import { AppShell, readRoute } from "./shell"

export function App() {
  return <AppShell />
}

export { readRoute }
export type { Route } from "./shell/routes"