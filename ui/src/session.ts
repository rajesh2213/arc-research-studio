

type Listener = () => void

let token: string | null = null
const listeners = new Set<Listener>()

export function subscribe(listener: Listener): () => void {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

export function pairedSnapshot(): "paired" | "signed-out" {
  return token === null ? "signed-out" : "paired"
}

export function currentToken(): string | null {
  return token
}

export function pair(value: string): void {
  token = value.trim()
  listeners.forEach((listener) => listener())
}

export function disconnect(): void {
  token = null
  listeners.forEach((listener) => listener())
}
