import { useState, type FormEvent } from "react"
import { health, type ApiFailure } from "../api"
import { disconnect, pair } from "../session"

export function Pairing({ notice }: { notice: (message: string) => void }) {
  const [value, setValue] = useState("")
  const [pending, setPending] = useState(false)
  const [error, setError] = useState("")

  async function submit(event: FormEvent) {
    event.preventDefault()
    setError("")
    notice("")
    setPending(true)
    pair(value)
    setValue("")
    try {
      await health()
    } catch (reason) {
      const failure = reason as ApiFailure
      setError(failure.message || "The launch token was not accepted.")
      disconnect()
    } finally {
      setPending(false)
    }
  }

  return (
    <section className="home-hero">
      <h1>Pair with ARC</h1>
      <p className="lede">
        The process that started ARC prints <code>ARC_LAUNCH_TOKEN</code> once.
        Paste it here. It stays in this tab until you disconnect.
      </p>
      <form onSubmit={submit}>
        <label htmlFor="launch-token">Launch token</label>
        <input
          id="launch-token"
          type="password"
          value={value}
          onChange={(event) => setValue(event.target.value)}
          autoComplete="off"
        />
        {error ? <p className="alert" role="alert">{error}</p> : null}
        <div className="actions">
          <button type="submit" disabled={pending || value.trim() === ""}>
            {pending ? "Checking…" : "Pair"}
          </button>
        </div>
      </form>
    </section>
  )
}