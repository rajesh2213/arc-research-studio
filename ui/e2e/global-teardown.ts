import fs from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"
import type { ChildProcess } from "node:child_process"

const here = path.dirname(fileURLToPath(import.meta.url))
const repoRoot = path.resolve(here, "../..")
const pidPath = path.join(repoRoot, "tests/e2e/.runtime/c21.server.pid")

export default async function globalTeardown() {
  const child = (globalThis as { __c21Child?: ChildProcess }).__c21Child
  if (child && !child.killed) {
    child.kill("SIGTERM")
  } else if (fs.existsSync(pidPath)) {
    const pid = Number(fs.readFileSync(pidPath, "utf8").trim())
    if (Number.isFinite(pid) && pid > 0) {
      try {
        process.kill(pid, "SIGTERM")
      } catch {
        
      }
    }
  }
}
