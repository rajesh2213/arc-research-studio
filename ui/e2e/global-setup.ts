import { spawn, type ChildProcess } from "node:child_process"
import fs from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"

const here = path.dirname(fileURLToPath(import.meta.url))
const repoRoot = path.resolve(here, "../..")
const envPath = path.join(repoRoot, "tests/e2e/.runtime/c21.env.json")
const pidPath = path.join(repoRoot, "tests/e2e/.runtime/c21.server.pid")

function pythonBin(): string {
  const win = path.join(repoRoot, ".venv/Scripts/python.exe")
  const unix = path.join(repoRoot, ".venv/bin/python")
  if (fs.existsSync(win)) return win
  if (fs.existsSync(unix)) return unix
  return "python"
}

async function waitForEnv(timeoutMs: number): Promise<Record<string, string>> {
  const start = Date.now()
  while (Date.now() - start < timeoutMs) {
    if (fs.existsSync(envPath)) {
      const raw = fs.readFileSync(envPath, "utf8")
      try {
        const parsed = JSON.parse(raw) as Record<string, string>
        if (parsed.base_url && parsed.launch_token && parsed.program_id) return parsed
      } catch {
        
      }
    }
    await new Promise((resolve) => setTimeout(resolve, 250))
  }
  throw new Error(`C2.1 harness did not write ${envPath} within ${timeoutMs}ms`)
}

export default async function globalSetup() {
  fs.mkdirSync(path.dirname(envPath), { recursive: true })
  if (fs.existsSync(envPath)) fs.unlinkSync(envPath)

  const child: ChildProcess = spawn(
    pythonBin(),
    [path.join(repoRoot, "tests/e2e/c21_server.py"), "--port", "0"],
    {
      cwd: repoRoot,
      env: { ...process.env, PYTHONUNBUFFERED: "1", PYTHONPATH: path.join(repoRoot, "src") },
      stdio: ["ignore", "pipe", "pipe"],
    },
  )

  let stderr = ""
  child.stderr?.on("data", (chunk: Buffer) => {
    stderr += chunk.toString("utf8")
  })
  child.stdout?.on("data", (chunk: Buffer) => {
    process.stdout.write(`[c21-server] ${chunk.toString("utf8")}`)
  })

  child.on("exit", (code) => {
    if (code && code !== 0) {
      process.stderr.write(`c21_server exited early (${code}): ${stderr}\n`)
    }
  })

  if (child.pid) {
    fs.writeFileSync(pidPath, String(child.pid), "utf8")
  }

  const env = await waitForEnv(60_000)
  fs.writeFileSync(
    path.join(here, ".auth.json"),
    JSON.stringify(env, null, 2),
    "utf8",
  )
  ;(globalThis as { __c21Child?: ChildProcess }).__c21Child = child
}
