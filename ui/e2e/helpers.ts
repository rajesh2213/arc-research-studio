import fs from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"
import { expect, type Page } from "@playwright/test"

const here = path.dirname(fileURLToPath(import.meta.url))

export type C21Env = {
  base_url: string
  launch_token: string
  project: string
  program_id: string
}

export function loadEnv(): C21Env {
  const authPath = path.join(here, ".auth.json")
  if (!fs.existsSync(authPath)) {
    throw new Error("Missing ui/e2e/.auth.json — global setup did not run")
  }
  return JSON.parse(fs.readFileSync(authPath, "utf8")) as C21Env
}

export async function pairAndOpenWorkspace(page: Page, env: C21Env) {
  const consoleErrors: string[] = []
  page.on("pageerror", (err) => consoleErrors.push(String(err)))
  page.on("console", (msg) => {
    if (msg.type() === "error") consoleErrors.push(msg.text())
  })

  await page.goto(env.base_url + "/")
  await expect(page.getByRole("heading", { name: /Pair with ARC/i })).toBeVisible()
  await page.getByLabel(/Launch token/i).fill(env.launch_token)
  await page.getByRole("button", { name: /Pair/i }).click()
  await expect(page.getByRole("link", { name: env.project })).toBeVisible({ timeout: 30_000 })
  await page.getByRole("link", { name: env.project }).click()
  await expect(page.getByRole("heading", { name: "Research Studio" })).toBeVisible({
    timeout: 30_000,
  })
  return consoleErrors
}

export async function bindProgramInChat(page: Page, env: C21Env, conversationId?: string | null) {
  const path = conversationId
    ? `#/p/${encodeURIComponent(env.project)}/chat/${encodeURIComponent(conversationId)}`
    : `#/p/${encodeURIComponent(env.project)}/chat`
  const hash = `${path}?program=${encodeURIComponent(env.program_id)}`
  await page.evaluate((next) => {
    location.hash = next
  }, hash)
  await page.waitForTimeout(400)
  await expect(page.getByRole("heading", { name: "Research Studio" })).toBeVisible()
}

export function conversationIdFromPath(pathOrUrl: string): string | null {
  const match = pathOrUrl.match(/\/chat\/(conv-[a-z0-9]+)/i)
  return match?.[1] || null
}

export function withProgram(pathOrUrl: string, env: C21Env): string {
  const base = pathOrUrl.startsWith("http") ? pathOrUrl : env.base_url + pathOrUrl
  const url = new URL(base)
  
  const raw = url.hash.replace(/^#/, "") || "/"
  const qIndex = raw.indexOf("?")
  const path = qIndex >= 0 ? raw.slice(0, qIndex) : raw
  const params = new URLSearchParams(qIndex >= 0 ? raw.slice(qIndex + 1) : "")
  params.set("program", env.program_id)
  return `${env.base_url}/#${path}?${params.toString()}`
}

export async function sendChat(page: Page, text: string) {
  const box = page.getByLabel(/^Message$/i)
  await box.fill(text)
  await page.getByRole("button", { name: /^Send$/i }).click()
}

export function planRequestText(): string {
  return (
    "Create a research plan to compare retrieval strategies for technical-document "
    + "question answering under a constrained inference budget."
  )
}
