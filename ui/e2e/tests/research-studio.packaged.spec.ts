import { expect, test, type Page } from "@playwright/test"
import {
  bindProgramInChat,
  conversationIdFromPath,
  loadEnv,
  pairAndOpenWorkspace,
  planRequestText,
  sendChat,
  withProgram,
  type C21Env,
} from "../helpers"

async function openChat(page: Page, env: C21Env, conversationId?: string | null) {
  await pairAndOpenWorkspace(page, env)
  await bindProgramInChat(page, env, conversationId)
}

async function openStudio(page: Page, env: C21Env, section: string, extra = "") {
  await page.goto(env.base_url + "/")
  await page.getByLabel(/Launch token/i).fill(env.launch_token)
  await page.getByRole("button", { name: /Pair/i }).click()
  await expect(
    page.getByRole("link", { name: env.project }).or(page.getByRole("heading", { name: "Research Studio" })),
  ).toBeVisible({ timeout: 30_000 })
  await page.goto(
    `${env.base_url}/#/p/${encodeURIComponent(env.project)}/studio/${section}?program=${encodeURIComponent(env.program_id)}${extra}`,
  )
  await expect(page.getByTestId("research-studio")).toBeVisible({ timeout: 30_000 })
}

test.describe("C2.1 packaged Research Studio journey", () => {
  test.describe.configure({ mode: "serial" })
  let env: C21Env
  let conversationId: string | null = null
  let planId = ""

  test.beforeAll(() => {
    env = loadEnv()
  })

  test("A — startup, pair, Program-bound conversation", async ({ page }) => {
    const consoleErrors = await pairAndOpenWorkspace(page, env)
    await bindProgramInChat(page, env)
    
    
    await expect(page.getByRole("link", { name: "Research" }).first()).toBeVisible()
    await expect(page.getByRole("link", { name: "Fleet" }).first()).toBeVisible()
    await expect(page.getByRole("heading", { name: "Research Studio" })).toBeVisible()
    expect(page.url()).toContain(`program=${env.program_id}`)
    expect(consoleErrors.filter((e) => !/favicon|Download the React DevTools/i.test(e)).length).toBeLessThan(8)
  })

  test("B — ordinary question does not create Architect proposal", async ({ page }) => {
    await openChat(page, env)
    await sendChat(page, "What is retrieval-augmented generation in one sentence?")
    await expect(page.locator(".chat-bubble.assistant").first()).toBeVisible({ timeout: 60_000 })
    await expect(page.getByTestId("c1-proposal-card")).toHaveCount(0)
    conversationId = conversationIdFromPath(page.url())
    expect(conversationId).toBeTruthy()
  })

  test("C — clarification then grounded Architect proposal", async ({ page }) => {
    await openChat(page, env, conversationId)

    await sendChat(page, "Create a research plan")
    await expect(page.getByTestId("c1-clarification-card")).toBeVisible({ timeout: 60_000 })

    await sendChat(page, planRequestText())
    const card = page.getByTestId("c1-proposal-card").last()
    await expect(card).toBeVisible({ timeout: 90_000 })
    await expect(card.locator(".badge").filter({ hasText: /^proposed$/i })).toBeVisible()
    await expect(card.locator("code").filter({ hasText: /^aplan-/ })).toBeVisible()
    await expect(card.locator(".research-card-note")).toContainText(/remain proposed|separately/i)
    planId = ((await card.locator("code").filter({ hasText: /^aplan-/ }).first().textContent()) || "").trim()
    expect(planId.startsWith("aplan-")).toBeTruthy()
    conversationId = conversationIdFromPath(page.url()) || conversationId
  })

  test("D — open proposal in Studio Architect", async ({ page }) => {
    await openChat(page, env, conversationId)
    const open = page.getByTestId("c1-open-proposal")
    await expect(open).toBeVisible({ timeout: 30_000 })
    await open.click()
    await expect(page.getByTestId("research-studio")).toBeVisible({ timeout: 30_000 })
    await expect(page.getByTestId("studio-architect")).toBeVisible()
    if (planId) await expect(page.getByText(planId).first()).toBeVisible()
  })

  test("E — cross-resource Studio navigation", async ({ page }) => {
    const sections = [
      "overview",
      "architect",
      "hypotheses",
      "workstreams",
      "experiments",
      "evidence",
      "synthesis",
      "evaluations",
      "activity",
    ]
    for (const section of sections) {
      await openStudio(page, env, section)
      await expect(page.locator(".studio-nav a.active")).toBeVisible()
    }
    await openStudio(page, env, "hypotheses", "&resource=hyp-doesnotexist000")
    await expect(page.getByTestId("research-studio")).toBeVisible()
  })

  test("F — conversation continuity after Studio + refresh", async ({ page }) => {
    expect(conversationId).toBeTruthy()
    await page.goto(env.base_url + "/")
    await page.getByLabel(/Launch token/i).fill(env.launch_token)
    await page.getByRole("button", { name: /Pair/i }).click()
    await page.goto(
      withProgram(
        `#/p/${encodeURIComponent(env.project)}/chat/${encodeURIComponent(conversationId!)}`,
        env,
      ),
    )
    await expect(page.getByTestId("c1-proposal-card")).toBeVisible({ timeout: 30_000 })
    await page.reload()
    await page.getByLabel(/Launch token/i).fill(env.launch_token)
    await page.getByRole("button", { name: /Pair/i }).click()
    await page.goto(
      withProgram(
        `#/p/${encodeURIComponent(env.project)}/chat/${encodeURIComponent(conversationId!)}`,
        env,
      ),
    )
    await expect(page.getByTestId("c1-proposal-card").first()).toBeVisible({ timeout: 30_000 })
    await expect(page.locator(".chat-bubble.user").filter({ hasText: planRequestText().slice(0, 24) }).first()).toBeVisible()
  })

  test("G — approve then arm are separate; no Attempt auto-start", async ({ page }) => {
    const extra = planId ? `&plan=${encodeURIComponent(planId)}` : ""
    await openStudio(page, env, "architect", extra)
    await expect(page.getByTestId("architect-panel")).toBeVisible({ timeout: 30_000 })

    const approve = page.locator(`[data-testid^="architect-approve-"]`).first()
    await expect(approve).toBeVisible({ timeout: 20_000 })
    await approve.click()
    await expect(page.getByTestId("architect-approved-plans")).toBeVisible({ timeout: 30_000 })

    const arm = page.locator(`[data-testid^="architect-arm-"]`).first()
    await expect(arm).toBeVisible()
    await expect(arm).toHaveText(/^\s*Arm plan\s*$/)
    await expect(arm).toBeEnabled({ timeout: 20_000 })
    page.once("dialog", (dialog) => {
      expect(dialog.message()).toMatch(/does not prepare an Attempt/i)
      void dialog.accept()
    })
    await arm.click()
    await expect(page.getByTestId("architect-status")).toContainText(/armed/i, { timeout: 45_000 })
    await expect(page.getByTestId("attempt-status-panel")).toHaveCount(0)
  })

  test("H — keyboard focus reaches Studio navigation", async ({ page }) => {
    await openStudio(page, env, "overview")
    const firstNav = page.locator(".studio-nav-list a").first()
    await firstNav.focus()
    await expect(firstNav).toBeFocused()
    await page.keyboard.press("Tab")
    const focusedTag = await page.evaluate(() => document.activeElement?.tagName.toLowerCase() || "")
    expect(["a", "button", "input", "textarea", "select"]).toContain(focusedTag)
  })

  test("responsive — no unintended horizontal overflow", async ({ page }) => {
    await openStudio(page, env, "overview")
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth + 2,
    )
    expect(overflow).toBeFalsy()
    await openStudio(page, env, "architect")
    const overflowArchitect = await page.evaluate(
      () => document.documentElement.scrollWidth > document.documentElement.clientWidth + 2,
    )
    expect(overflowArchitect).toBeFalsy()
  })
})
