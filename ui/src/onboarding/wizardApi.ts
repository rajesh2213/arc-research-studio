import { request } from "../api"


export async function saveBudgets(
  name: string,
  body: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  return request(
    `/projects/${encodeURIComponent(name)}/settings/budgets`,
    { method: "PUT", body: JSON.stringify(body) },
  )
}