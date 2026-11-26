import { describe, expect, it } from "vitest"
import { consumeSse, retryDelay } from "./sse"

const EVENT = "event-" + "ab".repeat(16)

describe("stored event frames", () => {
  it("parses comments, multiple fields, and frame boundaries", () => {
    const parsed = consumeSse(`id: ${EVENT}\nevent: stage\ndata: {"sequence":0}\ndata: {"tail":true}\n\n: caught-up\n\npartial`)
    expect(parsed.rest).toBe("partial")
    expect(parsed.frames[0]).toEqual({ id: EVENT, event: "stage", data: "{\"sequence\":0}\n{\"tail\":true}" })
    expect(parsed.frames[1]?.comment).toBe("caught-up")
  })

  it("keeps retry delays bounded", () => {
    expect(retryDelay(0)).toBe(250)
    expect(retryDelay(1)).toBe(500)
    expect(retryDelay(5)).toBe(8000)
    expect(retryDelay(9)).toBe(8000)
  })
})
