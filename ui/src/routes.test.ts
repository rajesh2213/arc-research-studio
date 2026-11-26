import { afterEach, describe, expect, it } from "vitest"
import { labHref } from "./routes"

describe("labHref", () => {
  const originalHash = location.hash

  afterEach(() => {
    location.hash = originalHash
  })

  it("delegates to buildLabRunHref with conversation only when hash has no fleet keys", () => {
    location.hash = "#/p/demo/chat"
    expect(labHref("demo", "run-bbbbbbbbbbbbbbbb", "conv-chat0000000001")).toBe(
      "#/p/demo/lab/run/run-bbbbbbbbbbbbbbbb?conversation=conv-chat0000000001",
    )
  })

  it("forwards fleet keys from hash and merges conversation", () => {
    location.hash =
      "#/p/demo/chat/conv-old?" +
      "program=prog-cccccccccccccccc&seat=seat-eeeeeeeeeeeeeeee&attempt=att-aaaaaaaaaaaaaaaa"
    expect(labHref("demo", "run-bbbbbbbbbbbbbbbb", "conv-chat0000000001")).toBe(
      "#/p/demo/lab/run/run-bbbbbbbbbbbbbbbb?" +
        "conversation=conv-chat0000000001&" +
        "program=prog-cccccccccccccccc&" +
        "seat=seat-eeeeeeeeeeeeeeee&" +
        "attempt=att-aaaaaaaaaaaaaaaa",
    )
  })
})