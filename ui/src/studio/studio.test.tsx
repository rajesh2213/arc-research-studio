import { describe, expect, it } from "vitest"
import { readRoute } from "../App"
import { chatWithProgramHref, studioHref } from "./studioRoutes"

describe("studio routes", () => {
  it("builds studio and conversation hrefs with program context", () => {
    expect(studioHref("lab", "hypotheses", { programId: "prog-aaaaaaaaaaaaaaaa" })).toBe(
      "#/p/lab/studio/hypotheses?program=prog-aaaaaaaaaaaaaaaa",
    )
    expect(
      chatWithProgramHref("lab", {
        programId: "prog-aaaaaaaaaaaaaaaa",
        conversationId: "conv-bbbbbbbbbbbbbbbb",
      }),
    ).toBe("#/p/lab/chat/conv-bbbbbbbbbbbbbbbb?program=prog-aaaaaaaaaaaaaaaa")
  })

  it("parses studio sections from hash", () => {
    location.hash = "#/p/lab/studio/evidence?program=prog-aaaaaaaaaaaaaaaa"
    expect(readRoute()).toEqual({ kind: "studio", project: "lab", section: "evidence" })
  })
})
