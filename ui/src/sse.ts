

export type SseFrame = {
  id?: string
  event?: string
  data?: string
  comment?: string
}

export function retryDelay(attempt: number): number {
  const step = Math.min(Math.max(attempt, 0), 5)
  return 250 * 2 ** step
}

export function consumeSse(buffer: string): { frames: SseFrame[]; rest: string } {
  const normalized = buffer.replace(/\r\n/g, "\n").replace(/\r/g, "\n")
  const parts = normalized.split("\n\n")
  const rest = parts.pop() ?? ""
  return { frames: parts.filter((part) => part.length > 0).map(parseFrame), rest }
}

function parseFrame(block: string): SseFrame {
  const frame: SseFrame = {}
  const data: string[] = []
  const comments: string[] = []
  for (const line of block.split("\n")) {
    if (line.startsWith(":")) {
      comments.push(line.slice(1).replace(/^ /, ""))
      continue
    }
    const splitAt = line.indexOf(":")
    const field = splitAt === -1 ? line : line.slice(0, splitAt)
    const raw = splitAt === -1 ? "" : line.slice(splitAt + 1).replace(/^ /, "")
    if (field === "id") frame.id = raw
    else if (field === "event") frame.event = raw
    else if (field === "data") data.push(raw)
  }
  if (data.length > 0) frame.data = data.join("\n")
  if (comments.length > 0) frame.comment = comments.join("\n")
  return frame
}
