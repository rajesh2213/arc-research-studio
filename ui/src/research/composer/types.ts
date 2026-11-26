export type SourceScope = {
  uploads: boolean
  corpus: boolean
  web: boolean
}

export type ComposerAttachment = {
  localId: string
  name: string
  mediaType: string
  sizeBytes: number
  status: "pending" | "uploading" | "ready" | "error"
  documentId?: string
  sourcePath?: string
  attachmentId?: string
  error?: string
}

export type ComposerSourceRef = {
  kind: "url" | "doi"
  value: string
  label?: string
  status?: string
}

export const DEFAULT_SOURCE_SCOPE: SourceScope = {
  uploads: true,
  corpus: true,
  web: true,
}