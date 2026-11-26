import { useEffect, useRef, useState, type FormEvent, type KeyboardEvent } from "react"
import {
  applyIntervention,
  approveRun,
  cancelAttempt,
  cancelRun,
  createConversation,
  deleteConversation,
  followRunEvents,
  getAttempt,
  getConversation,
  listBranches,
  listConversations,
  listStoredArtifacts,
  pauseRun,
  resumeRun,
  type ApiFailure,
  retryAttempt,
  runArtifacts,
  runStatus,
} from "./api"
import {
  ContextRail,
  persistContextRailCollapsed,
  readContextRailCollapsed,
} from "./contextRail"
import { MessageBody, shouldSkipDuplicateExecutionResultsMessage } from "./researchCards"
import { parseHashQuery } from "./routes"
import type {
  AttemptRef,
  AttemptStatus,
  ChatMessageResponse,
  ConversationMessage,
  ConversationSummary,
  ConversationThread,
  CostMode,
  LineageBranch,
  RunEvent,
  RunStatus,
} from "./types"
import { Alert } from "./views"
import {
  ResearchComposer,
  composerAttachmentMetadata,
  composerSourceRefs,
  postComposerMessage,
  type ComposerDraft,
} from "./research/composer"

function readAttemptRefFromHash(): AttemptRef | null {
  const query = parseHashQuery()
  const programId = query.get("program")
  const taskId = query.get("task")
  const attemptId = query.get("attempt")
  if (!programId || !taskId || !attemptId) return null
  if (!programId.startsWith("prog-") || !taskId.startsWith("task-") || !attemptId.startsWith("att-")) {
    return null
  }
  return { programId, taskId, attemptId }
}

function readProgramIdFromHash(): string | null {
  const programId = parseHashQuery().get("program")
  if (!programId || !programId.startsWith("prog-")) return null
  return programId
}

function readSeatIdFromHash(): string | null {
  const seatId = parseHashQuery().get("seat")
  if (!seatId || !seatId.startsWith("seat-")) return null
  return seatId
}

function writeHashParams(mutate: (params: URLSearchParams) => void) {
  const params = parseHashQuery()
  mutate(params)
  const hash = location.hash.replace(/^#/, "")
  const path = hash.split("?")[0] || "/"
  const query = params.toString()
  location.hash = query ? `#${path}?${query}` : `#${path}`
}


function navigateToChat(project: string, nextConversationId: string) {
  const params = parseHashQuery()
  const query = params.toString()
  const path = `/p/${encodeURIComponent(project)}/chat/${encodeURIComponent(nextConversationId)}`
  location.hash = query ? `#${path}?${query}` : `#${path}`
}

export function ChatWorkspace({ name, conversationId }: { name: string; conversationId?: string }) {
  const [threads, setThreads] = useState<ConversationSummary[] | null>(null)
  const [thread, setThread] = useState<ConversationThread | null>(null)
  const [draft, setDraft] = useState("")
  const [costMode, setCostMode] = useState<CostMode>("balanced")
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<ApiFailure | null>(null)
  const [runId, setRunId] = useState<string | null>(null)
  const [status, setStatus] = useState<RunStatus | null>(null)
  const [events, setEvents] = useState<RunEvent[]>([])
  const [artifacts, setArtifacts] = useState<Record<string, unknown> | null>(null)
  const [stored, setStored] = useState<{ artifact_id: string; kind: string; media_type: string }[]>([])
  const [connection, setConnection] = useState("")
  const [branches, setBranches] = useState<LineageBranch[]>([])
  const [controlPending, setControlPending] = useState("")
  const [attemptRef, setAttemptRef] = useState<AttemptRef | null>(() => readAttemptRefFromHash())
  const [attempt, setAttempt] = useState<AttemptStatus | null>(null)
  const [attemptPending, setAttemptPending] = useState("")
  const [programId, setProgramId] = useState<string | null>(() => readProgramIdFromHash())
  const [selectedSeatId, setSelectedSeatId] = useState<string | null>(() => readSeatIdFromHash())
  const [railCollapsed, setRailCollapsed] = useState(() => {
    if (!runId) return true
    const pref = readContextRailCollapsed()
    return pref ?? false
  })
  const bottom = useRef<HTMLDivElement | null>(null)
  const composeRef = useRef<HTMLFormElement | null>(null)

  useEffect(() => {
    const onHash = () => {
      setAttemptRef(readAttemptRefFromHash())
      setProgramId(readProgramIdFromHash())
      setSelectedSeatId(readSeatIdFromHash())
    }
    window.addEventListener("hashchange", onHash)
    return () => window.removeEventListener("hashchange", onHash)
  }, [])

  useEffect(() => {
    if (!attemptRef) {
      setAttempt(null)
      return
    }
    const controller = new AbortController()
    const refresh = () => {
      getAttempt(name, attemptRef.programId, attemptRef.taskId, attemptRef.attemptId, controller.signal)
        .then((next) => {
          if (controller.signal.aborted) return
          setAttempt(next)
          if (next.run_id && !runId) setRunId(next.run_id)
        })
        .catch(() => undefined)
    }
    refresh()
    const timer = window.setInterval(refresh, 2000)
    return () => {
      controller.abort()
      window.clearInterval(timer)
    }
  }, [name, attemptRef, runId])

  useEffect(() => {
    const pref = readContextRailCollapsed()
    if (runId || attemptRef || programId) {
      if (pref === null) setRailCollapsed(false)
      else setRailCollapsed(pref)
    } else {
      setRailCollapsed(true)
    }
  }, [runId, attemptRef, programId])

  useEffect(() => {
    const controller = new AbortController()
    listConversations(name, controller.signal)
      .then((items) => {
        if (!controller.signal.aborted) setThreads(items)
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
    listBranches(name, controller.signal)
      .then((items) => {
        if (!controller.signal.aborted) setBranches(items)
      })
      .catch(() => undefined)
    return () => controller.abort()
  }, [name])

  useEffect(() => {
    if (!conversationId) {
      setThread(null)
      return
    }
    const controller = new AbortController()
    getConversation(name, conversationId, controller.signal)
      .then((next) => {
        if (controller.signal.aborted) return
        setThread(next)
        if (next.active_run_id) setRunId(next.active_run_id)
        const bound =
          typeof next.program_id === "string" && next.program_id.startsWith("prog-")
            ? next.program_id
            : null
        if (bound && !readProgramIdFromHash()) {
          writeHashParams((params) => {
            params.set("program", bound)
          })
          setProgramId(bound)
        }
      })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(asFailure(reason))
      })
    return () => controller.abort()
  }, [name, conversationId])

  useEffect(() => {
    const node = bottom.current
    if (node && typeof node.scrollIntoView === "function") {
      node.scrollIntoView({ block: "end" })
    }
  }, [thread?.messages.length])

  useEffect(() => {
    if (!runId) {
      setStatus(null)
      setEvents([])
      setArtifacts(null)
      setStored([])
      setConnection("")
      return
    }
    const controller = new AbortController()
    const cursor = { id: null as string | null }
    const refresh = () => {
      runStatus(name, runId, controller.signal).then(setStatus).catch(() => undefined)
      runArtifacts(name, runId, controller.signal).then(setArtifacts).catch(() => undefined)
      listStoredArtifacts(name, runId, controller.signal).then(setStored).catch(() => undefined)
    }
    refresh()
    void followRunEvents({
      project: name,
      runId,
      signal: controller.signal,
      cursor: () => cursor.id,
      onEvent: (event) => {
        cursor.id = event.event_id
        setEvents((current) => [...current, event].sort((left, right) => left.sequence - right.sequence))
        refresh()
      },
      onCaughtUp: () => {
        setConnection("Event history is caught up")
        refresh()
      },
      onReplayUnavailable: () => {
        setConnection("Event history cannot be replayed from the last event")
        refresh()
      },
      onConnection: (state) => {
        if (state === "connected") setConnection("Receiving stored events")
        if (state === "reconnecting") setConnection("Reconnecting to stored events")
        if (state === "closed") setConnection("Event stream closed")
      },
    })
    return () => controller.abort()
  }, [name, runId])

  async function ensureThread(): Promise<string> {
    if (conversationId) return conversationId
    const created = await createConversation(name)
    navigateToChat(name, created.conversation_id)
    return created.conversation_id
  }

  async function startNew() {
    setError(null)
    setPending(true)
    try {
      const created = await createConversation(name)
      setThreads((current) => [
        {
          conversation_id: created.conversation_id,
          title: created.title,
          created_at: created.created_at,
          updated_at: created.updated_at,
          active_run_id: created.active_run_id,
          message_count: 0,
        },
        ...(current || []),
      ])
      navigateToChat(name, created.conversation_id)
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  async function removeEmptyThread(targetId: string) {
    setError(null)
    setPending(true)
    try {
      await deleteConversation(name, targetId)
      const refreshed = await listConversations(name)
      setThreads(refreshed)
      if (conversationId === targetId) {
        const next = refreshed[0]?.conversation_id
        if (next) navigateToChat(name, next)
        else location.hash = `#/p/${encodeURIComponent(name)}/chat`
      }
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  async function submit(event: FormEvent, bundle?: ComposerDraft) {
    event.preventDefault()
    const text = (bundle?.text ?? draft).trim()
    if (!text || pending) return
    setError(null)
    setPending(true)
    try {
      const id = await ensureThread()
      const boundProgram =
        programId
        || (typeof thread?.program_id === "string" ? thread.program_id : null)
      const refs = thread?.resource_refs || {}
      const priorPlan =
        typeof refs.architect_plan_id === "string" ? refs.architect_plan_id : undefined
      const scope = bundle?.sourceScope
      const response = (await postComposerMessage(name, id, text, {
        start_run: true,
        cost_mode: costMode || "balanced",
        program_id: boundProgram || undefined,
        plan_id: priorPlan,
        attachments: bundle ? composerAttachmentMetadata(bundle) : undefined,
        source_refs: bundle ? composerSourceRefs(bundle) : undefined,
        source_scope: scope
          ? { uploads: scope.uploads, corpus: scope.corpus, web: scope.web }
          : undefined,
      })) as ChatMessageResponse
      setDraft("")
      setThread(response.conversation)
      if (response.run?.run_id) setRunId(response.run.run_id)
      const c1Plan =
        response.c1?.plan_id
        || (typeof response.assistant_message?.metadata?.plan_id === "string"
          ? response.assistant_message.metadata.plan_id
          : null)
      const conversationProgram =
        typeof response.conversation?.program_id === "string"
          ? response.conversation.program_id
          : null
      const c1Program =
        conversationProgram
        || boundProgram
        || (typeof response.assistant_message?.metadata?.program_id === "string"
          ? response.assistant_message.metadata.program_id
          : null)
      if (c1Program) {
        writeHashParams((params) => {
          params.set("program", c1Program)
          if (c1Plan) params.set("plan", c1Plan)
        })
        setProgramId(c1Program)
      } else if (c1Plan && programId) {
        writeHashParams((params) => {
          params.set("program", programId)
          params.set("plan", c1Plan)
        })
      }
      const refreshed = await listConversations(name)
      setThreads(refreshed)
      try {
        setBranches(await listBranches(name))
      } catch {
        setBranches([])
      }
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setPending(false)
    }
  }

  function onComposeKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault()
      if (!pending && draft.trim() !== "") {
        composeRef.current?.requestSubmit()
      }
    }
  }

  function onToggleRail() {
    setRailCollapsed((current) => {
      const next = !current
      persistContextRailCollapsed(next)
      return next
    })
  }

  async function runControl(label: string, work: () => Promise<RunStatus>) {
    if (!runId) return
    setControlPending(label)
    setError(null)
    try {
      const next = await work()
      setStatus(next)
    } catch (reason) {
      setError(asFailure(reason))
    } finally {
      setControlPending("")
    }
  }

  return (
    <section className="chat-workspace">
      <div className="bar">
        <h1>Research Studio</h1>
        <span className="actions">
          <button type="button" className="quiet" onClick={startNew} disabled={pending}>New chat</button>
          <a
            className="button quiet"
            href={
              programId
                ? `#/p/${encodeURIComponent(name)}/fleet?program=${encodeURIComponent(programId)}`
                : `#/p/${encodeURIComponent(name)}/fleet`
            }
          >
            Fleet
          </a>
          <a
            className="button quiet"
            href={
              runId
                ? `#/p/${encodeURIComponent(name)}/lab/run/${encodeURIComponent(runId)}`
                : `#/p/${encodeURIComponent(name)}/lab`
            }
          >
            Lab
          </a>
          {programId ? (
            <a
              className="button quiet"
              href={`#/p/${encodeURIComponent(name)}/studio/overview?program=${encodeURIComponent(programId)}${
                conversationId ? `&conversation=${encodeURIComponent(conversationId)}` : ""
              }`}
              title="Program research overview"
            >
              Overview
            </a>
          ) : null}
          <a className="button quiet chat-ask-link" href={`#/p/${encodeURIComponent(name)}/ask`} title="Structured research form">Form</a>
        </span>
      </div>
      {error ? <Alert failure={error} onRetry={() => location.reload()} /> : null}
      <div className={`chat-layout${railCollapsed ? " chat-layout-rail-collapsed" : ""}`}>
        <aside className="chat-threads panel">
          <h2>Threads</h2>
          {threads === null ? <p className="muted">Loading…</p> : null}
          {threads && threads.length === 0 ? <p className="muted">No conversations yet.</p> : null}
          <ul className="thread-list">
            {(threads || []).map((item) => (
              <li key={item.conversation_id} className="thread-list-item">
                <a
                  className={item.conversation_id === conversationId ? "active" : undefined}
                  href={`#/p/${encodeURIComponent(name)}/chat/${encodeURIComponent(item.conversation_id)}`}
                >
                  {item.title}
                  <span className="muted">{item.message_count} messages</span>
                </a>
                {item.message_count === 0 ? (
                  <button
                    type="button"
                    className="quiet thread-delete"
                    title="Delete empty chat"
                    aria-label={`Delete empty chat ${item.title}`}
                    disabled={pending}
                    onClick={() => void removeEmptyThread(item.conversation_id)}
                  >
                    Delete
                  </button>
                ) : null}
              </li>
            ))}
          </ul>
        </aside>

        <div className="chat-main panel">
          <h2>{thread?.title || "Conversation"}</h2>
          <div className="chat-messages" role="log" aria-live="polite">
            {!thread || thread.messages.length === 0 ? (
              <div className="chat-empty">
                <p className="chat-empty-lede">
                  Describe an idea or a research gap in plain language. ARC will explain the plan and start an investigation when it can.
                </p>
                <p className="muted chat-empty-hint">Try one of these:</p>
                <ul className="chat-example-goals">
                  <li>Compare two methods on a benchmark you care about</li>
                  <li>Summarize what is known — and what is not — about a mechanism</li>
                  <li>Turn a vague hunch into a falsifiable research question</li>
                </ul>
              </div>
            ) : null}
            {(thread?.messages || []).map((message, index) => {
              const messages = thread?.messages || []
              if (shouldSkipDuplicateExecutionResultsMessage(messages, index)) {
                return null
              }
              return (
                <ChatBubble
                  key={message.message_id}
                  message={message}
                  project={name}
                  conversationId={conversationId ?? thread?.conversation_id}
                />
              )
            })}
            <div ref={bottom} />
          </div>
          <ResearchComposer
            project={name}
            draft={draft}
            onDraftChange={setDraft}
            costMode={costMode}
            onCostModeChange={(value) => setCostMode(value as CostMode)}
            pending={pending}
            formRef={composeRef}
            onComposeKeyDown={onComposeKeyDown}
            onSubmit={submit}
            onComposerError={(message) => {
              if (!message) {
                setError(null)
                return
              }
              setError({ status: 400, code: "composer_error", message, fields: [] })
            }}
          />
        </div>

        <ContextRail
          name={name}
          conversationId={conversationId ?? thread?.conversation_id}
          runId={runId}
          collapsed={railCollapsed}
          onToggle={onToggleRail}
          status={status}
          events={events}
          artifacts={artifacts}
          stored={stored}
          connection={connection}
          branches={branches}
          controlPending={controlPending}
          canControlRun={canControl}
          pendingApprovals={pendingApprovals}
          attempt={attempt}
          attemptPending={attemptPending}
          showProgramOperator
          programId={programId}
          selectedSeatId={selectedSeatId}
          conversationProgramId={
            typeof thread?.program_id === "string" ? thread.program_id : null
          }
          onOpenProgram={(nextProgramId) => {
            writeHashParams((params) => {
              params.set("program", nextProgramId)
              params.delete("seat")
            })
          }}
          onProgramLinked={(nextProgramId) => {
            setThread((current) =>
              current ? { ...current, program_id: nextProgramId } : current,
            )
            writeHashParams((params) => {
              params.set("program", nextProgramId)
              params.delete("seat")
            })
            setProgramId(nextProgramId)
          }}
          onSelectSeat={(seatId) => {
            writeHashParams((params) => {
              if (programId) params.set("program", programId)
              if (seatId) params.set("seat", seatId)
              else params.delete("seat")
            })
          }}
          onFocusAttempt={(ref) => {
            setAttemptRef(ref)
            writeHashParams((params) => {
              params.set("program", ref.programId)
              params.set("task", ref.taskId)
              params.set("attempt", ref.attemptId)
              if (selectedSeatId) params.set("seat", selectedSeatId)
            })
          }}
          onCancelAttempt={
            attemptRef && attempt
              ? () => {
                  if (!window.confirm("Cancel this task attempt?")) return
                  setAttemptPending("cancel")
                  cancelAttempt(name, attemptRef.programId, attemptRef.taskId, attemptRef.attemptId)
                    .then((next) => setAttempt(next))
                    .catch((reason: unknown) => setError(asFailure(reason)))
                    .finally(() => setAttemptPending(""))
                }
              : undefined
          }
          onRetryAttempt={
            attemptRef && attempt
              ? () => {
                  if (!window.confirm("Retry creates a new Attempt (prior Attempt stays intact). Continue?")) return
                  setAttemptPending("retry")
                  retryAttempt(name, attemptRef.programId, attemptRef.taskId, attemptRef.attemptId, true)
                    .then((next) => {
                      setAttempt(next)
                      setAttemptRef({
                        programId: next.program_id,
                        taskId: next.task_id,
                        attemptId: next.attempt_id,
                      })
                      if (next.run_id) setRunId(next.run_id)
                      writeHashParams((params) => {
                        params.set("program", next.program_id)
                        params.set("task", next.task_id)
                        params.set("attempt", next.attempt_id)
                        if (next.seat_id) params.set("seat", next.seat_id)
                      })
                    })
                    .catch((reason: unknown) => setError(asFailure(reason)))
                    .finally(() => setAttemptPending(""))
                }
              : undefined
          }
          onPause={() => void runControl("pause", () => pauseRun(name, runId!))}
          onResume={() => void runControl("resume", () => resumeRun(name, runId!))}
          onCancel={() => {
            if (!window.confirm("Cancel this research run?")) return
            void runControl("cancel", () => cancelRun(name, runId!))
          }}
          onBranch={() => {
            const hypothesis = window.prompt("Try a different hypothesis (prior evidence kept):")
            if (!hypothesis || !hypothesis.trim() || !runId) return
            void runControl("branch", async () => {
              await applyIntervention(name, {
                intent: "revise_hypothesis",
                run_id: runId,
                note: hypothesis.trim(),
                payload: { hypothesis: hypothesis.trim() },
                conversation_id: conversationId,
                pause_first: true,
              })
              const next = await listBranches(name)
              setBranches(next)
              return runStatus(name, runId)
            })
          }}
          onApprove={() => {
            const item = pendingApprovals(events)[0]
            if (!item || !runId) return
            void runControl("approve", () => approveRun(name, runId, {
              action_id: item.action_id,
              action_type: item.action_type,
              decision: "approved",
              decision_id: `decision-${Date.now().toString(36)}`,
            }))
          }}
        />
      </div>
    </section>
  )
}

function ChatBubble({
  message,
  project,
  conversationId,
}: {
  message: ConversationMessage
  project: string
  conversationId?: string
}) {
  return (
    <div className={`chat-bubble ${message.role}`}>
      {message.role === "assistant" ? (
        <p className="chat-role">ARC</p>
      ) : null}
      {message.role === "assistant" ? (
        <MessageBody message={message} project={project} conversationId={conversationId} />
      ) : (
        <p>{message.text}</p>
      )}
      {message.metadata?.run_id && classifyNeedsRawRun(message) ? (
        <p className="muted">Linked run <code>{String(message.metadata.run_id)}</code></p>
      ) : null}
    </div>
  )
}

function classifyNeedsRawRun(message: ConversationMessage): boolean {
  const meta = message.metadata || {}
  return !meta.formalisation && !meta.invent_proposal && !meta.proposal_id && !meta.gate
}

function asFailure(reason: unknown): ApiFailure {
  if (reason && typeof reason === "object" && "code" in reason) return reason as ApiFailure
  return { status: 0, code: "client_error", message: "Request failed", fields: [] }
}

function canControl(status: RunStatus): boolean {
  return status.lifecycle === "running" || status.lifecycle === "paused" || status.lifecycle === "interrupted"
    || status.state === "prepared" || status.state === "cancellation_requested"
}

function pendingApprovals(events: RunEvent[]): { action_id: string; action_type: string }[] {
  const seen = new Map<string, { action_id: string; action_type: string }>()
  for (const event of events) {
    if (event.event_type === "approval" && event.action_id && event.action_type) {
      if (event.status === "requested") seen.set(event.action_id, { action_id: event.action_id, action_type: event.action_type })
      if (event.status === "approved" || event.status === "rejected") seen.delete(event.action_id)
    }
  }
  return [...seen.values()]
}