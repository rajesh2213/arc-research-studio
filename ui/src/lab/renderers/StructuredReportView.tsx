type Section = { heading?: string; body?: string; items?: string[] }

export function StructuredReportView({ payload }: { payload: Record<string, unknown> }) {
  const title = String(payload.title || "Structured report")
  const sections = Array.isArray(payload.sections) ? (payload.sections as Section[]) : []
  const summary = typeof payload.summary === "string" ? payload.summary : ""

  return (
    <div className="panel" data-testid="structured-report-view">
      <h2>{title}</h2>
      {summary ? <p>{summary}</p> : null}
      {sections.length === 0 ? (
        <p className="muted">Report payload has no sections. This view does not invent findings.</p>
      ) : (
        sections.map((section, index) => (
          <div key={section.heading || `section-${index}`}>
            {section.heading ? <h3>{section.heading}</h3> : null}
            {section.body ? <p>{section.body}</p> : null}
            {Array.isArray(section.items) && section.items.length > 0 ? (
              <ul>{section.items.map((item) => <li key={item}>{item}</li>)}</ul>
            ) : null}
          </div>
        ))
      )}
    </div>
  )
}