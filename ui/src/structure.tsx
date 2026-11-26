

const STAGES = [
  { id: "plan", title: "Plan", detail: "Question and scope" },
  { id: "retrieve", title: "Retrieve", detail: "Evidence passages" },
  { id: "synthesize", title: "Synthesize", detail: "Claims tied to passages" },
  { id: "critique", title: "Critique", detail: "Objections and limits" },
]

export function StructurePreview() {
  return (
    <section>
      <h1>Structure</h1>
      <p className="muted">Sample layout for a run timeline and a lineage graph. This is not a research run.</p>
      <div className="panel">
        <h2>Timeline</h2>
        <ol className="timeline">
          {STAGES.map((stage) => (
            <li key={stage.id}>
              <strong>{stage.title}</strong>
              <div className="muted">{stage.detail}</div>
            </li>
          ))}
        </ol>
      </div>
      <div className="panel">
        <h2>Lineage</h2>
        <svg className="lineage" viewBox="0 0 640 160" role="img" aria-label="Sample lineage from question to synthesis">
          <LineageNode x={20} label="Question" />
          <LineageNode x={180} label="Plan" />
          <LineageNode x={340} label="Evidence" />
          <LineageNode x={500} label="Synthesis" />
          <path d="M120 70 H180 M280 70 H340 M440 70 H500" stroke="#0f4c4a" strokeWidth="2" fill="none" />
        </svg>
      </div>
    </section>
  )
}

function LineageNode({ x, label }: { x: number; label: string }) {
  return (
    <g>
      <rect x={x} y={40} width="100" height="60" fill="#fffdf8" stroke="#0f4c4a" />
      <text x={x + 50} y={75} textAnchor="middle" fill="#1c1915" fontSize="14">
        {label}
      </text>
    </g>
  )
}
