export function UnsupportedPanel({
  title,
  rendererId,
  resolutionSource,
  detail,
}: {
  title: string
  rendererId?: string | null
  resolutionSource?: string
  detail?: string
}) {
  return (
    <div className="panel lab-unsupported" data-testid="lab-unsupported-panel">
      <h2>{title}</h2>
      <p className="muted">No registered renderer is available for this artifact or live frame.</p>
      {rendererId ? (
        <p className="muted">
          Renderer <code>{rendererId}</code>
          {resolutionSource ? ` · resolution ${resolutionSource}` : ""}
        </p>
      ) : null}
      {detail ? <p className="muted">{detail}</p> : null}
      <p className="muted">
        Inspect the digest on the stored-artifact page or wait for a supported output type. ARC does not
        fabricate measurements, structures, or curves to fill this slot.
      </p>
    </div>
  )
}