

import { useCallback, useState } from "react"
import {
  FleetActivityStream,
  FleetAgentInspector,
  FleetGraph,
  FleetGraphNode,
  FleetNetwork,
  useFleetGraphPoll,
} from "./FleetNetwork"

type Props = {
  enabled: boolean
  fetchGraph: () => Promise<FleetGraph>
  title?: string
}

export function FleetStudio({ enabled, fetchGraph, title = "Live Fleet" }: Props) {
  const fetcher = useCallback(() => fetchGraph(), [fetchGraph])
  const { graph, error, loading } = useFleetGraphPoll(fetcher, enabled)
  const [selected, setSelected] = useState<FleetGraphNode | null>(null)

  return (
    <section className="fleet-studio">
      <header className="fleet-studio-header">
        <h2>{title}</h2>
        <p>
          Constellation of seats, attempts, and evidence from persisted program events.
          Communication arcs appear only when real agent messages exist.
        </p>
      </header>
      <div className="fleet-studio-grid">
        <FleetNetwork
          graph={graph}
          loading={loading && !graph}
          error={error}
          selectedId={selected?.id}
          onSelectNode={setSelected}
        />
        <div className="fleet-studio-side">
          <FleetAgentInspector node={selected} graph={graph} />
          <FleetActivityStream
            edges={graph?.edges || []}
            sequence={graph?.as_of_sequence}
          />
        </div>
      </div>
    </section>
  )
}
