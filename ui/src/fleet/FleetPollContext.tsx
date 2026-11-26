import { createContext, useContext, type ReactNode } from "react"
import { useFleetProgramPoll, type UseFleetProgramPollResult } from "./useFleetProgramPoll"

const FleetPollContext = createContext<UseFleetProgramPollResult | null>(null)

export type FleetPollRootProps = {
  name: string
  programId: string
  children: ReactNode
}

export function FleetPollRoot({ name, programId, children }: FleetPollRootProps) {
  const poll = useFleetProgramPoll({ name, programId })
  return <FleetPollContext.Provider value={poll}>{children}</FleetPollContext.Provider>
}

export function useFleetPoll(): UseFleetProgramPollResult {
  const ctx = useContext(FleetPollContext)
  if (!ctx) throw new Error("useFleetPoll requires FleetPollRoot")
  return ctx
}