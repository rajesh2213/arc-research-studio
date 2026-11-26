

import {
  createProgramEvidence,
  getClaim,
  getClaimHistory,
  getClaimVerification,
  getEvidence,
  linkClaimEvidence,
  listClaimEvidenceLinks,
  listClaims,
  proposeClaim,
  requestClaimVerification,
  type ApiFailure,
} from "../../api"
import type {
  ClaimHistoryResponse,
  ClaimProposeInput,
  ClaimProposeResponse,
  ClaimVerificationView,
  EvidenceLinkInput,
  EvidenceLinkResponse,
  VerifyClaimInput,
  VerifyClaimResponse,
} from "../../types"
import type { VerificationMode } from "./claimActions"

export type ClaimsClientScope = { project: string; programId: string }

export {
  listClaims,
  getClaim,
  getClaimHistory,
  getClaimVerification,
  listClaimEvidenceLinks,
  getEvidence,
  proposeClaim,
  linkClaimEvidence,
  createProgramEvidence,
  requestClaimVerification,
  type ApiFailure,
  type ClaimHistoryResponse,
  type ClaimProposeInput,
  type ClaimProposeResponse,
  type ClaimVerificationView,
  type EvidenceLinkInput,
  type EvidenceLinkResponse,
  type VerifyClaimInput,
  type VerifyClaimResponse,
}

export function attachSupportingEvidence(
  scope: ClaimsClientScope,
  claimId: string,
  payload: Omit<EvidenceLinkInput, "polarity" | "idempotency_key"> & { polarity?: "supports" },
  idempotencyKey: string,
): Promise<EvidenceLinkResponse> {
  return linkClaimEvidence(scope.project, scope.programId, claimId, {
    ...payload,
    polarity: payload.polarity ?? "supports",
    idempotency_key: idempotencyKey,
  })
}

export function attachCounterevidence(
  scope: ClaimsClientScope,
  claimId: string,
  payload: Omit<EvidenceLinkInput, "polarity" | "idempotency_key">,
  idempotencyKey: string,
): Promise<EvidenceLinkResponse> {
  return linkClaimEvidence(scope.project, scope.programId, claimId, {
    ...payload,
    polarity: "contradicts",
    idempotency_key: idempotencyKey,
  })
}

export function requestSupportVerification(
  scope: ClaimsClientScope,
  claimId: string,
  input: Omit<VerifyClaimInput, "verification_mode" | "mode"> & { start?: boolean },
): Promise<VerifyClaimResponse> {
  return requestClaimVerification(scope.project, scope.programId, claimId, {
    ...input,
    verification_mode: "support_check",
    start: input.start ?? true,
  })
}

export function requestRefuteVerification(
  scope: ClaimsClientScope,
  claimId: string,
  input: Omit<VerifyClaimInput, "verification_mode" | "mode"> & { start?: boolean },
): Promise<VerifyClaimResponse> {
  return requestClaimVerification(scope.project, scope.programId, claimId, {
    ...input,
    verification_mode: "refute_check",
    start: input.start ?? true,
  })
}

export function requestVerificationByMode(
  scope: ClaimsClientScope,
  claimId: string,
  mode: VerificationMode,
  input: Omit<VerifyClaimInput, "verification_mode" | "mode"> & { start?: boolean },
): Promise<VerifyClaimResponse> {
  return requestClaimVerification(scope.project, scope.programId, claimId, {
    ...input,
    verification_mode: mode,
    start: input.start ?? true,
  })
}