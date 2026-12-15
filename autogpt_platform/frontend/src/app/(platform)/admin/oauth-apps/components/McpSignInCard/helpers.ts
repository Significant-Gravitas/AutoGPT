import type { MCPSignInCheck } from "@/app/api/__generated__/models/mCPSignInCheck";

export function neededAppLead({
  self_registration,
  metadata_documents,
}: MCPSignInCheck) {
  if (self_registration && metadata_documents) {
    return "A client that can't register itself or use a metadata document needs an app that is allowed all of these permissions:";
  }
  if (self_registration) {
    return "A client that can't register itself needs an app that is allowed all of these permissions:";
  }
  if (metadata_documents) {
    return "A client that can't use a metadata document needs an app that is allowed all of these permissions:";
  }
  return "An app for MCP clients has to be allowed all of these permissions:";
}
