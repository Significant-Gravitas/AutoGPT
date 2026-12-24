// An app with no owner either registered itself or is a client whose ID is
// its metadata document's URL.
export function ownerlessOwner(clientId: string) {
  return clientId.startsWith("https://")
    ? "none, the client is identified by its metadata document"
    : "none, the client registered itself";
}
