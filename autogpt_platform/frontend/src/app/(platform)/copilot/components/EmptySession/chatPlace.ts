/** Where a chat goes. `teamID` is null for the organization's home, and
 *  undefined while it isn't known. */
export interface ChatDestination {
  organizationID: string | null;
  teamID: string | null | undefined;
}
