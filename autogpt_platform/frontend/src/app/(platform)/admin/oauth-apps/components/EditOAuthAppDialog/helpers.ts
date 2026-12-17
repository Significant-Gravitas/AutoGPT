import type { AdminOAuthApp } from "@/app/api/__generated__/models/adminOAuthApp";
import type { UpdateOAuthAppRequest } from "@/app/api/__generated__/models/updateOAuthAppRequest";

import { parseRedirectURIs, type OAuthAppFieldValues } from "../../helpers";

export function toFormValues(app: AdminOAuthApp): OAuthAppFieldValues {
  return {
    name: app.name,
    description: app.description ?? "",
    redirectURIs: app.redirect_uris.join("\n"),
    scopes: app.scopes,
  };
}

// Only what differs from the app is sent; the API changes only fields it
// is given.
export function getChangedFields(
  app: AdminOAuthApp,
  values: OAuthAppFieldValues,
): UpdateOAuthAppRequest {
  const changes: UpdateOAuthAppRequest = {};
  if (values.name !== app.name) changes.name = values.name;
  const description = values.description || null;
  if (description !== app.description) changes.description = description;
  const redirectURIs = parseRedirectURIs(values.redirectURIs);
  if (!sameOrder(redirectURIs, app.redirect_uris)) {
    changes.redirect_uris = redirectURIs;
  }
  if (!sameMembers(values.scopes, app.scopes)) changes.scopes = values.scopes;
  return changes;
}

function sameOrder(a: string[], b: string[]) {
  return a.length === b.length && a.every((item, index) => item === b[index]);
}

function sameMembers(a: string[], b: string[]) {
  return a.length === b.length && a.every((item) => b.includes(item));
}
