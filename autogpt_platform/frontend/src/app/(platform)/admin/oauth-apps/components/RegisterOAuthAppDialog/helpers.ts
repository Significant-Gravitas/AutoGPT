import type { CreateOAuthAppRequest } from "@/app/api/__generated__/models/createOAuthAppRequest";

import { parseRedirectURIs, type RegisterOAuthAppValues } from "../../helpers";

export const EMPTY_REGISTER_VALUES: RegisterOAuthAppValues = {
  name: "",
  description: "",
  redirectURIs: "",
  scopes: [],
  isPublic: false,
  clientID: "",
};

// The API refuses an empty description or client ID, so a blank one is left
// out: no description, and a client ID it generates.
export function toCreateRequest(
  values: RegisterOAuthAppValues,
): CreateOAuthAppRequest {
  return {
    name: values.name,
    ...(values.description ? { description: values.description } : {}),
    redirect_uris: parseRedirectURIs(values.redirectURIs),
    scopes: values.scopes,
    is_public: values.isPublic,
    ...(values.clientID ? { client_id: values.clientID } : {}),
  };
}
