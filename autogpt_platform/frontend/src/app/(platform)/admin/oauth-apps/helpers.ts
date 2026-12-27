import type { FieldValues, Path, UseFormReturn } from "react-hook-form";
import { z } from "zod";

import { APIKeyPermission } from "@/app/api/__generated__/models/aPIKeyPermission";
import { buildPermissionGroups, SCOPE_GROUPS } from "@/lib/api-key-scopes";
import { ApiError } from "@/lib/autogpt-server-api/helpers";

export const OAUTH_SCOPE_GROUPS = buildPermissionGroups([
  ...SCOPE_GROUPS,
  { version: "oauth", label: "Only through OAuth sign-in" },
]);

const MAX_REDIRECT_URIS = 50;
const CLIENT_ID_PATTERN = /^[A-Za-z0-9._~-]+$/;

export function parseRedirectURIs(text: string): string[] {
  return text
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);
}

export const oauthAppFieldsSchema = z.object({
  name: z
    .string()
    .trim()
    .min(1, "Enter a name")
    .max(100, "Keep the name to 100 characters or fewer"),
  description: z
    .string()
    .trim()
    .max(1000, "Keep the description to 1000 characters or fewer"),
  redirectURIs: z
    .string()
    .refine(
      (text) => parseRedirectURIs(text).length > 0,
      "Enter at least one redirect URI",
    )
    .refine(
      (text) => parseRedirectURIs(text).length <= MAX_REDIRECT_URIS,
      `Enter ${MAX_REDIRECT_URIS} redirect URIs or fewer`,
    ),
  scopes: z
    .array(z.nativeEnum(APIKeyPermission))
    .min(1, "Choose at least one scope"),
});

export type OAuthAppFieldValues = z.infer<typeof oauthAppFieldsSchema>;

export const registerOAuthAppSchema = oauthAppFieldsSchema.extend({
  isPublic: z.boolean(),
  clientID: z
    .string()
    .trim()
    .max(128, "Keep the client ID to 128 characters or fewer")
    .refine(
      (value) => value === "" || CLIENT_ID_PATTERN.test(value),
      "Use only letters, digits and . _ ~ -",
    ),
});

export type RegisterOAuthAppValues = z.infer<typeof registerOAuthAppSchema>;

const FORM_FIELDS: Record<string, keyof RegisterOAuthAppValues> = {
  name: "name",
  description: "description",
  redirect_uris: "redirectURIs",
  scopes: "scopes",
  client_id: "clientID",
  is_public: "isPublic",
};

export interface ServerFieldError {
  field: keyof RegisterOAuthAppValues | null;
  message: string;
}

// The form's own messages for a refusal it can place, or null for one it
// can't (shown as a toast instead).
export function getServerFieldErrors(
  error: unknown,
): ServerFieldError[] | null {
  if (!(error instanceof ApiError)) return null;
  if (error.status === 409) {
    return [{ field: "clientID", message: error.message }];
  }
  if (error.status !== 422) return null;
  const detail: unknown = error.response?.detail;
  if (!Array.isArray(detail) || detail.length === 0) {
    return [{ field: null, message: error.message }];
  }
  return detail.map(toFieldError);
}

function toFieldError(item: unknown): ServerFieldError {
  const { loc, msg } = (item ?? {}) as { loc?: unknown; msg?: unknown };
  const key = Array.isArray(loc) ? String(loc[1] ?? "") : "";
  const message = String(msg ?? "This value was refused").replace(
    /^Value error, /,
    "",
  );
  return {
    field: FORM_FIELDS[key] ?? null,
    message: message.charAt(0).toUpperCase() + message.slice(1),
  };
}

// Puts each message on its field, and any the form has no field for in one
// message for the whole form.
export function showServerErrors<T extends FieldValues>(
  form: UseFormReturn<T>,
  errors: ServerFieldError[],
) {
  const fields = Object.keys(form.getValues());
  const general: string[] = [];
  for (const { field, message } of errors) {
    if (field && fields.includes(field)) {
      form.setError(field as Path<T>, { type: "server", message });
    } else {
      general.push(message);
    }
  }
  if (general.length > 0) {
    form.setError("root.server", {
      type: "server",
      message: general.join(" "),
    });
  }
}

export function getErrorMessage(error: unknown) {
  return error instanceof Error ? error.message : undefined;
}

export function toHttpError(error: unknown) {
  if (error instanceof ApiError) {
    return { status: error.status, message: error.message };
  }
  return { message: getErrorMessage(error) };
}
