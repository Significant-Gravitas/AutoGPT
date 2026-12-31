import { companyAboutSchema } from "@/components/contextual/CompanyAboutField/helpers";
import { v4 as uuidv4 } from "uuid";
import { z } from "zod";

const SLUG_MIN_LENGTH = 3;

export const createOrgSchema = z.object({
  name: z
    .string()
    .trim()
    .min(1, "Name is required")
    .max(100, "Name must be 100 characters or less"),
  slug: z
    .string()
    .trim()
    .min(SLUG_MIN_LENGTH, "Slug must be at least 3 characters")
    .max(50, "Slug must be 50 characters or less")
    .regex(
      /^[a-z0-9]+(?:-[a-z0-9]+)*$/,
      "Lowercase letters, numbers and dashes only",
    ),
  description: companyAboutSchema.optional(),
});

// The slug to start from for a name the person can't change. One too short for
// the form, as a name with no Latin letter or digit gives, becomes "team" with
// an ending of its own, since plain "team" is likely taken. uuidv4({}) rather
// than crypto.randomUUID, which is missing on plain HTTP.
export function slugForRequiredName(name: string): string {
  if (!name) return "";
  const slug = slugify(name);
  return slug.length >= SLUG_MIN_LENGTH
    ? slug
    : `team-${uuidv4({}).slice(0, 8)}`;
}

export type CreateOrgFormValues = z.infer<typeof createOrgSchema>;

export function slugify(value: string): string {
  return (
    value
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 50)
      // Truncating can cut mid-separator and leave a trailing dash, which
      // the slug regex rejects — trim again after slicing.
      .replace(/-+$/g, "")
  );
}
