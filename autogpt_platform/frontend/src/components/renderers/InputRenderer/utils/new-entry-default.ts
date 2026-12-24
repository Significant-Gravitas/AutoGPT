import {
  englishStringTranslator,
  RJSFSchema,
  StrictRJSFSchema,
  TranslatableString,
} from "@rjsf/utils";

import { getDefaultTypeIndex } from "../base/anyof/helpers";

/**
 * Gives a dictionary whose values may be one of several types (an `anyOf` or
 * `oneOf` with no `type`) a default for its values, so that a new entry starts
 * the way it does in a dictionary of a single type.
 *
 * Without one, rjsf starts the entry at `{}`. The union field then shows its
 * text box, which displays `{}` as "[object Object]", and the run gets `{}`.
 * The default is the one rjsf gives a new entry of the type the union field
 * shows first, so the field opens on that type with that value. Only
 * `ObjectField` applies it; it says why.
 *
 * Values given as a `$ref` are read through `resolve`, as rjsf reads them
 * when it adds the entry, and the default goes on the definition they name.
 */
export function withNewEntryDefault(
  schema: RJSFSchema,
  resolve: (reference: RJSFSchema) => RJSFSchema,
): RJSFSchema {
  const declared = schema.additionalProperties;
  if (!declared || typeof declared !== "object") return schema;
  const values = "$ref" in declared ? resolve(declared) : declared;
  if (values.type || "default" in values || "const" in values) return schema;
  const options = values.anyOf ?? values.oneOf;
  if (!Array.isArray(options) || options.length === 0) return schema;

  const optionSchemas = options.map((option) =>
    typeof option === "object" ? option : {},
  );
  const value = newEntryValue(
    optionSchemas[getDefaultTypeIndex(optionSchemas)],
  );
  if (value === undefined) return schema;
  return { ...schema, additionalProperties: { ...values, default: value } };
}

function newEntryValue(option: StrictRJSFSchema): RJSFSchema["default"] {
  if ("const" in option) return option.const;
  if ("default" in option) return option.default;
  const types = Array.isArray(option.type) ? option.type : [option.type];
  switch (types.find((type) => type !== "null")) {
    case "string":
      return englishStringTranslator(TranslatableString.NewStringDefault);
    case "number":
    case "integer":
      return 0;
    case "boolean":
      return false;
    case "array":
      return [];
    default:
      // An object, or an option given only as a `$ref`: rjsf's `{}` fits it.
      return undefined;
  }
}
