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
 * Values, or options, given as a `$ref` are read through `resolve`, as rjsf
 * reads them, and the default goes on the definition the values name. The
 * value is one the option accepts where that is simple to know: its first
 * enum member, or a number inside its bounds.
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

  const optionSchemas = options.map((option) => {
    if (typeof option !== "object") return {};
    return "$ref" in option ? resolve(option) : option;
  });
  const value = newEntryValue(
    optionSchemas[getDefaultTypeIndex(optionSchemas)],
  );
  if (value === undefined) return schema;
  return { ...schema, additionalProperties: { ...values, default: value } };
}

function newEntryValue(option: StrictRJSFSchema): RJSFSchema["default"] {
  if ("const" in option) return option.const;
  if ("default" in option) return option.default;
  if (Array.isArray(option.enum) && option.enum.length > 0) {
    return option.enum[0];
  }
  const types = Array.isArray(option.type) ? option.type : [option.type];
  switch (types.find((type) => type !== "null")) {
    case "string":
      return englishStringTranslator(TranslatableString.NewStringDefault);
    case "number":
      return numberWithinBounds(option, false);
    case "integer":
      return numberWithinBounds(option, true);
    case "boolean":
      return false;
    case "array":
      return [];
    default:
      // An object, or an option with no type: rjsf's `{}` fits it.
      return undefined;
  }
}

/**
 * 0, or, when the option's bounds leave 0 out, the bound itself (rounded
 * inward when the option takes only whole numbers) or the next whole number
 * past an exclusive bound.
 */
function numberWithinBounds(option: StrictRJSFSchema, whole: boolean): number {
  const { minimum, maximum, exclusiveMinimum, exclusiveMaximum } = option;
  if (typeof minimum === "number" && minimum > 0) {
    return whole ? Math.ceil(minimum) : minimum;
  }
  if (typeof exclusiveMinimum === "number" && exclusiveMinimum >= 0) {
    return Math.floor(exclusiveMinimum) + 1;
  }
  if (typeof maximum === "number" && maximum < 0) {
    return whole ? Math.floor(maximum) : maximum;
  }
  if (typeof exclusiveMaximum === "number" && exclusiveMaximum <= 0) {
    return Math.ceil(exclusiveMaximum) - 1;
  }
  return 0;
}
