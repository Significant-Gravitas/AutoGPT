import { getDefaultRegistry } from "@rjsf/core";
import { FieldProps } from "@rjsf/utils";

import { withNewEntryDefault } from "../../utils/new-entry-default";

const { ObjectField: RJSFObjectField } = getDefaultRegistry().fields;

/**
 * rjsf's own ObjectField, given the value a new dictionary entry starts with
 * (`withNewEntryDefault`), which rjsf reads when Add Item is pressed.
 *
 * Only this field's schema gets it. The form computes its defaults from the
 * whole schema, and there rjsf would copy a union's `default` into the option
 * it picks, over the value a dictionary's own default gives an entry.
 */
export function ObjectField(props: FieldProps) {
  const { registry, formData } = props;
  const schema = withNewEntryDefault(props.schema, (reference) =>
    registry.schemaUtils.retrieveSchema(reference, formData),
  );
  return <RJSFObjectField {...props} schema={schema} />;
}
