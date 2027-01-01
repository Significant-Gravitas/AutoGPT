import { getDefaultRegistry } from "@rjsf/core";
import { FieldProps } from "@rjsf/utils";

import { withNewEntryDefault } from "../../utils/new-entry-default";

const { ObjectField: RJSFObjectField } = getDefaultRegistry().fields;

/**
 * rjsf's own ObjectField, given the value a new dictionary entry starts with
 * (`withNewEntryDefault`). Add Item reads it: rjsf 6.1.2's `onAddProperty`
 * takes `additionalProperties.const`, then its `default`, then a value for its
 * type, `{}` for a union. Recheck that order on an rjsf upgrade.
 *
 * Only this field's schema gets it. The form computes its defaults from the
 * whole schema, and there rjsf would copy a union's `default` into the option
 * it picks, over the value a dictionary's own default gives an entry.
 */
export function ObjectField(props: FieldProps) {
  const { schemaUtils } = props.registry;
  const schema = withNewEntryDefault(props.schema, (reference) =>
    schemaUtils.retrieveSchema(reference),
  );
  return <RJSFObjectField {...props} schema={schema} />;
}
