import { FieldProps, getUiOptions } from "@rjsf/utils";
import { getHandleId, updateUiOption } from "../../helpers";
import { ARRAY_ITEM_FLAG } from "../../constants";
import { JSON_TEXT_FIELD_ID } from "../../custom/custom-registry";
import { isUntypedSchema } from "../../utils/schema-utils";
import { useArraySchemaField } from "./useArraySchemaField";

const ArraySchemaField = (props: FieldProps) => {
  const { index, registry, fieldPathId, schema, formData } = props;
  const { SchemaField } = registry.fields;
  const { kind } = useArraySchemaField(formData);

  const uiOptions = getUiOptions(props.uiSchema);

  const handleId = getHandleId({
    uiOptions,
    id: fieldPathId.$id,
    schema: props.schema,
  });
  const updatedUiSchema = updateUiOption(props.uiSchema, {
    handleId: handleId + ARRAY_ITEM_FLAG,
  });
  const title = "_item-" + index.toString();

  // An item with no declared type (an `Any` input's list, a `list[Any]`) is
  // shown as what it holds; as a string, 1 would come back "1" and an object
  // "[object Object]".
  if (isUntypedSchema(schema)) {
    if (kind === "json") {
      return (
        <SchemaField
          {...props}
          schema={{ ...schema, title }}
          uiSchema={{ ...updatedUiSchema, "ui:field": JSON_TEXT_FIELD_ID }}
          title={title}
        />
      );
    }
    return (
      <SchemaField
        {...props}
        schema={{ ...schema, type: kind }}
        uiSchema={updatedUiSchema}
        title={title}
      />
    );
  }

  return <SchemaField {...props} uiSchema={updatedUiSchema} title={title} />;
};

export default ArraySchemaField;
