import { useFieldAccessibilityContext } from "../../field-accessibility";
import { FieldProps, getUiOptions, getWidget } from "@rjsf/utils";
import { AnyOfFieldTitle } from "./components/AnyOfFieldTitle";
import isEmpty from "lodash/isEmpty";
import { useAnyOfField } from "./useAnyOfField";
import { cleanUpHandleId, getHandleId, updateUiOption } from "../../helpers";
import { useEdgeStore } from "@/app/(platform)/build/stores/edgeStore";
import { ANY_OF_FLAG } from "../../constants";
import { findCustomFieldId } from "../../custom/custom-registry";
import { useNodeStore } from "@/app/(platform)/build/stores/nodeStore";
import { cn } from "@/lib/utils";

export const AnyOfField = (props: FieldProps) => {
  const { registry, schema } = props;
  const { fields } = registry;
  const { SchemaField: _SchemaField } = fields;
  const { nodeId } = registry.formContext;
  const { isInputConnected } = useEdgeStore();
  const {
    handleOptionChange,
    enumOptions,
    selectedOption,
    optionSchema,
    field_id,
  } = useAnyOfField(props);

  const accessibility = useFieldAccessibilityContext(field_id);
  const isInputBroken = useNodeStore((state) => state.isInputBroken);

  const parentCustomFieldId = findCustomFieldId(schema);
  if (parentCustomFieldId) {
    return null;
  }

  const uiOptions = getUiOptions(props.uiSchema, props.globalUiOptions);

  const Widget = getWidget({ type: "string" }, "select", registry.widgets);

  const handleId = getHandleId({
    uiOptions,
    id: field_id + ANY_OF_FLAG,
    schema: schema,
  });

  const updatedUiSchema = updateUiOption(props.uiSchema, {
    handleId: handleId,
    label: false,
    fromAnyOf: true,
  });

  const isHandleConnected = isInputConnected(nodeId, handleId);
  const isAnyOfInputBroken = isInputBroken(nodeId, cleanUpHandleId(handleId));

  // Now anyOf can render - custom fields if the option schema matches a custom field
  const optionCustomFieldId = optionSchema
    ? findCustomFieldId(optionSchema)
    : null;

  const optionUiSchema = optionCustomFieldId
    ? { ...updatedUiSchema, "ui:field": optionCustomFieldId }
    : updatedUiSchema;

  const optionsSchemaField =
    (optionSchema && optionSchema.type !== "null" && (
      <_SchemaField
        {...props}
        schema={optionSchema}
        uiSchema={optionUiSchema}
      />
    )) ||
    null;

  const selector = (
    <div title={enumOptions[selectedOption]?.label}>
      <Widget
        id={`${field_id}-variant`}
        aria-describedby={
          [accessibility?.descriptionId, accessibility?.errorId]
            .filter(Boolean)
            .join(" ") || undefined
        }
        name={`${props.name}${schema.oneOf ? "__oneof_select" : "__anyof_select"}`}
        schema={{ type: "number", default: 0 }}
        onChange={handleOptionChange}
        onBlur={props.onBlur}
        onFocus={props.onFocus}
        disabled={props.disabled || isEmpty(enumOptions)}
        multiple={false}
        value={selectedOption >= 0 ? selectedOption : undefined}
        options={{ enumOptions }}
        registry={registry}
        placeholder={props.placeholder}
        autocomplete={props.autocomplete}
        className={cn(
          "-ml-1 h-[22px] w-fit max-w-[12rem] gap-1 px-1 pl-2 text-caption font-medium [&_[data-slot=select-item-content]]:min-w-0 [&_[data-slot=select-item-label]]:truncate [&>svg]:shrink-0",
          isAnyOfInputBroken &&
            "border-error bg-error-surface text-error-foreground line-through",
        )}
        autofocus={props.autofocus}
        label={schema.title ? `${schema.title} — variant` : "Variant selector"}
        hideLabel={true}
        readonly={props.readonly}
      />
    </div>
  );

  return (
    <div>
      <AnyOfFieldTitle
        {...props}
        selector={selector}
        uiSchema={updatedUiSchema}
      />
      {!isHandleConnected && !isAnyOfInputBroken && optionsSchemaField}
    </div>
  );
};
