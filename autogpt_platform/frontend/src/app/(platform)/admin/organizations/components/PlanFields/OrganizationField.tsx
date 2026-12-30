import { Button } from "@/components/atoms/Button/Button";
import { Input } from "@/components/atoms/Input/Input";
import type { SetupForm } from "../CustomerSetups/form";
import { ORGANIZATION_NAME_MAX_LENGTH } from "../CustomerSetups/helpers";

interface Props {
  idPrefix: string;
  form: SetupForm;
  onChange: (patch: Partial<SetupForm>) => void;
}

/** The new organization's name, or the one of theirs that was chosen before. */
export function OrganizationField({ idPrefix, form, onChange }: Props) {
  if (form.organization) {
    return (
      <div className="flex items-end gap-2">
        <Input
          id={`${idPrefix}-organization`}
          label="Their organization"
          labelVariant="body"
          size="small"
          textSize="body-lg"
          readOnly
          value={form.organization.name}
          wrapperClassName="!mb-0"
        />
        <Button
          type="button"
          variant="secondary"
          size="small"
          className="mb-0.5 shrink-0"
          onClick={() => onChange({ organization: null })}
        >
          Choose again
        </Button>
      </div>
    );
  }
  return (
    <Input
      id={`${idPrefix}-organization`}
      label="Organization"
      labelVariant="body"
      size="small"
      textSize="body-lg"
      autoComplete="off"
      maxLength={ORGANIZATION_NAME_MAX_LENGTH}
      hint="Empty lets them name it"
      placeholder="Acme"
      value={form.organizationName}
      onChange={(event) => onChange({ organizationName: event.target.value })}
      wrapperClassName="!mb-0"
    />
  );
}
