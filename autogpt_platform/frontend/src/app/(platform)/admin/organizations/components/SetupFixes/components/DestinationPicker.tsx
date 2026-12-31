import type { OrganizationOption } from "@/app/api/__generated__/models/organizationOption";
import { Input } from "@/components/atoms/Input/Input";
import { useId } from "react";
import { ChoiceRow } from "../../ChoiceRow";
import { ORGANIZATION_NAME_MAX_LENGTH } from "../../CustomerSetups/helpers";
import type { Destination } from "../destination";

interface Props {
  organizations: OrganizationOption[];
  value: Destination | null;
  onChange: (value: Destination) => void;
  /** Under "A new one". */
  newNote: string;
  disabled?: boolean;
}

export function DestinationPicker({
  organizations,
  value,
  onChange,
  newNote,
  disabled,
}: Props) {
  const id = useId();

  return (
    <div
      role="radiogroup"
      aria-label="Which organization?"
      className="flex flex-col gap-2"
    >
      {organizations.map((organization, index) => (
        <ChoiceRow
          key={organization.id}
          name={id}
          title={organization.name}
          note={`They made this one${index > 0 ? " too" : ""}. It has no plan.`}
          isChosen={
            value?.kind === "theirs" &&
            value.organization.id === organization.id
          }
          disabled={disabled}
          onChoose={() => onChange({ kind: "theirs", organization })}
        />
      ))}
      <ChoiceRow
        name={id}
        title="A new one"
        note={newNote}
        isChosen={value?.kind === "new"}
        disabled={disabled}
        onChoose={() => onChange({ kind: "new", name: "" })}
      />
      {value?.kind === "new" ? (
        <Input
          id={`${id}-name`}
          label="Organization"
          labelVariant="body"
          size="small"
          textSize="body-lg"
          autoComplete="off"
          maxLength={ORGANIZATION_NAME_MAX_LENGTH}
          hint="They can rename it afterwards"
          placeholder="Acme"
          value={value.name}
          disabled={disabled}
          onChange={(event) =>
            onChange({ kind: "new", name: event.target.value })
          }
          wrapperClassName="!mb-0"
        />
      ) : null}
    </div>
  );
}
