import { Input } from "@/components/atoms/Input/Input";
import { Text } from "@/components/atoms/Text/Text";
import { countCharacters } from "./helpers";

interface Props {
  id: string;
  label: string;
  /** Who reads it, under the box: everyone who writes here has to know. */
  note: string;
  value: string;
  onChange: (value: string) => void;
  size?: "small" | "medium";
  disabled?: boolean;
  labelVariant?: "body" | "large";
  placeholder?: string;
  /** The element that says what is wrong with it, while something is. */
  errorID?: string;
}

export function CompanyAboutField({
  id,
  label,
  note,
  value,
  onChange,
  size,
  disabled,
  labelVariant,
  placeholder = "What you do, who your customers are, the tools you use",
  errorID,
}: Props) {
  const noteID = `${id}-note`;

  return (
    <div className="flex flex-col gap-1.5">
      <Input
        id={id}
        label={label}
        labelVariant={labelVariant}
        type="textarea"
        rows={5}
        size={size}
        disabled={disabled}
        textSize="body-lg"
        hint={
          <span className="whitespace-nowrap">{countCharacters(value)}</span>
        }
        placeholder={placeholder}
        aria-invalid={errorID ? true : undefined}
        aria-describedby={errorID ? `${errorID} ${noteID}` : noteID}
        value={value}
        onChange={(event) => onChange(event.target.value)}
        wrapperClassName="!mb-0"
      />
      <Text id={noteID} variant="small" tone="muted">
        {note}
      </Text>
    </div>
  );
}
