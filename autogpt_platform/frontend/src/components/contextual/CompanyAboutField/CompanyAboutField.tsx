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
}

export function CompanyAboutField({
  id,
  label,
  note,
  value,
  onChange,
  size,
  disabled,
}: Props) {
  const noteID = `${id}-note`;

  return (
    <div className="flex flex-col gap-1.5">
      <Input
        id={id}
        label={label}
        type="textarea"
        rows={5}
        size={size}
        disabled={disabled}
        textSize="body-lg"
        hint={
          <span className="whitespace-nowrap">{countCharacters(value)}</span>
        }
        placeholder="What you do, who your customers are, the tools you use"
        aria-describedby={noteID}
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
