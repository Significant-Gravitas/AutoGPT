"use client";

import { Input } from "@/components/atoms/Input/Input";
import { useId, useState } from "react";

interface Props {
  name: string;
  label: string;
  disabled?: boolean;
  /** Whether what is typed is the name now. */
  onChange: (isTyped: boolean) => void;
}

/** The organization's name, typed before something is taken from it. */
export function TypedName({ name, label, disabled, onChange }: Props) {
  const id = useId();
  const [typed, setTyped] = useState("");

  return (
    <Input
      id={id}
      label={label}
      labelVariant="body"
      size="small"
      textSize="body-lg"
      autoComplete="off"
      spellCheck={false}
      placeholder="Its name"
      value={typed}
      disabled={disabled}
      onChange={(event) => {
        setTyped(event.target.value);
        onChange(event.target.value.trim() === name.trim());
      }}
      wrapperClassName="!mb-0"
    />
  );
}
