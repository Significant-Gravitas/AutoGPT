import { Fragment, type ReactNode } from "react";

interface Props {
  /** A whole sentence with named slots, such as `Tell {recipient} about it`. */
  template: string;
  slots: Record<string, ReactNode>;
}

// The sentence stays one string, so a translation can move its slots.
export function SlottedText({ template, slots }: Props) {
  return template
    .split(/\{(\w+)\}/)
    .map((part, index) => (
      <Fragment key={index}>{index % 2 ? slots[part] : part}</Fragment>
    ));
}
