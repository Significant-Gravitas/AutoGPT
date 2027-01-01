import { cn } from "@/lib/utils";

const LONGEST_AT_FULL_SIZE = 16;

interface Props {
  children: string;
  isInHeading?: boolean;
}

/** Stays whole on its line, smaller in a heading where it is long. Only one
 *  that is longer than the line still breaks, after its @ first. */
export function Address({ children, isInHeading = false }: Props) {
  const [name, domain] = children.split("@");
  const isSmaller = isInHeading && children.length > LONGEST_AT_FULL_SIZE;
  return (
    <span
      className={cn(
        "inline-block max-w-full break-words",
        isSmaller && "text-heading-sm leading-8",
      )}
    >
      {domain ? (
        <>
          {name}@<wbr />
          {domain}
        </>
      ) : (
        name
      )}
    </span>
  );
}
