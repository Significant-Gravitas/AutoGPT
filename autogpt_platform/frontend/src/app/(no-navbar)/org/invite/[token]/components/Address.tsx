interface Props {
  children: string;
}

/** Stays whole on its line. One longer than the line breaks after its @. */
export function Address({ children }: Props) {
  const [name, domain] = children.split("@");
  return (
    <span className="inline-block max-w-full break-words">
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
