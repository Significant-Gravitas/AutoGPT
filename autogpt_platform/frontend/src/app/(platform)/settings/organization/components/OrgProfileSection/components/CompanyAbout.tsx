import type { OrgResponse } from "@/app/api/__generated__/models/orgResponse";
import { Text } from "@/components/atoms/Text/Text";

interface Props {
  org: OrgResponse;
}

// What a member who can't change the text sees of it: all of it, as it steers
// their own chats.
export function CompanyAbout({ org }: Props) {
  return (
    <section
      aria-labelledby="company-about-heading"
      className="flex flex-col gap-2"
    >
      <Text
        id="company-about-heading"
        variant="large"
        weight="medium"
        as="h3"
        tone="base"
      >
        {`About ${org.name}`}
      </Text>
      {org.description ? (
        <div className="rounded-xl border border-border-base px-4 py-2.5">
          <Text variant="body" className="break-words whitespace-pre-wrap">
            {org.description}
          </Text>
        </div>
      ) : (
        <Text variant="body" tone="muted">
          Nothing here yet. An owner or admin can write it.
        </Text>
      )}
      <Text variant="small" tone="muted">
        Otto and your experts read this in every chat here.
      </Text>
    </section>
  );
}
