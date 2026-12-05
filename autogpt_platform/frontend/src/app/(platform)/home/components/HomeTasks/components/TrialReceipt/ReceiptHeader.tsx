import { Text } from "@/components/atoms/Text/Text";
import type { HomeTrialReceiptView } from "../../types";
import { ExpertByline } from "../ExpertByline/ExpertByline";
import { WhyNowPill } from "../WhyNowPill/WhyNowPill";
import { getEndsLine, getReceiptTitle } from "./helpers";

interface Props {
  receipt: HomeTrialReceiptView;
  /** The card is named by this title. */
  headingId: string;
}

/** Otto, the card's title, and when the trial ends with what starts then. */
export function ReceiptHeader({ receipt, headingId }: Props) {
  return (
    <>
      <ExpertByline expert={receipt.from} />
      <Text
        id={headingId}
        as="h2"
        variant="h4"
        leading="snug"
        className="mt-4 mb-2 text-balance break-words"
      >
        {getReceiptTitle(receipt)}
      </Text>
      <WhyNowPill>{getEndsLine(receipt)}</WhyNowPill>
    </>
  );
}
