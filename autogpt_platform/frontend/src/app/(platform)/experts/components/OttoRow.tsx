import { AutopilotAvatar } from "@/components/molecules/AutopilotAvatar/AutopilotAvatar";
import { AUTOPILOT_NAME } from "@/components/molecules/AutopilotAvatar/helpers";
import { AUTOPILOT_HEX } from "@/components/molecules/ExpertAvatar/colors";
import { AUTOPILOT_ROLE } from "../helpers";
import { ChatWithExpertButton } from "./ExpertRow/ChatWithExpertButton";
import { ExpertRow } from "./ExpertRow/ExpertRow";

interface Props {
  chatOffReason: string | null;
  onChat: () => void;
}

export function OttoRow({ chatOffReason, onChat }: Props) {
  return (
    <ExpertRow
      href="/experts/autopilot"
      name={AUTOPILOT_NAME}
      detail={`${AUTOPILOT_ROLE} · built in`}
      color={AUTOPILOT_HEX}
      face={<AutopilotAvatar size={40} frame="outline" />}
      actions={
        <ChatWithExpertButton
          name={AUTOPILOT_NAME}
          offReason={chatOffReason}
          onClick={onChat}
        />
      }
    />
  );
}
