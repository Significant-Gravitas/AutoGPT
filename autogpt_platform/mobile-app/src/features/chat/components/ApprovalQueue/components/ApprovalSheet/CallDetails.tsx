import { useState } from "react";
import { Pressable, Text } from "react-native";

import { createStyles, type } from "@/lib/theme";

import { codeBelow, codeName, foldedRows, showCodeLabel, type ApprovalItem } from "../../helpers";
import { PlainSummary } from "../PlainSummary";
import { FieldRows } from "./FieldRows";
import { RequestDetails } from "./RequestDetails";

interface Props {
  item: ApprovalItem;
}

/** The request in full, its code folded under what that does where the card says so in plain words. */
export function CallDetails({ item }: Props) {
  const [isOpen, setIsOpen] = useState(false);
  const styles = useStyles();
  const name = codeName(item);
  const folded = foldedRows(item);

  function renderLines(lines: string[]) {
    return lines.map((line, index) => (
      <Text key={index} style={styles.line}>
        {line}
      </Text>
    ));
  }

  return (
    <>
      {renderLines(item.details)}
      {item.plainWordsMissing
        ? renderLines([`No plain-words summary for this one. The ${codeBelow(item)} is below.`])
        : null}
      {item.plainWords ? <PlainSummary words={item.plainWords} below={codeBelow(item)} /> : null}
      <RequestDetails item={item} />
      {folded.length > 0 ? (
        <Pressable
          accessibilityRole="button"
          accessibilityState={{ expanded: isOpen }}
          hitSlop={12}
          onPress={() => setIsOpen(!isOpen)}
        >
          <Text style={styles.toggle}>{isOpen ? `Hide the ${name}` : showCodeLabel(item)}</Text>
        </Pressable>
      ) : null}
      {isOpen ? (
        <>
          {renderLines(item.folded.lines)}
          <FieldRows rows={folded} />
        </>
      ) : null}
    </>
  );
}

const useStyles = createStyles((colors) => ({
  line: { ...type.small, fontSize: 14, lineHeight: 20, color: colors.textSecondary },
  toggle: { ...type.label, color: colors.text },
}));
