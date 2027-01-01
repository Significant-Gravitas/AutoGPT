import ActivityKit
import SwiftUI
import WidgetKit

// A task someone started from the phone, on the lock screen and in the
// Dynamic Island: who is on it, the current step and how long it has run;
// "Needs you" while an approval or a question waits; "Done" with the result's
// first line at the end. A tap opens the chat.
struct TaskActivityWidget: Widget {
  var body: some WidgetConfiguration {
    ActivityConfiguration(for: TaskActivityAttributes.self) { context in
      TaskLockScreenView(attributes: context.attributes, state: context.state)
        .widgetURL(URL(string: context.attributes.link))
    } dynamicIsland: { context in
      let attributes = context.attributes
      let state = context.state
      return DynamicIsland {
        DynamicIslandExpandedRegion(.leading) {
          TaskAvatar(attributes: attributes, size: 40)
            .padding(.leading, 4)
        }
        DynamicIslandExpandedRegion(.trailing) {
          TaskTime(attributes: attributes, state: state)
            .font(.subheadline)
            .padding(.trailing, 4)
        }
        DynamicIslandExpandedRegion(.center) {
          Text(attributes.name)
            .font(.headline)
            .lineLimit(1)
        }
        DynamicIslandExpandedRegion(.bottom) {
          TaskStatus(attributes: attributes, state: state)
            .padding(.horizontal, 4)
        }
      } compactLeading: {
        TaskAvatar(attributes: attributes, size: 24)
      } compactTrailing: {
        TaskCompactMark(attributes: attributes, state: state)
      } minimal: {
        TaskAvatar(attributes: attributes, size: 24)
      }
      .widgetURL(URL(string: attributes.link))
      .keylineTint(Color(hex: attributes.tint))
    }
  }
}

struct TaskLockScreenView: View {
  let attributes: TaskActivityAttributes
  let state: TaskActivityAttributes.ContentState

  var body: some View {
    HStack(alignment: .top, spacing: 12) {
      TaskAvatar(attributes: attributes, size: 44)
      VStack(alignment: .leading, spacing: 4) {
        HStack(alignment: .firstTextBaseline) {
          Text(attributes.name)
            .font(.headline)
            .lineLimit(1)
          Spacer(minLength: 8)
          TaskTime(attributes: attributes, state: state)
            .font(.subheadline)
            .foregroundStyle(.secondary)
        }
        TaskStatus(attributes: attributes, state: state)
      }
    }
    .padding(16)
  }
}
