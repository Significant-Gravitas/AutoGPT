import SwiftUI
import UIKit
import WidgetKit

enum TaskPhase: String {
  case working
  case needsYou = "needs_you"
  case done
  case failed
  case stopped
}

extension TaskActivityAttributes.ContentState {
  var taskPhase: TaskPhase { TaskPhase(rawValue: phase) ?? .working }

  /// The bold line: the step while working, otherwise how it stands.
  var headline: String {
    switch taskPhase {
    case .working: return text ?? "Working…"
    case .needsYou: return "Needs you"
    case .done: return "Done"
    case .failed: return "Didn't finish"
    case .stopped: return "Stopped"
    }
  }

  /// The quieter line under it: the step count, the question or the result.
  var detail: String? {
    switch taskPhase {
    case .working:
      guard let step, let steps, steps > 0 else { return nil }
      return "Step \(step) of \(steps)"
    case .needsYou, .done: return text
    case .failed, .stopped: return nil
    }
  }
}

struct TaskStatus: View {
  let attributes: TaskActivityAttributes
  let state: TaskActivityAttributes.ContentState

  var body: some View {
    HStack(alignment: .center, spacing: 8) {
      VStack(alignment: .leading, spacing: 2) {
        Text(state.headline)
          .font(.subheadline.weight(.semibold))
          .foregroundStyle(state.taskPhase == .needsYou ? Color.orange : Color.primary)
          .lineLimit(1)
        if let detail = state.detail {
          Text(detail)
            .font(.subheadline)
            .foregroundStyle(.secondary)
            .lineLimit(2)
        }
      }
      Spacer(minLength: 0)
      if state.taskPhase == .needsYou, let url = URL(string: attributes.link) {
        // Opens the chat on its waiting card; nothing is answered from here.
        Link(destination: url) {
          Text("Open chat")
            .font(.subheadline.weight(.semibold))
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(Capsule().fill(Color.orange.opacity(0.25)))
        }
      }
    }
  }
}

/// Counts up while the task runs; how long it took once it is over.
struct TaskTime: View {
  let attributes: TaskActivityAttributes
  let state: TaskActivityAttributes.ContentState

  var body: some View {
    if state.taskPhase == .working || state.taskPhase == .needsYou {
      Text(timerInterval: attributes.startedAt...Date.distantFuture, countsDown: false)
        .monospacedDigit()
        .multilineTextAlignment(.trailing)
        .frame(maxWidth: 64, alignment: .trailing)
    } else if let endedAt = state.endedAt {
      Text(duration(Date(timeIntervalSince1970: endedAt).timeIntervalSince(attributes.startedAt)))
        .monospacedDigit()
    }
  }

  private func duration(_ seconds: TimeInterval) -> String {
    let total = max(0, Int(seconds))
    if total < 60 { return "\(total)s" }
    if total < 3600 { return "\(total / 60)m \(total % 60)s" }
    return "\(total / 3600)h \(total % 3600 / 60)m"
  }
}

struct TaskCompactMark: View {
  let attributes: TaskActivityAttributes
  let state: TaskActivityAttributes.ContentState

  var body: some View {
    switch state.taskPhase {
    case .working:
      Text(timerInterval: attributes.startedAt...Date.distantFuture, countsDown: false)
        .monospacedDigit()
        .font(.caption2)
        .frame(width: 44)
    case .needsYou:
      Image(systemName: "hand.raised.fill").foregroundStyle(.orange)
    case .done:
      Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
    case .failed:
      Image(systemName: "exclamationmark.circle.fill").foregroundStyle(.red)
    case .stopped:
      Image(systemName: "stop.circle.fill").foregroundStyle(.secondary)
    }
  }
}

struct TaskAvatar: View {
  let attributes: TaskActivityAttributes
  let size: CGFloat

  var body: some View {
    ZStack {
      Circle().fill(Color(hex: attributes.tint).opacity(0.45))
      if let image = avatarImage() {
        Image(uiImage: image).resizable().scaledToFill()
      } else {
        Text(String(attributes.name.prefix(1)).uppercased())
          .font(.system(size: size * 0.42, weight: .semibold))
      }
    }
    .frame(width: size, height: size)
    .clipShape(Circle())
    .accessibilityHidden(true)
  }

  private func avatarImage() -> UIImage? {
    guard
      let file = attributes.avatarFile,
      let folder = FileManager.default.containerURL(
        forSecurityApplicationGroupIdentifier: TaskActivityAttributes.appGroup)
    else { return nil }
    let url = folder
      .appendingPathComponent(TaskActivityAttributes.avatarFolder, isDirectory: true)
      .appendingPathComponent(file)
    return UIImage(contentsOfFile: url.path)
  }
}

extension Color {
  /// "#RRGGBB"; anything else is grey.
  init(hex: String) {
    let digits = hex.hasPrefix("#") ? String(hex.dropFirst()) : hex
    guard digits.count == 6, let value = UInt32(digits, radix: 16) else {
      self = .gray
      return
    }
    self.init(
      red: Double((value >> 16) & 0xFF) / 255,
      green: Double((value >> 8) & 0xFF) / 255,
      blue: Double(value & 0xFF) / 255
    )
  }
}
