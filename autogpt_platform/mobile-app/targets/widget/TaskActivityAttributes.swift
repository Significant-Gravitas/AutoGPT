import ActivityKit
import Foundation

// Two copies of this file, kept equal by a test: one in the widget extension
// (targets/widget), which draws the activity, and one in the app's native
// module (modules/task-activity/ios), which starts it. ActivityKit pairs them
// by this type's name, and the backend's pushes fill ContentState
// (backend/notifications/push/live_activity_content.py).
struct TaskActivityAttributes: ActivityAttributes {
  static let appGroup = "group.co.agpt.autogpt.app"
  static let avatarFolder = "TaskActivity"

  struct ContentState: Codable, Hashable {
    // "working", "needs_you", "done", "failed" or "stopped".
    var phase: String
    // A step, a question or the result's first line; absent without previews.
    var text: String?
    var step: Int?
    var steps: Int?
    // Unix seconds, once the task is over.
    var endedAt: Double?
  }

  var sessionId: String
  var name: String
  // The expert's palette colour, "#RRGGBB".
  var tint: String
  // A picture in the app group's avatar folder, or nil for the initial.
  var avatarFile: String?
  // Opens the chat in the app.
  var link: String
  var startedAt: Date
}
