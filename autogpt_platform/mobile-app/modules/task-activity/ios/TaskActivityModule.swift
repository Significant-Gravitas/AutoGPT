import ActivityKit
import ExpoModulesCore
import Foundation

struct StartOptions: Record {
  @Field var sessionId: String = ""
  @Field var name: String = ""
  @Field var tint: String = ""
  @Field var avatarUrl: String? = nil
  @Field var link: String = ""
  // `generation()` as JavaScript read it when it asked for the start.
  @Field var generation: Int = 0
}

// Starts the lock screen activity for a task begun on this phone, and passes
// its push token to JavaScript, which hands it to the backend. Updates and the
// end arrive by push; the app ends an activity itself only when the person saw
// the reply in the app, and all of them at sign-out.
public class TaskActivityModule: Module {
  private let watched = WatchedActivities()
  // Moves on at each sign-out, so a start that began before it never shows
  // the signed-out account's task after it.
  private let generation = Generation()

  public func definition() -> ModuleDefinition {
    Name("AutoGPTTaskActivity")

    Events("onPushToken", "onEnd")

    // The widget extension that draws the activity needs iOS 17.
    Function("isEnabled") { () -> Bool in
      guard #available(iOS 17.0, *) else { return false }
      return ActivityAuthorizationInfo().areActivitiesEnabled
    }

    // Synchronous, so they run in the order JavaScript calls them: an async
    // start's body may run after a sign-out that was called later.
    Function("generation") { () -> Int in
      self.generation.current
    }

    Function("invalidate") { () in
      self.generation.advance()
    }

    AsyncFunction("start") { (options: StartOptions) async throws -> String? in
      guard #available(iOS 17.0, *), ActivityAuthorizationInfo().areActivitiesEnabled else {
        return nil
      }
      let started = options.generation
      // Requested at once, while the app is still in front, which ActivityKit
      // requires: the picture downloads beside it and shows once it is saved.
      let attributes = TaskActivityAttributes(
        sessionId: options.sessionId,
        name: options.name,
        tint: options.tint,
        avatarFile: AvatarStore.fileName(options.avatarUrl),
        link: options.link,
        startedAt: Date()
      )
      Task.detached { await AvatarStore.save(options.avatarUrl) }
      let content = ActivityContent(
        state: TaskActivityAttributes.ContentState(phase: "working"),
        staleDate: nil
      )
      // Under the same lock a sign-out takes, so it either comes first and
      // this start gives up, or waits and then finds this activity to end.
      let request: () throws -> Activity<TaskActivityAttributes>? = {
        try self.generation.ifCurrent(started, {
          try Activity.request(attributes: attributes, content: content, pushType: .token)
        })
      }
      let requested: Activity<TaskActivityAttributes>?
      do {
        requested = try request()
      } catch ActivityAuthorizationError.targetMaximumExceeded {
        // At the app's limit, which a few chats left on "Needs you" reach.
        // This chat's older activities give way to the new one anyway, so
        // they end first to free a slot, and it asks once more.
        await Self.endEarlier(in: options.sessionId, than: attributes.startedAt, except: nil)
        requested = try request()
      }
      guard let activity = requested else { return nil }
      // One activity per chat: a new task there replaces the ones before it.
      // Ended after this one exists, and only older ones, so two starts at
      // once still leave the newest.
      await Self.endEarlier(in: options.sessionId, than: attributes.startedAt, except: activity.id)
      self.watch(activity, resend: false)
      return activity.id
    }

    // At launch and on return to the app: tokens again, and the ends missed
    // while the app was not running.
    AsyncFunction("resume") { () in
      for activity in Activity<TaskActivityAttributes>.activities {
        self.watch(activity, resend: true)
      }
    }

    Function("isRunning") { (sessionId: String) -> Bool in
      // A stale one is still on the lock screen, only out of date.
      Activity<TaskActivityAttributes>.activities.contains {
        $0.attributes.sessionId == sessionId
          && ($0.activityState == .active || $0.activityState == .stale)
      }
    }

    // The task finished in front of the person: nothing to keep on the lock screen.
    AsyncFunction("end") { (sessionId: String) async in
      for activity in Activity<TaskActivityAttributes>.activities
      where activity.attributes.sessionId == sessionId {
        await activity.end(nil, dismissalPolicy: .immediate)
      }
    }

    AsyncFunction("endAll") { () async in
      for activity in Activity<TaskActivityAttributes>.activities {
        await activity.end(nil, dismissalPolicy: .immediate)
      }
      AvatarStore.clear()
    }
  }

  // The chat's activities started no later than `startedAt`, all but `kept`.
  private static func endEarlier(in sessionId: String, than startedAt: Date, except kept: String?) async {
    for other in Activity<TaskActivityAttributes>.activities
    where other.attributes.sessionId == sessionId
      && other.id != kept
      && other.attributes.startedAt <= startedAt {
      await other.end(nil, dismissalPolicy: .immediate)
    }
  }

  private func watch(_ activity: Activity<TaskActivityAttributes>, resend: Bool) {
    let info: [String: Any] = [
      "activityId": activity.id,
      "sessionId": activity.attributes.sessionId,
      "startedAt": activity.attributes.startedAt.timeIntervalSince1970,
    ]
    if activity.activityState == .ended || activity.activityState == .dismissed {
      sendEvent("onEnd", info)
      return
    }
    if resend, let token = activity.pushToken {
      sendEvent("onPushToken", info.merging(["token": hex(token)] as [String: Any]) { $1 })
    }
    guard watched.insert(activity.id) else { return }
    Task { [weak self] in
      for await token in activity.pushTokenUpdates {
        self?.sendEvent("onPushToken", info.merging(["token": hex(token)] as [String: Any]) { $1 })
      }
    }
    Task { [weak self] in
      for await state in activity.activityStateUpdates
      where state == .ended || state == .dismissed {
        self?.watched.remove(activity.id)
        self?.sendEvent("onEnd", info)
        return
      }
    }
  }
}

private func hex(_ data: Data) -> String {
  data.map { String(format: "%02x", $0) }.joined()
}

private final class Generation {
  private let lock = NSLock()
  private var value = 0

  var current: Int {
    lock.lock()
    defer { lock.unlock() }
    return value
  }

  func advance() {
    lock.lock()
    defer { lock.unlock() }
    value += 1
  }

  /// Runs `body` while no `advance` can, and only if none has since `seen`.
  func ifCurrent<T>(_ seen: Int, _ body: () throws -> T) rethrows -> T? {
    lock.lock()
    defer { lock.unlock() }
    guard value == seen else { return nil }
    return try body()
  }
}

private final class WatchedActivities {
  private let lock = NSLock()
  private var ids = Set<String>()

  /// True when the id was not watched yet.
  func insert(_ id: String) -> Bool {
    lock.lock()
    defer { lock.unlock() }
    return ids.insert(id).inserted
  }

  func remove(_ id: String) {
    lock.lock()
    defer { lock.unlock() }
    ids.remove(id)
  }
}
