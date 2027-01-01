import SwiftUI
import WidgetKit

struct HomeWidgetEntry: TimelineEntry {
  let date: Date
  let snapshot: HomeWidgetSnapshot?
}

/// The app reloads the widget each time it saves a snapshot. The timeline
/// also reads it again every 15 minutes; it never fetches by itself.
struct HomeWidgetProvider: TimelineProvider {
  func placeholder(in context: Context) -> HomeWidgetEntry {
    HomeWidgetEntry(date: .now, snapshot: .preview)
  }

  func getSnapshot(in context: Context, completion: @escaping (HomeWidgetEntry) -> Void) {
    let snapshot = context.isPreview ? .preview : HomeWidgetSnapshot.load()
    completion(HomeWidgetEntry(date: .now, snapshot: snapshot))
  }

  func getTimeline(in context: Context, completion: @escaping (Timeline<HomeWidgetEntry>) -> Void) {
    let entry = HomeWidgetEntry(date: .now, snapshot: HomeWidgetSnapshot.load())
    let next = Date.now.addingTimeInterval(15 * 60)
    completion(Timeline(entries: [entry], policy: .after(next)))
  }
}

struct HomeWidget: Widget {
  let kind = "HomeWidget"

  var body: some WidgetConfiguration {
    StaticConfiguration(kind: kind, provider: HomeWidgetProvider()) { entry in
      HomeWidgetView(entry: entry)
    }
    .configurationDisplayName("Ask Otto")
    .description("Talk to Otto in one tap, and see what needs you and what your team is working on.")
    .supportedFamilies([.systemSmall, .systemMedium])
  }
}
