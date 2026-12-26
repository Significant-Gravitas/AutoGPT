import SwiftUI
import WidgetKit

struct HomeWidgetView: View {
  @Environment(\.widgetFamily) private var family
  let entry: HomeWidgetEntry

  private var askURL: URL { HomeWidgetLink.askOtto(token: entry.snapshot?.askToken) }

  var body: some View {
    Group {
      if family == .systemSmall {
        AskOttoTile().widgetURL(askURL)
      } else {
        // A row without its own link (a running workflow) opens Home.
        NeedsYouList(snapshot: entry.snapshot, askURL: askURL).widgetURL(HomeWidgetLink.home)
      }
    }
    .containerBackground(for: .widget) { Color("$widgetBackground") }
  }
}

private struct MicBadge: View {
  let size: CGFloat

  var body: some View {
    Image(systemName: "mic.fill")
      .font(.system(size: size * 0.45, weight: .semibold))
      .foregroundStyle(.white)
      .frame(width: size, height: size)
      .background(Circle().fill(Color("brand")))
  }
}

private struct AskOttoTile: View {
  var body: some View {
    VStack(alignment: .leading) {
      MicBadge(size: 44)
      Spacer()
      Text("Ask Otto")
        .font(.headline)
        .foregroundStyle(Color("textPrimary"))
    }
    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .leading)
    .accessibilityElement(children: .ignore)
    .accessibilityLabel("Ask Otto")
  }
}

private struct NeedsYouList: View {
  let snapshot: HomeWidgetSnapshot?
  let askURL: URL

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      HStack {
        Text("What needs you")
          .font(.subheadline.weight(.semibold))
          .foregroundStyle(Color("textMuted"))
        Spacer()
        Link(destination: askURL) {
          Label("Ask Otto", systemImage: "mic.fill")
            .font(.footnote.weight(.semibold))
            .foregroundStyle(.white)
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .background(Capsule().fill(Color("brand")))
        }
      }
      content
      Spacer(minLength: 0)
    }
  }

  @ViewBuilder private var content: some View {
    if let snapshot {
      if snapshot.items.isEmpty {
        Note(text: "Nothing needs you right now.")
      } else {
        VStack(alignment: .leading, spacing: 6) {
          ForEach(snapshot.items.prefix(HomeWidgetSnapshot.maxItems)) { item in
            ItemRow(item: item)
          }
        }
        .privacySensitive()
      }
      Spacer(minLength: 0)
      HStack(spacing: 3) {
        Text("Updated")
        Text(snapshot.updated, style: .time)
      }
      .font(.caption2)
      .foregroundStyle(Color("textMuted"))
    } else {
      Note(text: "Open AutoGPT to see what needs you.")
    }
  }
}

private struct Note: View {
  let text: String

  var body: some View {
    Text(text)
      .font(.footnote)
      .foregroundStyle(Color("textMuted"))
  }
}

private struct ItemRow: View {
  let item: HomeWidgetSnapshot.Item

  private var dot: Color {
    switch item.kind {
    case "running": Color("working")
    case "queued": Color("textMuted")
    default: Color("needsYou")
    }
  }

  var body: some View {
    if let url = HomeWidgetLink.item(item.target) {
      Link(destination: url) { row }
    } else {
      row
    }
  }

  private var row: some View {
    HStack(spacing: 8) {
      Circle().fill(dot).frame(width: 7, height: 7)
      Text("\(Text(item.title).foregroundStyle(Color("textPrimary")))  \(Text(item.detail).foregroundStyle(Color("textMuted")))")
        .font(.footnote)
        .lineLimit(1)
    }
    .accessibilityElement(children: .combine)
  }
}
