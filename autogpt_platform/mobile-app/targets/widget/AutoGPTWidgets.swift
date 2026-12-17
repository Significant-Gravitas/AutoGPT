import SwiftUI
import WidgetKit

// Every widget the app ships, one per line.
@main
struct AutoGPTWidgets: WidgetBundle {
  var body: some Widget {
    TaskActivityWidget()
  }
}
