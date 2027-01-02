import SwiftUI
import WidgetKit

/// Every widget and Live Activity in the extension, one per line.
@main
struct AutoGPTWidgets: WidgetBundle {
  var body: some Widget {
    HomeWidget()
    TaskActivityWidget()
  }
}
