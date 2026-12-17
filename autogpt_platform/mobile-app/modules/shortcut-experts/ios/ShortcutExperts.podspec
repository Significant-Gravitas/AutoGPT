Pod::Spec.new do |s|
  s.name = 'ShortcutExperts'
  s.version = '1.0.0'
  s.summary = 'Writes the team snapshot used by AutoGPT Shortcuts.'
  s.homepage = 'https://github.com/Significant-Gravitas/AutoGPT'
  s.license = 'PolyForm Shield 1.0.0'
  s.author = 'Significant Gravitas'
  s.platforms = { :ios => '16.4' }
  s.swift_version = '5.9'
  s.source = { :path => '.' }
  s.static_framework = true
  s.dependency 'ExpoModulesCore'
  s.source_files = '*.swift'
end
