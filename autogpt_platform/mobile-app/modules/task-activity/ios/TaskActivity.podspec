Pod::Spec.new do |s|
  s.name = 'TaskActivity'
  s.version = '1.0.0'
  s.summary = 'Starts and ends the Live Activity that follows a running task.'
  s.homepage = 'https://github.com/Significant-Gravitas/AutoGPT'
  s.license = 'PolyForm Shield 1.0.0'
  s.author = 'Significant Gravitas'
  s.platforms = { :ios => '16.4' }
  s.swift_version = '5.9'
  s.source = { :path => '.' }
  s.static_framework = true
  s.dependency 'ExpoModulesCore'
  s.frameworks = 'ActivityKit'
  s.source_files = '*.swift'
end
