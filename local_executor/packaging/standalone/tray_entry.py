"""What the standalone `autogpt-tray` runs (autogpt-shim.spec): the tray
program, which on Windows is a windowed program beside `autogpt-shim`."""

from autogpt_local_executor.tray.app import main

raise SystemExit(main())
