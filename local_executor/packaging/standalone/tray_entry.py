"""What the standalone `autogpt-tray` runs (autogpt-shim.spec): the tray
program, which on Windows is a windowed program beside `autogpt-shim`.

Setup and the updater start this program for a moment's work of their own
(autogpt_local_executor/tray/hooks.py), which is answered first, before the
tray itself is loaded."""

import sys

from autogpt_local_executor.tray import hooks

answered = hooks.answer(sys.argv[1:])
if answered is None:
    from autogpt_local_executor.tray.app import main

    answered = main()
raise SystemExit(answered)
