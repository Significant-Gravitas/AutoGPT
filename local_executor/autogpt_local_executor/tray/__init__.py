"""The tray program: an icon on the desktop that shows whether this
computer is connected to AutoGPT and when a chat is using it, with the
menu a person runs the connection from.

It runs the daemon (`autogpt-shim start`) as a child process, by the rules
supervise.py has, and reads what the daemon says of itself (local_state).
`model` is what the icon and the menu are for a state, `app` what the
program does, and each OS's own tray is a thin layer under them:
`windows` so far. The command line stays as it is for servers, and for
people who want it.
"""
