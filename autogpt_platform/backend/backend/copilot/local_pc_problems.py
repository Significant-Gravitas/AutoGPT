"""Why computer use that is turned on on a chat's computer is not working
there, and the name the computer's own system knows AutoGPT by.

A connected computer says why it left computer use out, where it is turned on
and can't work (``computer_use_problem`` in its hello and its status,
autogpt-local-executor ``docs/PROTOCOL.md``): macOS has not allowed it, a part
is missing, there is no desktop. The sentence for each word is here, in the
words AutoGPT on that computer has for the same thing, so the model tells the
person what the app's own menu tells them. A call to a computer use tool
returns it; nothing is said in the model's instructions. A computer from
before the word says none, and the call then says what it says of any
computer that is not offering computer use (``local_pc_access``).

macOS asks a person before a program may see the screen or control it, and
keeps what they allowed in lists under System Settings, Privacy & Security.
Both name the program that asked: "AutoGPT" for the AutoGPT app. An install
made from a command line has no app: there macOS names the program itself,
or the terminal it was started from. The platform cannot tell the two
installs apart, so a sentence gives both. Told neither, the model said
"enable it for Terminal" to a person whose list had AutoGPT in it.

Windows asks nothing of this kind, and nothing on Linux names a program
for it, so neither has a sentence here.
"""

from backend.copilot.local_pc_access import LOCAL_PC_COMPUTER_TOOL

# The switches macOS has not turned on for AutoGPT, by the computer's word
# for them, as System Settings names each.
_MACOS_SWITCHES = {
    "accessibility": "under Accessibility",
    "screen_recording": "under Screen Recording",
    "accessibility+screen_recording": "under Accessibility and under Screen Recording",
}
# What macOS shows for an install made from a command line: the program's
# own file name, which is the entry a person looks for there.
_PROGRAM = "`autogpt-shim`"
# What else keeps computer use from working, after "Computer use is not
# working on <the computer>: ".
_NOT_WORKING = {
    "missing": (
        "a part it needs is missing from that computer. AutoGPT's logs on "
        "that computer say how to add it."
    ),
    "not_starting": (
        "a part it needs did not start. AutoGPT's logs on that computer say why."
    ),
    "no_desktop": "AutoGPT found no desktop to control on that computer.",
}


def not_working_sentence(problem: str, computer: str) -> str:
    """Why computer use, turned on on *computer*, is not working there, and
    what the user does. *problem* is the computer's own word, never empty;
    *computer* is how a sentence names the computer."""
    switches = _MACOS_SWITCHES.get(problem)
    if switches is not None:
        return (
            f"Computer use is not working on {computer}: macOS has not allowed "
            "it yet. The user allows it on that computer in System Settings, "
            f"under Privacy & Security: they turn AutoGPT on {switches}, then "
            'start AutoGPT again. It is in those lists as "AutoGPT"; where '
            "AutoGPT was installed from a command line instead, it is there "
            f"as {_PROGRAM} or as the terminal that started it. After that "
            "the user is asked to approve computer use on that computer "
            "where they have not already, and then it works."
        )
    why = _NOT_WORKING.get(problem)
    if why is not None:
        return f"Computer use is not working on {computer}: {why}"
    # A word from a newer AutoGPT than this platform has a sentence for.
    return (
        f"Computer use is turned on on {computer} and is not working there. "
        "AutoGPT on that computer says why."
    )


def not_working_tell(problem: str) -> str:
    """What the model does with :func:`not_working_sentence`. It is not told
    to offer no other way: what it can do with a command is the user's to
    have."""
    if problem in _MACOS_SWITCHES:
        return (
            "Tell the user what macOS has not allowed and where they allow "
            "it, as said here."
        )
    return "Tell the user what is not working, as said here."


def not_working_refusal(name: str, problem: str, computer: str) -> str:
    """What a call to the computer use tool *name* is answered with while
    the computer says *problem* keeps computer use from working."""
    why = not_working_sentence(problem, computer)
    return f"`{name}` did not run. {why} {not_working_tell(problem)}"


def commands_run_as(platform: str) -> str:
    """What the command tool's description says of whose name the computer's
    system asks under. Empty off a Mac, where no system asks."""
    if platform.lower() != "darwin":
        return ""
    return (
        "Commands run as AutoGPT on that computer: what macOS asks the user "
        "to allow for a command, and what its Privacy & Security lists show, "
        'is named "AutoGPT"; where AutoGPT was installed from a command '
        f"line instead, the name is {_PROGRAM} or the terminal's."
    )


def screen_also(tools: frozenset[str]) -> str:
    """What the command tool's description says of computer use, on a turn
    that has *tools*: a model that could see the screen with a command
    (`screencapture`) kept doing so in a chat that had computer use. Empty
    on a turn without the tool that acts. A call says if it is off."""
    if LOCAL_PC_COMPUTER_TOOL not in tools:
        return ""
    return (
        "To see the screen or work in an app's window, this chat also has "
        f"`{LOCAL_PC_COMPUTER_TOOL}`."
    )
