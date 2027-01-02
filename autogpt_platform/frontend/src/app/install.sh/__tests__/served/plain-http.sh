#!/bin/sh
# The AutoGPT at http://192.168.1.20:3000 gives no command that connects a computer: it is
# reached over plain HTTP, and is not on the computer the command is run on.
{
    printf '\nAutoGPT install failed: %s\n' 'This AutoGPT is reached over plain HTTP. A computer can only connect over HTTPS, unless AutoGPT runs on that same computer.' >&2
    exit 1
}
