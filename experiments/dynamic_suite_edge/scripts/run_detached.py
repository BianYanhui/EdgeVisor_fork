#!/usr/bin/env python3
"""Run a command in a fully detached session.

The orchestration driver has to outlive the shell that starts it: a sweep is
hours long, and a terminal that closes must not take the run down with it. A
plain ``nohup ... &`` is not enough, because the process stays in the caller's
session and a session-wide hangup still reaches it. This forks twice and calls
``setsid`` in between, which is the standard daemon handshake: the final process
has no controlling terminal, its own session, and its own process group.

Usage:
    python3 run_detached.py <pid_file> <log_file> -- <cmd> [args...]
"""

import os
import sys


def main():
    if len(sys.argv) < 5 or sys.argv[3] != "--":
        sys.stderr.write(__doc__)
        return 2
    pid_file, log_file = sys.argv[1], sys.argv[2]
    cmd = sys.argv[4:]

    if os.fork() > 0:
        # Parent returns immediately; the child is reparented to init.
        print("detached")
        return 0
    os.setsid()
    if os.fork() > 0:
        os._exit(0)

    sys.stdout.flush()
    sys.stderr.flush()
    devnull = os.open(os.devnull, os.O_RDONLY)
    os.dup2(devnull, 0)
    log = os.open(log_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    os.dup2(log, 1)
    os.dup2(log, 2)
    with open(pid_file, "w") as fh:
        fh.write(str(os.getpid()))
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    sys.exit(main())
