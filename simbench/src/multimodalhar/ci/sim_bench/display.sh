#!/bin/sh
# Run a command with an X display for the offscreen OpenGL camera (copy of DiscoSim docker/runtime/with-display >= 0.16.1:
# the 0.16.0 runtime images still start Xvfb through xvfb-run, which can block forever).
#  - a display is already set, or no command: run as is
#  - this image has no renderer (radar-only scope, /etc/discosim-no-display): run as is, no Xvfb
#  - else start Xvfb on a free display, wait at most 10 s for its socket, run the command, stop Xvfb.
# Xvfb is started directly instead of through xvfb-run: xvfb-run waits for a ready signal that can get lost in
# containers and then blocks forever (seen in CI). If Xvfb does not come up, the command runs without a display
# and DiscoSim reports the missing renderer itself.
if [ -n "$DISPLAY" ] || [ "$#" -eq 0 ] || [ -e /etc/discosim-no-display ]; then exec "$@"; fi
n=99
while [ -e "/tmp/.X$n-lock" ] || [ -e "/tmp/.X11-unix/X$n" ]; do n=$((n - 1)); [ "$n" -gt 80 ] || break; done
Xvfb ":$n" -screen 0 1280x1024x24 -nolisten tcp >"/tmp/xvfb.$n.log" 2>&1 &
xpid=$!
i=0
while [ ! -e "/tmp/.X11-unix/X$n" ] && [ "$i" -lt 100 ] && kill -0 "$xpid" 2>/dev/null; do sleep 0.1; i=$((i + 1)); done
if [ -e "/tmp/.X11-unix/X$n" ]; then
    export DISPLAY=":$n"
else
    echo "with-display: Xvfb did not start (/tmp/xvfb.$n.log); running without a display" >&2
fi
"$@"
rc=$?
kill "$xpid" 2>/dev/null
exit "$rc"
