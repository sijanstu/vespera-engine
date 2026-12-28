#!/bin/sh
# Opens VESPERA Realms in a dedicated GPU app window (Chrome/Brave app mode) at full 120 Hz.
URL="${1:-http://localhost:5181/index.html}"
SIZE="${VESPERA_SIZE:-1440,900}"
for browser in "/Applications/Google Chrome.app" "/Applications/Brave Browser.app" "/Applications/Microsoft Edge.app" "/Applications/Chromium.app"; do
  if [ -d "$browser" ]; then
    exec open -na "$browser" --args --app="$URL" --window-size="$SIZE" \
      --enable-gpu-rasterization --ignore-gpu-blocklist --disable-frame-rate-limit --disable-gpu-vsync
  fi
done
exec open "$URL"
