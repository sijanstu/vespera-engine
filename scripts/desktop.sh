#!/bin/sh
# Opens VESPERA Realms in a dedicated GPU app window (Chrome/Brave app mode).
# Keep the browser's frame pacing on: disabling vsync/frame-rate limits lets Chrome
# present partially composited frames on macOS, which looks like rectangular tears
# even though each WebGL frame is complete.
URL="${1:-http://localhost:5181/index.html}"
SIZE="${VESPERA_SIZE:-1440,900}"
for browser in "/Applications/Google Chrome.app" "/Applications/Brave Browser.app" "/Applications/Microsoft Edge.app" "/Applications/Chromium.app"; do
  if [ -d "$browser" ]; then
    exec open -na "$browser" --args --app="$URL" --window-size="$SIZE" \
      --enable-gpu-rasterization --ignore-gpu-blocklist
  fi
done
exec open "$URL"
