#!/bin/bash
# Set the clock from an HTTPS Date header when NTP (UDP 123) is blocked, as on the Makerere lab network.
# Only acts while systemd-timesyncd reports NTPSynchronized=no. Accuracy is about 1 s, fine for logs and file names.
set -u
[ "$(timedatectl show -p NTPSynchronized --value 2>/dev/null)" = "yes" ] && exit 0
for url in https://www.google.com https://cloudflare.com https://www.microsoft.com; do
  d=$(curl -sI -m 10 "$url" | tr -d '\r' | awk -F': ' 'tolower($1)=="date"{print $2; exit}')
  if [ -n "$d" ]; then
    before=$(date -u +%s); date -u -s "$d" >/dev/null && after=$(date -u +%s)
    logger -t http-timesync "Clock set from $url: $d (moved $((after - before)) s)"
    exit 0
  fi
done
logger -t http-timesync "No HTTP Date header reachable; clock unchanged"
exit 1
