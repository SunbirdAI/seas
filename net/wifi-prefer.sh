#!/bin/bash
# Prefer Wi-Fi for internet, fall back to GSM (usb0) when Wi-Fi is down or has no internet.
# dhcpcd gives wlan0 metric 100 and usb0 metric 600 (see dhcpcd-metrics.conf), so a connected
# Wi-Fi wins. This check covers "connected but no internet": after FAILS_TO_DEMOTE failed checks
# over wlan0 it re-adds the wlan0 default route with DEMOTED_METRIC (below GSM); when Wi-Fi
# works again it restores GOOD_METRIC. Run every 30 s by wifi-prefer.timer.
set -u
CHECK_HOSTS="${CHECK_HOSTS:-1.1.1.1 8.8.8.8}"
GOOD_METRIC=100; DEMOTED_METRIC=900; FAILS_TO_DEMOTE=3
STATE=/run/wifi-prefer.fails
log(){ logger -t wifi-prefer "$*"; }

gw=$(ip -4 route show default dev wlan0 | awk '{print $3; exit}')
metric=$(ip -4 route show default dev wlan0 | grep -o 'metric [0-9]*' | awk '{print $2; exit}')
[ -z "$gw" ] && { echo 0 > "$STATE"; exit 0; }      # no Wi-Fi route: GSM already carries traffic

ok=1
for h in $CHECK_HOSTS; do ping -I wlan0 -c 1 -W 3 "$h" >/dev/null 2>&1 && { ok=0; break; }; done
fails=$(cat "$STATE" 2>/dev/null || echo 0)

set_metric(){   # $1 = new metric
  src=$(ip -4 route show default dev wlan0 | grep -o 'src [0-9.]*' | awk '{print $2; exit}')
  ip route del default via "$gw" dev wlan0 2>/dev/null
  ip route add default via "$gw" dev wlan0 ${src:+src $src} metric "$1"
}

if [ $ok -eq 0 ]; then
  echo 0 > "$STATE"
  if [ "${metric:-0}" != "$GOOD_METRIC" ]; then set_metric $GOOD_METRIC; log "Wi-Fi internet OK again: wlan0 preferred (metric $GOOD_METRIC)"; fi
else
  fails=$((fails + 1)); echo $fails > "$STATE"
  if [ $fails -ge $FAILS_TO_DEMOTE ] && [ "${metric:-0}" != "$DEMOTED_METRIC" ]; then
    set_metric $DEMOTED_METRIC; log "Wi-Fi has no internet ($fails checks): falling back to GSM (wlan0 metric $DEMOTED_METRIC)"
  fi
fi
