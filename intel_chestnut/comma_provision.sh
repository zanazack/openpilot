#!/usr/bin/env bash
# comma four provisioning for the Intel node, end to end. Idempotent; fails closed; --dry-run / --verify change nothing.
#
#   build  <clone> [--base openpilot|sunnypilot] [--pin SHA] [--allow-other-base] [--with-radar-optin] [--with-dm-tighten] [--with-dm-off] [--without-x9-link] [--with-lane-guard]
#          [--without-parking-mode] [--without-safety-gear-guard] [--with-safety-parking] [--without-node-hmi] [--with-hmi-r171] [--with-hmi-prompt] [--without-speed-cap] [--without-hazard-alerts] [--dry-run]
#          On the build host. <clone> must contain the commit this repo pins for upstream/<base> (the submodule pointer,
#          read only). Then patch 0001 (+0002 with --with-radar-optin, 0003 with --with-dm-tighten, 0012 only with --with-dm-off,
#          0013 by default (off with --without-x9-link), 0014 only with --with-lane-guard, 0004/0005 + 0006/0006s, 0009/0009s, 0010/0010s and 0011/0011s
#          by default, off with --without-parking-mode / --without-node-hmi / --without-speed-cap / --without-hazard-alerts; panda gear guard 0007 by default, off with --without-safety-gear-guard;
#          0008/0008s with --with-safety-parking) is checked with `git apply --check` and applied, and the overlay files
#          are copied (scripts/install_overlay.sh). The comma-side scripts ship in <clone>/intel_chestnut/.
#          The truck base is openpilot (D-29): a sunnypilot clone is built only with an explicit --base sunnypilot.
#   device [--iface IF] [--node HOST:PORT] [--base openpilot|sunnypilot] [--dry-run|--verify] [--disable]
#          ON THE COMMA FOUR as root. Persistent NetworkManager profile for the USB-Ethernet link (192.168.77.1/24, never the
#          default route) under /data/etc/NetworkManager/system-connections, which AGNOS symlinks from the read-only root.
#          Then it brings the link up and writes /data/intel_node (default 192.168.77.2:5599). --disable removes
#          /data/intel_node: the on-device model is used again after openpilot restarts. Then the settings lock below.
#   settings [--base openpilot|sunnypilot] [--params-dir DIR] [--openpilot-dir DIR] [--dry-run|--verify]
#          The sunnypilot settings lock (D-29), also run by `device`: Quiet Mode off, no uploads while driving, updates off,
#          lane change on nudge only, the stock driving model (the node path), speed limits at most "warning". openpilot:
#          nothing to set. The base is read from /data/openpilot unless --base is given.
#   remote <ssh-host> [device options]
#          Runs `device` on the comma four over ssh (e.g. r1t-comma), via sudo. The script itself is streamed, nothing is copied.
#
# --dry-run reports what would change and exits 0. --verify reports the same and exits 1 if anything would change.
set -euo pipefail

HERE="$(cd "$(dirname "$0")/.." && pwd)"
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
COMMA_IP=192.168.77.1/24
NODE_DEFAULT=192.168.77.2:5599
NM_DIR=/data/etc/NetworkManager/system-connections
NM_NAME=intel-node
NODE_FILE=/data/intel_node
PARAMS_DIR=/data/params/d
OP_DIR=/data/openpilot
CHANGES=0
MODE=apply

# sunnypilot settings lock (D-29). Names and defaults: upstream/sunnypilot/openpilot/common/params_keys.h at the pin.
SP_LOCK_SET=(
  "QuietMode=0"            # :192; on, it mutes the D-10 preAlert chime (sunnypilot/selfdrive/ui/quiet_mode.py:12-18,32-40)
  "OnroadUploads=0"        # :190, default 1; 0 = uploader offroad only (system/manager/process_config.py:100-104)
  "DisableUpdates=1"       # :34; no update check, so no onroad lock-out after ~27 h / 84 routes (docs/OFFLINE.md M-7)
  "AutoLaneChangeTimer=0"  # :154; 0 = NUDGE, no lane change without the driver's nudge (auto_lane_change.py:15-23,99-100)
)
# :210-212; an empty slot means the stock runner, the only one that runs the patched modeld (sunnypilot/models/helpers.py:124-128)
SP_LOCK_ABSENT=(ModelManager_ActiveBundle ModelManager_ActiveBundleUSBGPU ModelManager_ActiveBundleChestnut)
SP_RUNNER_STOCK=2          # ModelRunnerTypeCache (:183), custom.capnp Runner.stock; modeld runs only then (process_config.py:93-95,127)
SP_SPEED_LIMIT_MAX=2       # SpeedLimitMode (:285): 0 off, 1 information, 2 warning, 3 assist (speed_limit/common.py:25-29)

die() { echo "comma_provision: $*" >&2; exit 1; }
usage() { sed -n '2,25p' "$SELF" | sed 's/^# \{0,1\}//'; exit 2; }

# ---------------------------------------------------------------- build host
build() {
  local clone="" base="" pin="" other=0 radar="" dm="" dmoff="" parking="" gear="" safety="" hmi="" r171="" prompt="" cap="" haz="" x9="" lane="" dry=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --base) base="${2:?--base needs openpilot|sunnypilot}"; shift ;;
      --pin) pin="${2:?--pin needs a commit}"; shift ;;
      --allow-other-base) other=1 ;;
      --with-radar-optin) radar=--with-radar-optin ;;
      --with-dm-tighten) dm=--with-dm-tighten ;;
      --without-dm-off) dmoff=--without-dm-off ;;
      --with-dm-off) dmoff=--with-dm-off ;;
      --without-x9-link) x9=--without-x9-link ;;
      --with-lane-guard) lane=--with-lane-guard ;;
      --with-parking-mode) parking="" ;;
      --without-parking-mode) parking=--without-parking-mode ;;
      --with-safety-gear-guard) gear="" ;;
      --without-safety-gear-guard) gear=--without-safety-gear-guard ;;
      --with-safety-parking) safety=--with-safety-parking ;;
      --with-node-hmi) hmi="" ;;
      --without-node-hmi) hmi=--without-node-hmi ;;
      --with-hmi-r171) r171=--with-hmi-r171 ;;
      --with-hmi-prompt) prompt=--with-hmi-prompt ;;
      --with-speed-cap) cap="" ;;
      --without-speed-cap) cap=--without-speed-cap ;;
      --with-hazard-alerts) haz="" ;;
      --without-hazard-alerts) haz=--without-hazard-alerts ;;
      --dry-run) dry=--dry-run ;;
      -*) die "unknown build option: $1" ;;
      *) [ -z "$clone" ] || die "one clone only"; clone="$1" ;;
    esac
    shift
  done
  [ -n "$clone" ] || usage
  [ -f "$clone/openpilot/selfdrive/modeld/modeld.py" ] || die "not an openpilot/sunnypilot tree: $clone"
  git -C "$clone" rev-parse --git-dir >/dev/null 2>&1 || die "$clone is not a git checkout"
  local tree=openpilot
  [ -d "$clone/openpilot/sunnypilot" ] && tree=sunnypilot
  if [ -z "$base" ]; then
    [ "$tree" = openpilot ] || die "$clone is a sunnypilot clone; the truck default is openpilot (D-29): pass --base sunnypilot to build it"
    base=openpilot
  fi
  case "$base" in openpilot|sunnypilot) ;; *) die "--base must be openpilot or sunnypilot" ;; esac
  [ "$base" = "$tree" ] || die "--base $base, but $clone is a $tree tree"
  [ "$base" = sunnypilot ] && echo "NOTE: sunnypilot base: run '$0 device' (or settings) on the comma four for the D-29 settings lock" >&2

  if [ "$other" = 1 ]; then
    echo "WARNING: --allow-other-base: not checking $clone against the pinned $base commit; the patch check still applies" >&2
  else
    if [ -z "$pin" ]; then
      pin="$(git -C "$HERE" ls-tree HEAD "upstream/$base" 2>/dev/null | awk '$2 == "commit" {print $3}')"
      [ -n "$pin" ] || die "cannot read the upstream/$base pin from $HERE (no git metadata?): pass --pin <sha>"
    fi
    git -C "$clone" cat-file -e "$pin^{commit}" 2>/dev/null \
      || die "$clone does not have the pinned $base commit $pin: git -C '$clone' fetch origin $pin"
    git -C "$clone" merge-base --is-ancestor "$pin" HEAD \
      || die "$clone HEAD is not based on the pinned $base commit $pin: git -C '$clone' checkout -B intel-node $pin"
    local ahead
    ahead="$(git -C "$clone" rev-list --count "$pin..HEAD")"
    echo "base: $base pinned at $pin (HEAD is $ahead commit(s) past it)"
  fi

  bash "$HERE/scripts/install_overlay.sh" "$clone" $radar $dm $dmoff $parking $gear $safety $hmi $r171 $prompt $cap $haz $x9 $lane $dry
  if [ -z "$dry" ]; then
    echo "next (build host): git -C '$clone' checkout -B intel-node && git -C '$clone' add -A && git -C '$clone' commit -m 'Intel node backend' && git -C '$clone' push -u <your-fork> intel-node"
    echo "next (comma four, UI): Settings -> Software -> Uninstall -> Custom Software -> <your-fork>/intel-node; then: $0 remote r1t-comma"
  fi
}

# ---------------------------------------------------------------- comma four
usb_ifaces() {  # network interfaces whose device sits on a USB bus (the AUX USB-Ethernet adapter)
  local n
  for n in /sys/class/net/*; do
    n="$(basename "$n")"
    case "$n" in lo|wlan*|rmnet*|tun*|sit*|dummy*|ip6*|bond*|usb*|rndis*) continue ;; esac  # usb*/rndis* = gadget mode
    readlink -f "/sys/class/net/$n" 2>/dev/null | grep -q '/usb[0-9]*/' && echo "$n"
  done
  return 0
}

nm_profile() {  # iface
  cat <<EOF
[connection]
id=$NM_NAME
type=ethernet
interface-name=$1
autoconnect=true
autoconnect-priority=100

[ethernet]

[ipv4]
method=manual
address1=$COMMA_IP
never-default=true
may-fail=false

[ipv6]
method=disabled
EOF
}

# Power-cut safe (the truck is switched off right after provisioning; an unsynced write comes back empty or NUL-filled): every write is
# tmp on the same filesystem, sync, mv, sync of the directory, and every removal is followed by a sync of the directory, as openpilot's
# Params::put / Params::remove do (common/params.cc). --verify compares the exact bytes, so a NUL-padded or truncated file is a change.
sync_dir() { sync "$1" 2>/dev/null || sync; }
same_bytes() { [ -f "$2" ] && printf "$3" "$1" | cmp -s - "$2"; }  # content path printf-format

ensure_file() {  # path mode content
  if same_bytes "$3" "$1" '%s\n' && [ "$(stat -c %a "$1")" = "$2" ]; then
    echo "ok: $1"; return
  fi
  CHANGES=$((CHANGES + 1))
  if [ "$MODE" != apply ]; then echo "would write $1 (mode $2)"; return; fi
  mkdir -p "$(dirname "$1")"
  local tmp
  tmp="$(mktemp "$(dirname "$1")/.$(basename "$1").XXXXXX")"  # hidden: NetworkManager never loads a half-written profile
  printf '%s\n' "$3" > "$tmp"
  chmod "$2" "$tmp"
  sync "$tmp" 2>/dev/null || sync
  mv -f "$tmp" "$1"
  sync_dir "$(dirname "$1")"
  echo "wrote $1"
}

remove_file() {  # path
  rm -f "$1"
  sync_dir "$(dirname "$1")"
}

# params are raw files without a trailing newline: BOOL "1"/"0", INT as a decimal (upstream common/params.py:84-95)
param_now() { if [ -f "$PARAMS_DIR/$1" ]; then tr '\000' '?' < "$PARAMS_DIR/$1"; else echo "<unset>"; fi; }

ensure_param() {  # key value
  local f="$PARAMS_DIR/$1"
  if same_bytes "$2" "$f" '%s'; then echo "ok: param $1=$2"; return; fi
  CHANGES=$((CHANGES + 1))
  if [ "$MODE" != apply ]; then echo "would set param $1=$2 (now $(param_now "$1"))"; return; fi
  local tmp
  tmp="$(mktemp "$(dirname "$PARAMS_DIR")/.icn_$1.XXXXXX")"  # outside d/, same filesystem: the rename is atomic
  printf '%s' "$2" > "$tmp"
  chmod 644 "$tmp"
  chown --reference="$PARAMS_DIR" "$tmp" 2>/dev/null || true
  sync "$tmp" 2>/dev/null || sync
  mv -f "$tmp" "$f"
  sync_dir "$PARAMS_DIR"
  echo "set param $1=$2"
}

ensure_param_absent() {  # key
  if [ ! -e "$PARAMS_DIR/$1" ]; then echo "ok: param $1 unset"; return; fi
  CHANGES=$((CHANGES + 1))
  if [ "$MODE" != apply ]; then echo "would remove param $1 (now $(param_now "$1"))"; return; fi
  remove_file "$PARAMS_DIR/$1"
  echo "removed param $1"
}

installed_base() {
  if [ -d "$OP_DIR/openpilot/sunnypilot" ]; then echo sunnypilot
  elif [ -f "$OP_DIR/openpilot/selfdrive/modeld/modeld.py" ]; then echo openpilot
  else die "no openpilot or sunnypilot install in $OP_DIR: pass --base"; fi
}

settings_lock() {  # base
  if [ "$1" = openpilot ]; then echo "openpilot base: no settings lock (D-29 locks sunnypilot only)"; return; fi
  [ -d "$PARAMS_DIR" ] || die "no params directory $PARAMS_DIR"
  echo "sunnypilot settings lock (D-29) in $PARAMS_DIR ($MODE)"
  local kv
  for kv in "${SP_LOCK_SET[@]}"; do ensure_param "${kv%%=*}" "${kv#*=}"; done
  for kv in "${SP_LOCK_ABSENT[@]}"; do ensure_param_absent "$kv"; done
  if [ -e "$PARAMS_DIR/ModelRunnerTypeCache" ] && ! same_bytes "$SP_RUNNER_STOCK" "$PARAMS_DIR/ModelRunnerTypeCache" '%s'; then
    ensure_param_absent ModelRunnerTypeCache  # sunnypilot recomputes it from the (now empty) bundles
  else
    echo "ok: param ModelRunnerTypeCache $(param_now ModelRunnerTypeCache) (stock is $SP_RUNNER_STOCK)"
  fi
  local slm
  if [ ! -e "$PARAMS_DIR/SpeedLimitMode" ]; then
    echo "ok: param SpeedLimitMode unset (default 1, information)"
  else
    slm="$(tr '\000' '?' < "$PARAMS_DIR/SpeedLimitMode")"   # a NUL-padded value is not a valid mode
    if [[ "$slm" =~ ^[0-9]$ ]] && [ "$slm" -le "$SP_SPEED_LIMIT_MAX" ]; then echo "ok: param SpeedLimitMode=$slm (at most warning)"
    else ensure_param SpeedLimitMode "$SP_SPEED_LIMIT_MAX"; fi
  fi
}

settings() {
  local base=""
  MODE=apply
  while [ $# -gt 0 ]; do
    case "$1" in
      --base) base="${2:?--base needs openpilot|sunnypilot}"; shift ;;
      --params-dir) PARAMS_DIR="${2:?--params-dir needs a directory}"; shift ;;
      --openpilot-dir) OP_DIR="${2:?--openpilot-dir needs a directory}"; shift ;;
      --dry-run) MODE=dry-run ;;
      --verify) MODE=verify ;;
      *) die "unknown settings option: $1" ;;
    esac
    shift
  done
  [ -n "$base" ] || base="$(installed_base)"
  case "$base" in openpilot|sunnypilot) ;; *) die "--base must be openpilot or sunnypilot" ;; esac
  settings_lock "$base"
  if [ "$MODE" = apply ]; then
    [ "$CHANGES" = 0 ] && echo "nothing to change" || echo "done ($CHANGES change(s)); restart openpilot to pick them up"
  else
    echo "$MODE: $CHANGES change(s) would be made"
    [ "$MODE" = verify ] && [ "$CHANGES" != 0 ] && exit 1
  fi
  return 0
}

device() {
  local iface="" node="$NODE_DEFAULT" disable=0 base=""
  MODE=apply
  while [ $# -gt 0 ]; do
    case "$1" in
      --iface) iface="${2:?--iface needs a name}"; shift ;;
      --node) node="${2:?--node needs host:port}"; shift ;;
      --base) base="${2:?--base needs openpilot|sunnypilot}"; shift ;;
      --dry-run) MODE=dry-run ;;
      --verify) MODE=verify ;;
      --disable) disable=1 ;;
      *) die "unknown device option: $1" ;;
    esac
    shift
  done
  [[ "$node" =~ ^[A-Za-z0-9.-]+:[0-9]{1,5}$ ]] || die "--node must be host:port, got '$node'"
  [ "${node##*:}" -ge 1 ] && [ "${node##*:}" -le 65535 ] || die "port out of range: $node"
  [ -d /data ] && [ -f /VERSION ] || die "not a comma device (no /data or /VERSION): run this on the comma four"
  [ -n "$base" ] || base="$(installed_base)"
  case "$base" in openpilot|sunnypilot) ;; *) die "--base must be openpilot or sunnypilot" ;; esac
  if [ "$(id -u)" != 0 ]; then
    [ "$MODE" = apply ] && die "run as root: sudo bash $0 device ..."
    echo "note: not root, some checks may be incomplete" >&2
  fi
  command -v ip >/dev/null || die "'ip' not found"

  if [ -z "$iface" ]; then
    local found
    found="$(usb_ifaces)"
    [ -n "$found" ] || die "no USB Ethernet adapter found: check 'lsusb' and 'dmesg | tail' (r8152 / ax88179), or pass --iface"
    [ "$(printf '%s\n' "$found" | wc -l)" = 1 ] || die "several USB network interfaces ($(echo $found)): pass --iface"
    iface="$found"
  fi
  [ -e "/sys/class/net/$iface" ] || die "no such interface: $iface"
  [[ "$iface" =~ ^(lo|wlan.*|rmnet.*)$ ]] && die "refusing to configure $iface"
  echo "comma four: $iface -> $COMMA_IP, node $node ($MODE)"

  ensure_file "$NM_DIR/$NM_NAME.nmconnection" 600 "$(nm_profile "$iface")"

  if ip -o -4 addr show dev "$iface" | grep -q " ${COMMA_IP} "; then
    echo "ok: $iface has $COMMA_IP"
  else
    CHANGES=$((CHANGES + 1))
    if [ "$MODE" != apply ]; then
      echo "would bring up $iface with $COMMA_IP"
    else
      if command -v nmcli >/dev/null; then
        nmcli connection reload || true
        nmcli connection up "$NM_NAME" ifname "$iface" || echo "nmcli could not activate $NM_NAME; setting the address directly" >&2
      fi
      if ! ip -o -4 addr show dev "$iface" | grep -q " ${COMMA_IP} "; then
        ip link set "$iface" up
        ip addr replace "$COMMA_IP" dev "$iface"
      fi
      ip -o -4 addr show dev "$iface" | grep -q " ${COMMA_IP} " || die "$iface did not take $COMMA_IP"
      echo "up: $(ip -br addr show "$iface")"
    fi
  fi
  if ip -4 route show default | grep -q " dev $iface "; then
    die "a default route goes through $iface: the node link must never carry the comma four's internet traffic"
  fi

  if [ "$disable" = 1 ]; then
    if [ -e "$NODE_FILE" ]; then
      CHANGES=$((CHANGES + 1))
      if [ "$MODE" = apply ]; then remove_file "$NODE_FILE"; echo "removed $NODE_FILE (on-device model after openpilot restarts)"
      else echo "would remove $NODE_FILE"; fi
    else
      echo "ok: $NODE_FILE absent (node disabled)"
    fi
  else
    ensure_file "$NODE_FILE" 644 "$node"
  fi

  local host="${node%:*}"
  if ping -c 2 -W 1 "$host" >/dev/null 2>&1; then echo "node $host reachable"; else echo "node $host not reachable yet (powered and configured?)"; fi

  settings_lock "$base"

  if [ "$MODE" = apply ]; then
    [ "$CHANGES" = 0 ] && echo "nothing to change" || echo "done ($CHANGES change(s)); restart openpilot to pick up $NODE_FILE"
  else
    echo "$MODE: $CHANGES change(s) would be made"
    [ "$MODE" = verify ] && [ "$CHANGES" != 0 ] && exit 1
  fi
  return 0
}

remote() {
  local host="${1:?usage: $0 remote <ssh-host> [device options]}"
  shift
  command -v ssh >/dev/null || die "ssh not found"
  ssh -o BatchMode=yes "$host" "sudo bash -s -- device $(printf '%q ' "$@")" < "$SELF"
}

cmd="${1:-}"
[ $# -gt 0 ] && shift
case "$cmd" in
  build) build "$@" ;;
  device) device "$@" ;;
  settings) settings "$@" ;;
  remote) remote "$@" ;;
  *) usage ;;
esac
