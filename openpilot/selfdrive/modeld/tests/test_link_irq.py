#!/usr/bin/env python3
"""pin_link_irq / link_irq (intel_node_config.py) on a fake sysfs. Plain asserts.  python3 test_link_irq.py [path/to/intel_node_config.py]"""
import importlib.util, os, sys, tempfile
from pathlib import Path
SRC = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "intel_node_config.py")
spec = importlib.util.spec_from_file_location("inc_under_test", SRC)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

INTERRUPTS = """           CPU0       CPU1
 118:     343025          0   PDC-GIC 457 Edge      WLAN_CE_11
 664:     141662          0   PDC-GIC 170 Edge      dwc3, xhci-hcd:usb1
 993:    1060171          0   PDC-GIC 165 Edge      dwc3, xhci-hcd:usb3
"""

def world(bus="usb4", siblings=("usb3", "usb4"), interrupts=INTERRUPTS):
  d = Path(tempfile.mkdtemp())
  ctrl = d / "devices/platform/a600000.dwc3/xhci-hcd.0.auto"
  for s in siblings:
    (ctrl / s).mkdir(parents=True, exist_ok=True)
  dev = ctrl / bus / "4-1" / "4-1:1.0"
  dev.mkdir(parents=True)
  (d / "net/eth0").mkdir(parents=True)
  os.symlink(dev, d / "net/eth0/device")
  (d / "interrupts").write_text(interrupts)
  for irq in (664, 993):
    (d / f"irq/{irq}").mkdir(parents=True)
    (d / f"irq/{irq}/smp_affinity_list").write_text("0-1\n")
  calls = []
  def run(cmd):
    calls.append(cmd)
    assert cmd[:2] == ["sh", "-c"], cmd
    val, path = cmd[2][len("echo "):].split(" > ")
    Path(path).write_text(val + "\n")
    return 0
  return d, run, calls

def kw(d):
  return dict(sysfs=str(d / "net"), interrupts=str(d / "interrupts"), irq_root=str(d / "irq"))

def t_finds_controller_irq_through_the_superspeed_bus():
  d, _, _ = world()
  assert mod.link_irq("eth0", str(d / "net"), str(d / "interrupts")) == 993

def t_pins_to_cpu2_by_default_and_reports():
  d, run, calls = world()
  msg = mod.pin_link_irq("eth0", run=run, **kw(d))
  assert (d / "irq/993/smp_affinity_list").read_text().strip() == "2", msg
  assert (d / "irq/664/smp_affinity_list").read_text().strip() == "0-1", "the modem's controller is left alone"
  assert msg == "link irq 993 cpus 2", msg
  assert len(calls) == 1

def t_repeat_is_harmless():
  d, run, _ = world()
  mod.pin_link_irq("eth0", run=run, **kw(d))
  assert mod.pin_link_irq("eth0", run=run, **kw(d)) == "link irq 993 cpus 2"

def t_not_found_runs_nothing():
  d, run, calls = world(interrupts=" 118: 1 0 PDC-GIC 457 Edge WLAN_CE_11\n")
  assert mod.pin_link_irq("eth0", run=run, **kw(d)) == "link irq: not found" and calls == []

def t_no_adapter_runs_nothing():
  d, run, calls = world()
  assert mod.pin_link_irq("eth9", run=run, **kw(d)) == "link irq: not found" and calls == []

def t_empty_cpu_list_disables():
  d, run, calls = world()
  assert mod.pin_link_irq("eth0", cpus="", run=run, **kw(d)) == "link irq: left alone" and calls == []

def t_bad_cpu_list_refused():
  d, run, calls = world()
  assert "bad cpu list" in mod.pin_link_irq("eth0", cpus="2; reboot", run=run, **kw(d)) and calls == []

def t_failed_write_is_reported_not_raised():
  d, _, _ = world()
  msg = mod.pin_link_irq("eth0", run=lambda cmd: 1, **kw(d))
  assert msg == "link irq 993 cpus 0-1 (wanted 2, rc=1)", msg

def t_run_that_raises_never_escapes():
  d, _, _ = world()
  def boom(cmd): raise PermissionError("no sudo")
  assert mod.pin_link_irq("eth0", run=boom, **kw(d)).startswith("link irq: error PermissionError")

def t_ensure_node_link_logs_the_irq_line():
  src = SRC.read_text()
  assert 'irq = pin_link_irq(iface, sysfs, run=run)' in src and src.count('+ f"; {irq}"') == 2

if __name__ == "__main__":
  tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("t_")]
  fails = 0
  for name, fn in tests:
    try:
      fn(); print("PASS", name)
    except Exception as e:
      fails += 1; print("FAIL", name, type(e).__name__, e)
  print(f"{len(tests) - fails} passed, {fails} failed"); sys.exit(1 if fails else 0)
