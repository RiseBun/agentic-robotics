"""Bound startup to standalone ASPIRE inference servers (SAM3:8114, GraspNet:8115, cuRobo:8118)."""
import os
import socket
import time

raw_ports = os.environ.get('AGENTIC_WAIT_PORTS', '8114,8115,8118')
pending = {int(p.strip()) for p in raw_ports.split(',') if p.strip()}
deadline = time.monotonic() + 180
while pending and time.monotonic() < deadline:
    for port in list(pending):
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=0.5):
                pending.remove(port)
        except OSError:
            pass
    if pending:
        time.sleep(0.5)
if pending:
    raise SystemExit(f'Inference services not ready: {sorted(pending)}; inspect systemd user logs')
print('All standalone ASPIRE inference services are listening', flush=True)
