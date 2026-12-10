"""Standalone ASPIRE (cap_harness) local inference services with ZERO CaP-X dependency."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get('CAP_PROJECT_ROOT', Path(__file__).resolve().parents[2])).resolve()
SAM3_SHA256 = '9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e'


def _launch_sam3(host: str, port: int, device: str) -> None:
    checkpoint = ROOT / 'models/sam3/sam3.pt'
    sha = hashlib.sha256()
    with checkpoint.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            sha.update(chunk)
    if sha.hexdigest() != SAM3_SHA256:
        raise RuntimeError(f'SAM3 SHA256 mismatch: {sha.hexdigest()}')
    import sam3.model_builder as builder

    builder.download_ckpt_from_hf = lambda: str(checkpoint)
    print(json.dumps({'provider': 'aspire_sam3', 'checkpoint': str(checkpoint), 'sha256': sha.hexdigest()}), flush=True)
    from cap_harness.providers.sam3.service import main as sam3_main

    sys.argv = ['cap_harness.providers.sam3.service', '--host', host, '--port', str(port), '--device', device]
    sam3_main()


def _launch_grasp(host: str, port: int, device: str) -> None:
    vendor_root = ROOT / 'third_party'
    if not (vendor_root / 'contact_graspnet_pytorch').is_dir():
        raise RuntimeError(f'Standalone vendor directory missing: {vendor_root / "contact_graspnet_pytorch"}')
    os.environ['CAP_HARNESS_VENDOR_ROOT'] = str(vendor_root)
    print(json.dumps({'provider': 'aspire_graspnet', 'vendor_root': str(vendor_root)}), flush=True)
    from cap_harness.providers.graspnet.service import main as grasp_main

    sys.argv = ['cap_harness.providers.graspnet.service', '--host', host, '--port', str(port), '--device', device]
    grasp_main()


def main() -> None:
    parser = argparse.ArgumentParser(description='Launch standalone ASPIRE provider services (no CaP-X)')
    parser.add_argument('service', choices=['sam3', 'grasp'])
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.service == 'sam3':
        _launch_sam3(args.host, args.port or 8114, args.device)
    else:
        _launch_grasp(args.host, args.port or 8115, args.device)


if __name__ == '__main__':
    main()
