"""Use the active Windows Wi-Fi interface for phone pairing."""
import ipaddress
import json
from pathlib import Path
import socket
import subprocess
import sys

PRIVATE = tuple(map(ipaddress.ip_network, ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')))


def private_address(value):
    try:
        return any(ipaddress.ip_address(value) in network for network in PRIVATE)
    except ValueError:
        return False


def choose_address():
    if sys.platform == 'win32':
        # A gateway rules out host-only adapters, even when they have an RFC1918 address.
        command = r"""
        $ErrorActionPreference = 'Stop'
        @(
          Get-NetIPConfiguration | Where-Object { $_.IPv4DefaultGateway -and $_.NetAdapter.Status -eq 'Up' } |
          ForEach-Object {
            $wifi = $_.NetAdapter.NdisPhysicalMedium -in @(1, 9, 'Native 802.11', 'Wireless LAN')
            $metric = (Get-NetIPInterface -InterfaceIndex $_.InterfaceIndex -AddressFamily IPv4).InterfaceMetric
            $address = $_.IPv4Address.IPAddress | Select-Object -First 1
            [PSCustomObject]@{ address = $address; wifi = $wifi; metric = $metric }
          }
        ) | ConvertTo-Json -Compress
        """
        try:
            response = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', command],
                                      capture_output=True, timeout=12, check=True,
                                      creationflags=subprocess.CREATE_NO_WINDOW)
            interfaces = json.loads(response.stdout or b'[]')
            if isinstance(interfaces, dict):
                interfaces = [interfaces]
            options = [item for item in interfaces if item['address'] and private_address(item['address'])]
            if options:
                return min(options, key=lambda item: (not item['wifi'], item['metric']))['address']
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    # A UDP connect asks the OS to choose a route and does not send a packet.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(('192.0.2.1', 9))
            address = probe.getsockname()[0]
            return address if private_address(address) else None
        except OSError:
            return None
