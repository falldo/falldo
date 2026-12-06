"""Pair the debug app with the running local receiver once over USB (no runtime USB tunnel)."""
import argparse
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--adb',default=r'C:\Android\Sdk\platform-tools\adb.exe')
    parser.add_argument('--serial')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--capture-interval-ms',type=int,choices=[200,700],help='Controlled requested cadence; actual speed must be measured. Omit to preserve the app setting.')
    args=parser.parse_args()
    with urlopen(f'http://127.0.0.1:{args.port}/api/live/status',timeout=5) as response:
        connection=json.load(response)['connection']
    command=[args.adb]+(['-s',args.serial] if args.serial else [])
    subprocess.run(command+['shell','am','force-stop','com.google.ar.core.examples.java.helloar'],check=True,capture_output=True)
    launch=command+['shell','am','start','-n','com.google.ar.core.examples.java.helloar/.HelloArActivity',
        '--es','live_url',connection['url'],'--es','live_token',connection['token']]
    if args.capture_interval_ms is not None:
        launch+=['--ei','live_interval_ms',str(args.capture_interval_ms)]
    subprocess.run(launch,check=True,capture_output=True)
    print('PC address and pairing code saved in app. No adb reverse/forward or USB data transfer is used.')
    if args.capture_interval_ms is not None:
        print(f'Requested capture interval: {args.capture_interval_ms} ms. Actual cadence, tracking and depth freshness remain unverified.')


if __name__=='__main__':main()
