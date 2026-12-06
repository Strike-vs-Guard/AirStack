#!/usr/bin/env python3
"""Download the aerial photograph under a replay track (tracks/<name>.json).

The picture is the real ground the helicopter flew over -- the airport it was
circling -- and becomes the ground of the simulation (Isaac: SVG_SCENERY=
airport) and the backdrop of the trajectory plots. Source: the USGS National
Map NAIP orthoimagery service (US Department of Agriculture aerial imagery,
public domain), https://imagery.nationalmap.gov/arcgis/rest/services/
USGSNAIPImagery/ImageServer. US only.

The image is requested north-up in geographic coordinates with its pixel
size proportional to the metric extent, which over a few km is the track's
local east/north frame to well under a metre. Its extent is written back
into the track file (``imagery`` block) so everything that draws it agrees.

    fetch_airport_imagery.py ../tracks/kcpm_r22_pattern.json
"""

import argparse
import json
import math
import os
import urllib.parse
import urllib.request

SERVICE = ('https://imagery.nationalmap.gov/arcgis/rest/services/'
           'USGSNAIPImagery/ImageServer')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('track')
    ap.add_argument('--margin-m', type=float, default=700.0,
                    help='ground shown beyond the track on every side')
    ap.add_argument('--resolution-m', type=float, default=1.5, help='metres per pixel')
    ap.add_argument('--quality', type=int, default=80, help='JPEG quality of the request')
    args = ap.parse_args()

    track = json.load(open(args.track))
    ref = track['reference']
    lat, lon = float(ref['lat']), float(ref['lon'])
    west = min(track['east_m']) - args.margin_m
    east = max(track['east_m']) + args.margin_m
    south = min(track['north_m']) - args.margin_m
    north = max(track['north_m']) + args.margin_m
    # Runways belong in the picture too.
    for runway in track.get('runways', []):
        for x, y in runway['ends_m']:
            west, east = min(west, x - 150.0), max(east, x + 150.0)
            south, north = min(south, y - 150.0), max(north, y + 150.0)
    west, south = math.floor(west / 10.0) * 10.0, math.floor(south / 10.0) * 10.0
    east, north = math.ceil(east / 10.0) * 10.0, math.ceil(north / 10.0) * 10.0
    m_per_deg_lat = 111132.92 - 559.82 * math.cos(2 * math.radians(lat))
    m_per_deg_lon = 111412.84 * math.cos(math.radians(lat)) \
        - 93.5 * math.cos(3 * math.radians(lat))
    width = int(round((east - west) / args.resolution_m))
    height = int(round((north - south) / args.resolution_m))
    if max(width, height) > 4000:
        raise SystemExit(f'{width} x {height} px exceeds the service limit of 4000; '
                         'raise --resolution-m')
    bbox = (lon + west / m_per_deg_lon, lat + south / m_per_deg_lat,
            lon + east / m_per_deg_lon, lat + north / m_per_deg_lat)
    query = urllib.parse.urlencode({
        'bbox': ','.join(f'{v:.7f}' for v in bbox),
        'bboxSR': 4326, 'imageSR': 4326, 'size': f'{width},{height}',
        'format': 'jpg', 'compressionQuality': args.quality,
        'bandIds': '0,1,2', 'f': 'image'})
    request = urllib.request.Request(f'{SERVICE}/exportImage?{query}',
                                     headers={'User-Agent': 'curl/8.5.0'})
    with urllib.request.urlopen(request, timeout=180) as response:
        kind = response.headers.get('Content-Type', '')
        data = response.read()
    if 'image' not in kind:
        raise SystemExit(f'the service answered {kind}: {data[:300]!r}')
    name = os.path.splitext(os.path.basename(args.track))[0] + '_ortho.jpg'
    path = os.path.join(os.path.dirname(os.path.abspath(args.track)), name)
    with open(path, 'wb') as f:
        f.write(data)
    track['imagery'] = {
        'file': name,
        'west_m': west, 'east_m': east, 'south_m': south, 'north_m': north,
        'width_px': width, 'height_px': height,
        'source': 'USGS National Map NAIP orthoimagery (USDA NAIP, public domain)',
        'service': SERVICE,
    }
    with open(args.track, 'w') as f:
        json.dump(track, f, separators=(',', ':'))
        f.write('\n')
    print(f'{name}: {width} x {height} px, {len(data) / 1e6:.2f} MB, '
          f'{east - west:.0f} x {north - south:.0f} m '
          f'(east {west:.0f}..{east:.0f}, north {south:.0f}..{north:.0f})')


if __name__ == '__main__':
    main()
