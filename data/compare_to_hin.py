"""Compare Wake Mapped road-design percentiles with CAMPO's bicycle and pedestrian High-Injury Network.

What it does, in plain steps:
1. Reads wake-segment-scores.csv (the published scores) and a GeoJSON copy of CAMPO's HIN_BikePed layer.
2. Marks every Wake Mapped segment whose midpoint lies within BUFFER_M metres of an HIN corridor.
3. Prints how those segments rank in the Wake Mapped percentile, and how many of the top-ranked
   state-road segments sit on an HIN corridor.

Get the HIN file (public, layer 4 of the CAMPO service) from:
https://services7.arcgis.com/IJkew2K5L57QJsdx/arcgis/rest/services/CAMPO_Safety_Analysis_Layers_05042026/FeatureServer/4/query?where=1%3D1&outFields=*&outSR=4326&f=geojson
Run:  python compare_to_hin.py hin_bikeped.geojson [buffer_m]
Needs: numpy, shapely (pip install numpy shapely)
"""
import sys, json, csv, math
import numpy as np
from shapely.geometry import shape, Point
from shapely.strtree import STRtree
from shapely.ops import transform

hin_path = sys.argv[1]
BUFFER_M = float(sys.argv[2]) if len(sys.argv) > 2 else 30.0
rows = list(csv.DictReader(open('wake-segment-scores.csv', encoding='utf-8')))
lat0 = 35.78
kx = 111320 * math.cos(math.radians(lat0)); ky = 110574   # metres per degree, good enough across Wake County
xy = np.array([[(float(r['mid_lon']) + 78.6) * kx, (float(r['mid_lat']) - lat0) * ky] for r in rows])
pct = np.array([int(r['risk_percentile']) for r in rows])
state = np.array([int(r['state_road']) for r in rows])
tree = STRtree([Point(x, y) for x, y in xy])

on = np.zeros(len(rows), bool); corridors_in_wake = 0
for f in json.load(open(hin_path))['features']:
    g = transform(lambda x, y, z=None: ((x + 78.6) * kx, (y - lat0) * ky), shape(f['geometry']))
    hit = tree.query(g.buffer(BUFFER_M), predicate='contains')
    if len(hit): corridors_in_wake += 1; on[hit] = True

def line(name, m):
    p = pct[m]
    print(f"{name:<42} n={m.sum():>6}  median={np.median(p):>3.0f}  top10%={np.mean(p >= 90)*100:>3.0f}%  top5%={np.mean(p >= 95)*100:>3.0f}%  99+={np.mean(p >= 99)*100:>3.0f}%")

print(f"buffer {BUFFER_M:.0f} m, HIN corridors that reach Wake County: {corridors_in_wake}, segments on HIN: {on.sum()}")
line('On HIN, state roads only', on & (state == 1))
line('All state-road segments', state == 1)
line('On HIN, all roads', on)
line('All segments', np.ones(len(rows), bool))
for t, lab in ((99, 'percentile 99+'), (95, 'percentile 95+'), (90, 'percentile 90+')):
    m = (pct >= t) & (state == 1)
    print(f"State-road segments at {lab}: {m.sum()}, on an HIN corridor: {(m & on).sum()} ({(m & on).sum()/m.sum()*100:.0f}%)")
print(f"Share of all state-road segments on HIN: {(on & (state == 1)).sum()/(state == 1).sum()*100:.0f}%")
