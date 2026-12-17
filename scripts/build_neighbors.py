"""Write one row per (municipality, neighbour) pair, by INE code.

Boundaries come from OpenStreetMap (admin_level=8) in the regional extracts
under data/, not from GADM, whose shapes are wrong for some municipalities.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import geopandas as gpd
import pandas as pd
from shapely.geometry import shape

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else 'output/spain_municipality_neighbors.csv')

shapes = {}
with tempfile.TemporaryDirectory() as tmp:
    parts = []
    for pbf in sorted(Path('data').glob('*-latest.osm.pbf')):
        print(f'reading {pbf.name}')
        part = Path(tmp) / pbf.name
        subprocess.run(['osmium', 'tags-filter', str(pbf), 'r/admin_level=8', '-o', str(part)], check=True)
        parts.append(str(part))

    # merge before building shapes: a boundary cut off at one region's edge is
    # completed by the neighbouring region's file
    # (the files were downloaded on different days, so keep only the newest
    # version of anything that appears twice)
    history = Path(tmp) / 'all.osh.pbf'
    merged = Path(tmp) / 'merged.osm.pbf'
    seq = Path(tmp) / 'merged.geojsonseq'
    subprocess.run(['osmium', 'merge', '--with-history', *parts, '-o', str(history)], check=True)
    subprocess.run(['osmium', 'time-filter', str(history), '-o', str(merged)], check=True)
    subprocess.run(['osmium', 'export', str(merged), '--geometry-types=polygon',
                    '-f', 'geojsonseq', '-o', str(seq)], check=True)

    with seq.open(encoding='utf-8') as lines:
        for line in lines:
            # each record starts with the GeoJSON-sequence separator, byte 0x1E
            feature = json.loads(line.lstrip(chr(30)))
            tags = feature['properties']
            code = tags.get('ine:municipio', '')[:5]
            if code and tags.get('admin_level') == '8':
                shapes[code] = shape(feature['geometry']).buffer(0)

munis = gpd.GeoDataFrame({'ine_code': list(shapes)}, geometry=list(shapes.values()), crs=4326).to_crs(3035)
reach = munis.buffer(5)  # 5 m, to absorb tiny gaps between boundaries

pairs = set()
for i, j in zip(*munis.sindex.query(reach, predicate='intersects')):
    # over 50 m of shared border, so touching at a corner does not count
    if i != j and reach.iloc[i].intersection(munis.geometry.iloc[j].boundary).length > 50:
        a, b = munis.ine_code.iloc[i], munis.ine_code.iloc[j]
        pairs.update([(a, b), (b, a)])

result = pd.DataFrame(sorted(pairs), columns=['ine_code', 'neighbor_ine_code'])
OUT.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUT, index=False)
print(f'{len(result):,} rows, {result.ine_code.nunique():,} of {len(munis):,} municipalities have a neighbour -> {OUT}')
