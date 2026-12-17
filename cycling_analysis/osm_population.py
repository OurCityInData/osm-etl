"""
Population columns for Portugal, from the municipality boundaries
inside the OpenStreetMap extract the run already downloads.

OSM's admin_level=7 relations carry `population` (mostly the 2021 census, see
`population:date`) and `ref:ine`, the 4-digit municipality code that GADM keeps
in CC_2, so the two are joined by code, with no name matching. These are
volunteer-entered copies of census figures, not an official download.
"""
import re
import subprocess
from pathlib import Path

import pandas as pd

_ESCAPE = re.compile(r'%([0-9a-fA-F]+)%')


def _decode(text: str) -> str:
    """Undoes OPL's escaping ('%20%' -> ' ')."""
    return _ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text)


def parse_opl_population(opl: str) -> pd.DataFrame:
    """code / name / population / date for every municipality relation in OPL text
    that has both a `ref:ine` code and a whole-number `population`."""
    rows = []
    for line in opl.splitlines():
        if not line.startswith('r'):
            continue
        field = next((part[1:] for part in line.split(' ') if part.startswith('T')), '')
        tags = {_decode(k): _decode(v) for k, v in (kv.split('=', 1) for kv in field.split(',') if '=' in kv)}
        if (tags.get('admin_level') == '7' and tags.get('boundary') == 'administrative'
                and tags.get('ref:ine') and tags.get('population', '').isdigit()):
            rows.append({'code': tags['ref:ine'], 'name': tags.get('name'),
                         'population': int(tags['population']), 'date': tags.get('population:date')})
    return pd.DataFrame(rows, columns=['code', 'name', 'population', 'date'])


def read_osm_population(pbf_path: Path) -> pd.DataFrame:
    """Runs osmium (already required by the pipeline) over the country extract."""
    result = subprocess.run(
        ['osmium', 'tags-filter', '-R', str(pbf_path), 'r/admin_level=7', '-f', 'opl', '-o', '-'],
        capture_output=True, check=True,
    )
    return parse_opl_population(result.stdout.decode('utf-8'))


def match_osm_population(gdf, osm_population: pd.DataFrame, code_col: str = 'CC_2'):
    """Adds a `population` column to the GADM frame; unmatched rows stay NaN."""
    duplicated = osm_population.code[osm_population.code.duplicated()]
    if len(duplicated):
        raise ValueError(f'OSM lists these municipality codes twice: {sorted(duplicated)}')
    out = gdf.copy()
    out['population'] = out[code_col].map(osm_population.set_index('code')['population']).astype(float)
    missing = out[out['population'].isna()]
    print(f'Population matched for {len(out) - len(missing)} of {len(out)} municipalities.')
    if len(missing):
        print(f'   No population for {code_col}: {sorted(missing[code_col].astype(str))}')
    return out
