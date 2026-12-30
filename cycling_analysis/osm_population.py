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

import numpy as np
import pandas as pd

from .municipalities import GADM_NAME_COL, NAME_SOURCE_COL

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


def apply_osm_names(summary: pd.DataFrame, gdf, osm_population: pd.DataFrame,
                    gid_col: str, code_col: str = 'CC_2') -> pd.DataFrame:
    """
    GADM strips the spaces from Portuguese names ('VilaNovadeGaia'). Replace
    `Municipality` with OSM's name, joined by the same municipality code as the
    population, and add that code as `INE code` (the webapp needs it for the map
    and the district filter). The GADM name is kept in `Municipality (GADM name)`
    and `Name source` records 'osm' or 'gadm', as apply_ine_names does for Spain.
    Returns a copy; a row with no OSM name keeps GADM's.
    """
    out = summary.copy()
    codes = out['GADM ID'].map(gdf.set_index(gid_col)[code_col])
    codes = codes.where(codes.astype(str).str.fullmatch(r'\d{4}'))
    osm_name = codes.map(osm_population.dropna(subset=['name']).set_index('code')['name'])
    has_name = osm_name.notna()
    out['INE code'] = codes
    out[GADM_NAME_COL] = out['Municipality']
    out.loc[has_name, 'Municipality'] = osm_name[has_name]
    out[NAME_SOURCE_COL] = np.where(has_name, 'osm', 'gadm')
    return out
