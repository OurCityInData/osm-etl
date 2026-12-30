"""Tests for osm_population.py on hand-written OPL lines (no network, no map data)."""
import pandas as pd
import pytest

from cycling_analysis.country import slugify_column
from cycling_analysis.osm_population import (
    apply_osm_names,
    match_osm_population,
    parse_opl_population,
)

OPL = '\n'.join([
    'n1 v1 dV c0 t i0 u Tplace=town x1 y1',
    'r2 v1 dV c0 t i0 u Tadmin_level=7,boundary=administrative,name=Vila%20%do%20%Bispo,'
    'population=5258,population:date=2021,ref:ine=0815,type=boundary M',
    'r3 v1 dV c0 t i0 u Tadmin_level=7,boundary=administrative,name=SemCodigo,population=100 M',
    'r4 v1 dV c0 t i0 u Tadmin_level=8,boundary=administrative,name=Parish,population=9,ref:ine=081501 M',
])


def test_parse_keeps_only_municipalities_with_code_and_population():
    got = parse_opl_population(OPL)
    assert got.to_dict('records') == [{'code': '0815', 'name': 'Vila do Bispo', 'population': 5258, 'date': '2021'}]


def test_match_is_by_code_and_leaves_unmatched_blank():
    gadm = pd.DataFrame({'CC_2': ['0815', 'NA']})
    out = match_osm_population(gadm, parse_opl_population(OPL))
    assert out.population.iloc[0] == 5258
    assert pd.isna(out.population.iloc[1])


def test_duplicate_codes_are_rejected():
    twice = pd.DataFrame({'code': ['0815', '0815'], 'population': [1, 2]})
    with pytest.raises(ValueError):
        match_osm_population(pd.DataFrame({'CC_2': ['0815']}), twice)


def test_names_come_from_osm_by_code_and_the_gadm_name_is_kept():
    gadm = pd.DataFrame({'GID_2': ['PRT.1_1', 'PRT.2_1'], 'CC_2': ['0815', 'NA']})
    summary = pd.DataFrame({'GADM ID': ['PRT.1_1', 'PRT.2_1'], 'Municipality': ['ViladoBispo', 'SemCodigo']})
    out = apply_osm_names(summary, gadm, parse_opl_population(OPL), gid_col='GID_2')
    assert out['Municipality'].tolist() == ['Vila do Bispo', 'SemCodigo']
    assert out['Municipality (GADM name)'].tolist() == ['ViladoBispo', 'SemCodigo']
    assert out['Name source'].tolist() == ['osm', 'gadm']
    assert out['INE code'].iloc[0] == '0815' and pd.isna(out['INE code'].iloc[1])
    assert summary['Municipality'].iloc[0] == 'ViladoBispo'
    assert [slugify_column(c) for c in ['INE code', 'Municipality (GADM name)', 'Name source']] == [
        'ine_code', 'municipality_gadm_name', 'name_source']
