"""
Unit tests for the pure-computation parts of cycling_analysis/country.py - no
GIS/network I/O (the country-level GIS pipeline itself is validated manually
against real data, not unit-tested - see CLAUDE.md's Known gaps).
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from cycling_analysis.area_classification import CATEGORIES
from cycling_analysis.country import (DEDICATED_PATH_CATEGORIES, EXTENDED_PATH_CATEGORIES, population_size_bucket, round_output_numbers,
                                      save_table_png, slugify_column)


def test_slugify_column_basic_words():
    assert slugify_column('Region') == 'region'
    assert slugify_column('Municipality') == 'municipality'
    assert slugify_column('Extended Cycling Path km') == 'extended_cycling_path_km'


def test_slugify_column_strips_units_and_symbols():
    assert slugify_column('Municipality area (km²)') == 'municipality_area_km2'
    assert slugify_column('PM2.5 median annual (µg/m³)') == 'pm2_5_median_annual_ug_m3'
    assert slugify_column('Bike shops / rental / repair stations') == 'bike_shops_rental_repair_stations'


def test_slugify_column_leading_digit_gets_prefixed():
    # SQL generally rejects identifiers starting with a digit.
    assert slugify_column('2-1 road') == '_2_1_road'


def test_slugify_column_is_idempotent():
    once = slugify_column('Days failing Spain/EU PM2.5 limit')
    assert slugify_column(once) == once


def test_extended_path_categories_leave_out_only_mixed_traffic():
    assert EXTENDED_PATH_CATEGORIES == [c for c in CATEGORIES if c != 'Mixed traffic road']


def test_dedicated_path_categories_are_the_five_requested_and_real_categories():
    assert DEDICATED_PATH_CATEGORIES == ['Greenway', 'Two-way side bike lane', 'One-way side bike lane',
                                         'Bike lane on sidewalk', 'Bus-bike lane']
    assert set(DEDICATED_PATH_CATEGORIES) <= set(CATEGORIES)


def test_dedicated_cycling_path_column_slug():
    assert slugify_column('Dedicated Cycling Path km') == 'dedicated_cycling_path_km'


def test_population_size_bucket_edges_are_upper_inclusive():
    pop = pd.Series([0, 1, 500, 501, 2000, 2001, 10000, 10001, 50000, 50001, 200000, 200001, 1_000_000, 1_000_001, 3_500_000])

    assert population_size_bucket(pop).tolist() == [
        '0', '1-500', '1-500', '501-2000', '501-2000', '2001-10000', '2001-10000', '10001-50000', '10001-50000',
        '50001-200000', '50001-200000', '200001-1M', '200001-1M', '1000001+', '1000001+']


def test_population_size_bucket_blank_is_no_data_not_empty():
    out = population_size_bucket(pd.Series([np.nan, None, 0.0, -5.0]))

    assert out.tolist() == ['No data', 'No data', '0', 'No data']


def test_population_size_bucket_rounds_fractional_worldpop_counts_first():
    out = population_size_bucket(pd.Series([0.4, 0.6, 500.4, 500.6, 1_000_000.4]))

    assert out.tolist() == ['0', '1-500', '1-500', '501-2000', '200001-1M']


def test_population_size_bucket_keeps_the_index_and_does_not_mutate_input():
    pop = pd.Series([10.0, 600.0], index=[7, 9])
    before = pop.copy()

    out = population_size_bucket(pop)

    assert out.index.tolist() == [7, 9]
    pd.testing.assert_series_equal(pop, before)


def test_population_size_bucket_column_slug():
    assert slugify_column('Population size bucket') == 'population_size_bucket'


def _frame():
    return pd.DataFrame({
        'Region': ['R', 'R'], 'Municipality': ['A', 'B'],
        'Municipality area (km²)': [80.12000000000001, 152.789], 'Population': [152150.0, np.nan],
        'Population density (per km²)': [1899.034, np.nan], 'Greenway': [43.449999999999996, 0.0],
        'Days failing WHO NO2 guideline': [195.0, np.nan], 'Extended Cycling Path km': [600.8, 1.2]})


def test_round_output_numbers_makes_people_and_days_whole_and_rounds_km_noise():
    out = round_output_numbers(_frame())

    assert out['Population'].tolist()[0] == 152150 and pd.isna(out['Population'].iloc[1])
    assert str(out['Population'].dtype) == 'Int64' and str(out['Days failing WHO NO2 guideline'].dtype) == 'Int64'
    assert out['Greenway'].tolist() == [43.45, 0.0]
    assert out['Municipality area (km²)'].tolist() == [80.12, 152.79]
    assert out['Population density (per km²)'].iloc[0] == 1899.03
    assert out['Extended Cycling Path km'].tolist() == [600.8, 1.2]       # left as computed (1 decimal)


def test_round_output_numbers_rounds_fractional_worldpop_people_and_does_not_mutate():
    df = pd.DataFrame({'Population': [1075.827148, 54928.5]})
    before = df.copy()

    out = round_output_numbers(df)

    assert out['Population'].tolist() == [1076, 54928]                    # banker's rounding on .5, whole people either way
    pd.testing.assert_frame_equal(df, before)


def test_csv_shows_whole_people_without_a_trailing_dot_zero(tmp_path):
    out = round_output_numbers(_frame())
    path = tmp_path / 'x.csv'

    out.to_csv(path, index=False)

    lines = path.read_text().splitlines()
    assert ',152150,' in lines[1] and '152150.0' not in lines[1]
    assert lines[2].split(',')[3] == ''                                    # blank population stays blank


def test_save_table_png_handles_nullable_ints_without_error(tmp_path):
    save_table_png(round_output_numbers(_frame()), tmp_path / 't.png')

    assert (tmp_path / 't.png').stat().st_size > 0
