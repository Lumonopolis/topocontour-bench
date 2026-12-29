"""Curated unnamed backcountry USGS quads across 14 US states (zero marquee summits)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HistoricalQuad:
    quad_id: str
    state: str
    s3_key: str
    terrain_tags: tuple[str, ...]
    fallback_ci_ft: float = 40.0


@dataclass(frozen=True)
class ModernSite:
    site_id: str
    state: str
    lat: float
    lon: float
    half_m: float
    contour_interval_ft: float
    terrain_tags: tuple[str, ...]


# Verified live on s3://prd-tnm/StagedProducts/Maps/HistoricalTopo/GeoTIFF/
HISTORICAL_QUADS: tuple[HistoricalQuad, ...] = (
    HistoricalQuad("hist_az_agua_caliente", "AZ", "StagedProducts/Maps/HistoricalTopo/GeoTIFF/AZ/AZ_Agua Caliente Hill_310228_1996_24000_geo.tif", ("ridge", "valley", "desert_slope"), 40.0),
    HistoricalQuad("hist_ca_ackerson_mtn", "CA", "StagedProducts/Maps/HistoricalTopo/GeoTIFF/CA/CA_Ackerson Mountain_100350_2001_24000_geo.tif", ("ridge", "valley", "mountain"), 40.0),
    HistoricalQuad("hist_co_almont", "CO", "StagedProducts/Maps/HistoricalTopo/GeoTIFF/CO/CO_Almont_232084_2001_24000_geo.tif", ("ridge", "valley", "mountain"), 40.0),
    HistoricalQuad("hist_co_alma", "CO", "StagedProducts/Maps/HistoricalTopo/GeoTIFF/CO/CO_Alma_232080_1994_24000_geo.tif", ("peak", "saddle", "alpine"), 40.0),
    HistoricalQuad("hist_id_advent_gulch", "ID", "StagedProducts/Maps/HistoricalTopo/GeoTIFF/ID/ID_Advent Gulch_235032_2004_24000_geo.tif", ("valley", "ridge", "canyon"), 40.0),
    HistoricalQuad("hist_ky_park_city", "KY", "StagedProducts/Maps/HistoricalTopo/GeoTIFF/KY/KY_Park City_709508_1973_24000_geo.tif", ("karst", "depression", "hachures"), 10.0),
    HistoricalQuad("hist_ky_rhoda", "KY", "StagedProducts/Maps/HistoricalTopo/GeoTIFF/KY/KY_Rhoda_709610_1965_24000_geo.tif", ("karst", "depression", "hachures"), 20.0),
    HistoricalQuad("hist_ky_smiths_grove", "KY", "StagedProducts/Maps/HistoricalTopo/GeoTIFF/KY/KY_Smiths Grove_709776_1966_24000_geo.tif", ("karst", "depression", "hachures"), 10.0),
    HistoricalQuad("hist_me_allagash_lake", "ME", "StagedProducts/Maps/HistoricalTopo/GeoTIFF/ME/ME_Allagash Lake_104865_1989_24000_geo.tif", ("hill", "valley", "glacial"), 20.0),
    HistoricalQuad("hist_mt_alberton", "MT", "StagedProducts/Maps/HistoricalTopo/GeoTIFF/MT/MT_Alberton_262089_1999_24000_geo.tif", ("ridge", "valley", "river"), 40.0),
    HistoricalQuad("hist_nh_andover", "NH", "StagedProducts/Maps/HistoricalTopo/GeoTIFF/NH/NH_Andover_329466_1998_24000_geo.tif", ("hill", "saddle", "valley"), 20.0),
    HistoricalQuad("hist_or_agness", "OR", "StagedProducts/Maps/HistoricalTopo/GeoTIFF/OR/OR_Agness_278795_1998_24000_geo.tif", ("canyon", "ridge", "river"), 40.0),
    HistoricalQuad("hist_ut_abajo_peak", "UT", "StagedProducts/Maps/HistoricalTopo/GeoTIFF/UT/UT_Abajo Peak_247861_2001_24000_geo.tif", ("peak", "saddle", "ridge"), 40.0),
    HistoricalQuad("hist_wa_abercrombie", "WA", "StagedProducts/Maps/HistoricalTopo/GeoTIFF/WA/WA_Abercrombie Mtn_239721_1992_24000_geo.tif", ("peak", "saddle", "valley"), 40.0),
    HistoricalQuad("hist_wy_angle_mtn", "WY", "StagedProducts/Maps/HistoricalTopo/GeoTIFF/WY/WY_Angle Mountain_338260_1996_24000_geo.tif", ("peak", "saddle", "alpine"), 40.0),
)


# Backcountry unnamed terrain crops across 12 US states (zero marquee National Park summits).
# half_m=1150.0 m (~2.25 m/px) with USGS National Map ShadedRelief + Hydro + Contours (dpi=144).
MODERN_SITES: tuple[ModernSite, ...] = (
    ModernSite("mod_co_gunnison_nf", "CO", 38.7120, -106.7420, 1150.0, 40.0, ("ridge", "saddle", "valley")),
    ModernSite("mod_id_salmon_nf", "ID", 45.2840, -114.2150, 1150.0, 40.0, ("canyon", "ridge", "valley")),
    ModernSite("mod_mt_lolo_nf", "MT", 47.0420, -114.5120, 1150.0, 40.0, ("peak", "saddle", "ridge")),
    ModernSite("mod_wy_shoshone_nf", "WY", 43.7820, -109.6850, 1150.0, 40.0, ("alpine", "saddle", "valley")),
    ModernSite("mod_ut_manti_lasal", "UT", 37.8120, -109.4620, 1150.0, 40.0, ("peak", "ridge", "valley")),
    ModernSite("mod_or_siskiyou_nf", "OR", 42.5820, -124.0250, 1150.0, 40.0, ("canyon", "valley", "ridge")),
    ModernSite("mod_wa_colville_nf", "WA", 48.9020, -117.4620, 1150.0, 40.0, ("peak", "saddle", "ridge")),
    ModernSite("mod_ca_stanislaus_nf", "CA", 37.8650, -119.8620, 1150.0, 40.0, ("ridge", "valley", "slope")),
    ModernSite("mod_az_tonto_nf", "AZ", 33.7820, -111.5120, 1150.0, 40.0, ("mesa", "canyon", "ridge")),
    ModernSite("mod_va_gw_nf", "VA", 38.4320, -79.2250, 1150.0, 40.0, ("ridge", "valley", "stream")),
    ModernSite("mod_nc_pisgah_nf", "NC", 35.3420, -82.8120, 1150.0, 40.0, ("ridge", "saddle", "valley")),
    ModernSite("mod_nh_sunapee_back", "NH", 43.4420, -71.8250, 1150.0, 20.0, ("hill", "saddle", "valley")),
    ModernSite("mod_me_katahdin_west", "ME", 46.2850, -69.2150, 1150.0, 20.0, ("hill", "valley", "slope")),
    ModernSite("mod_wv_monongahela", "WV", 38.7420, -79.5620, 1150.0, 40.0, ("ridge", "valley", "stream")),
)
