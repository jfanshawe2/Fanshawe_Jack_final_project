# How far can a small drone see in bad weather? (research for the preview experiment)

Gathered by a research agent on 2026-12-08 for the "how far ahead" experiment. Tags: **[S]** sourced, **[C]**
calculated from sourced formulas, **[E]** estimate or extrapolation. Sources are at the end.

## Headline

On a small drone at 1–2.5 m/s, weather almost never limits how far ahead it can see. The limits come from the
sensor: stereo depth geometry, field of view, texture, light and latency. Visibility only falls below about 10–20 m
in extreme fog or smoke. Passive cameras lose all range at night without onboard light. So weather should mostly
add **noise, dropouts and latency**, not just cut the range.

## Visibility

- **Koschmieder relation.** V = 3.912/σ at a 2% contrast threshold. WMO meteorological optical range (MOR) uses
  5%, giving V ≈ 3.0/σ, and V(2%) = 1.31·V(5%) [S: WMO CIMO, ITU-R P.1814].
- **Fog vs mist.** Fog is visibility below 1 km; mist is 1 km or more. The UK Met Office calls "fog" below 180 m.
  Dense fog below 50 m happens up to about 15 times a year in foggy regions [S: WMO, Met Office, Bijelic].
- **Rain as equivalent MOR** [C, from ITU]: 1 mm/h ≈ 10 km, 10 mm/h ≈ 2.3 km, 50 mm/h ≈ 0.8 km.
- **Heavy snow:** visibility ≤ 400 m [S].
- **Why the air barely matters at drone range** [C]. Object contrast at distance d is about e^(−3d/V). At 8 m:
  0.98 at V = 1 km, 0.62 at V = 50 m. The loss only becomes large once V gets down to about 3d.

## Sensors

- **Stereo depth error:** σ_z = z²·σ_d/(f·b) [S: Intel]. For a RealSense D435 (b = 50 mm, f ≈ 337 px), σ_d = 0.1 px
  gives σ_z ≈ 2.4 cm at 2 m and 59 cm at 10 m [C].
- **Sensing range in the wild:** Loquercio et al. (2021) define it as the distance where triangulation error stays
  below 20%. Their rig gives **6 m** [S], which implies σ_d ≈ 1 px [C].
- **DJI Mavic 3 forward vision:** 0.5–20 m measurement range [S].
- **Low light and rain (manufacturers):**
  - DJI vision is unreliable below 10–15 lux [S].
  - Skydio X10 disables obstacle avoidance in Low Light mode; NightSense adds onboard light, capped at 8 m/s [S].
  - Skydio tells users to turn off obstacle avoidance in precipitation [S].
- **Lidar in fog:** maximum range falls well below 25 m when visibility is under 40 m (Bijelic). 905 nm units lost
  about 50% of detection performance in chamber fog (Kutila) [S].
- **Radar (77 GHz):** almost unaffected by fog and rain at tens of metres, but has coarse angular resolution [S].
- **Thermal (LWIR):** still detected targets down to 13 m MOR [S].
- **Event cameras:** about 140 dB dynamic range; 3.5 ms total avoidance latency (Falanga 2020) [S].

## Seeing gusts ahead

- **Airliners:** Doppler lidar looks 60–300 m ahead, about 0.35–1.7 s of preview [S/C: Fezans 2019].
- **Quadrotors:** no flight-proven onboard wind lidar was found. A ground-based lidar with a simulated **1 s
  preview** gave about 80% better position holding (Mendez 2023) [S].
- For a slow drone, gust preview time is distance ÷ wind speed. About 1 s is the ground-assisted state of the art;
  onboard-only sensing gives about 0 s [E].

## Latency, state of the art

- **Loquercio et al. 2021:** D435i at 30 Hz, sensor-to-plan 41.6 ms, plans 1 s ahead. Their task is nearly ours: a
  wall with a 0.8–1.0 m opening, offset up to ±5 m laterally, flown at 3–5 m/s [S].
- **Swift (drone racing):** total sensorimotor latency 40 ms, against about 220 ms for human pilots [S].

## Recommended simulation levels

Noise model: σ_z(z) = z²σ_d/(f·b), with f = 337 px and b = 0.05 m. Base latency 40 ms at 30 Hz.

| Level | Range cap | σ_d | Dropout | Latency | How well supported |
|---|---|---|---|---|---|
| Clear | 8 m | 0.1 px | 0% | 40 ms | well supported |
| Haze | 8 m | 0.15 px | 0% | 40 ms | supported (air loss negligible) |
| Rain | 6 m | 0.3 px | 10% | 50 ms | extrapolated (water on the lens) |
| Fog (200 m) | 6 m | 0.3 px | 5% | 40 ms | mostly by calculation |
| Dense fog (50 m) | 4 m | 0.5 px | 15% | 50 ms | partly supported |
| Smoke / extreme fog (15 m) | 2.5 m | 1.0 px | 30% | 60 ms | extrapolated |
| Night, onboard light | 3 m | 1.0 px | 20% | 70 ms | extrapolated |
| Night, unlit | 0 m | – | – | – | supported (vision is switched off) |

## What this means for the experiment

- **The interesting regime is roughly 0–1 s of preview.** At 2.5 m/s, braking plus 0.1 s of latency takes under
  0.4 s of travel. Sample densely there and sparsely above.
- **Weather should change noise, dropout and latency, not only range.**
- **A plain wall has no texture, so real stereo leaves holes in its depth.** That may matter more than the weather.
- **Field of view:** at about 90° wide, the edges of the opening drop out of view at close range.
- **Loquercio's narrow-gap task is a published benchmark almost identical to our course.**
- **Keep gust preview as a separate axis.** It is only realistic with a ground lidar.

## Sources

- WMO CIMO Guide: https://old.wmo.int/extranet/pages/prog/www/IMOP/publications/CIMO-Guide/Prelim_2018_ed/8_I_9_en_MR_tc.pdf
- AMS glossary: https://glossary.ametsoc.org/wiki/Meteorological_range
- ITU-R P.1814-1: https://www.itu.int/dms_pubrec/itu-r/rec/p/R-REC-P.1814-1-202509-I!!PDF-E.pdf
- WMO Cloud Atlas: https://cloudatlas.wmo.int/en/fog-compared-with-mist.html
- Met Office: https://www.metoffice.gov.uk/blog/2025/whats-the-difference-between-mist-fog-and-haze
- FMH-1 Ch. 8: https://webarchive.library.unt.edu/eot2008/20090115024600/http:/www.ofcm.gov/fmh-1/pdf/H-CH8.pdf
- Rasmussen et al. 1999: https://impacts.ucar.edu/en/publications/the-estimation-of-snowfall-rate-using-visibility/
- Bijelic et al. CVPR 2020: https://openaccess.thecvf.com/content_CVPR_2020/papers/Bijelic_Seeing_Through_Fog_Without_Seeing_Fog_Deep_Multimodal_Sensor_Fusion_CVPR_2020_paper.pdf
- Bijelic et al. lidar benchmark: https://arxiv.org/abs/1912.03251
- Kutila et al. 2018: https://cris.vtt.fi/en/publications/automotive-lidar-performance-verification-in-fog-and-rain/
- Rasshofer et al. 2011: https://ars.copernicus.org/articles/9/49/2011/
- Adverse-weather survey: https://arxiv.org/pdf/2112.08936
- Radar rain attenuation: https://iris.polito.it/retrieve/handle/11583/2700879/186379/ETASR_Published_02_2018.pdf
- LWIR in extreme fog: https://pmc.ncbi.nlm.nih.gov/articles/PMC9699133/
- FLIR: https://www.flir.com/discover/rd-science/can-thermal-imaging-see-through-fog-and-rain/
- Intel D4xx tuning guide: https://forums.intel.com/cipcp26785/attachments/cipcp26785/feeditem_no_topic/6364/1/BKMs_Tuning_RealSense_D4xx_Cam.pdf
- Loquercio et al. 2021: https://rpg.ifi.uzh.ch/docs/Loquercio21_Science.pdf
- Kaufmann et al. 2023 (Swift): https://pmc.ncbi.nlm.nih.gov/articles/10468397
- Falanga et al. 2020: https://www.zora.uzh.ch/entities/publication/a37f45b7-b5cc-45ea-b2c3-6c3191fb4928
- Falanga et al., "How Fast Is Too Fast?": https://infoscience.epfl.ch/record/265878
- Gallego et al. event-camera survey: https://arxiv.org/abs/1904.08405
- DJI Mavic 3: https://www.dji.com/au/mavic-3/downloads
- DJI Mini 2 manual: https://www.manualslib.com/manual/2114216/Dji-Mini-2.html?page=18
- Skydio X2 datasheet: https://pages.skydio.com/rs/784-TUF-591/images/skydio-x2e-datasheet.pdf
- Skydio X10 at night: https://support.skydio.com/hc/en-us/articles/21479288051867-How-to-fly-Skydio-X10-at-night
- Skydio NightSense: https://www.skydio.com/blog/unlocking-the-night-skydio-x10-s-nightsense-technology
- Fezans et al. 2019: https://elib.dlr.de/129098/1/2018_CEAS_AeroJour_PrePrint.pdf
- DLR 2005: https://www.fzt.haw-hamburg.de/pers/Scholz/dglr/dlrk2006/pdf/jt2005-067.pdf
- Mendez et al. 2023: https://mdpi.com/1424-8220/23/7/3711

The URLs have not been individually re-checked; check any you cite in the report.
