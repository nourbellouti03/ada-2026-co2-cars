# Methodology note: approximate NEDC-WLTP decomposition

## Sources and scope
Weights come from the final-status French EEA files for 2015, 2016 and 2024.
2024 emissions are observed WLTP values. The local Eurostat workbook is a
secondary check on market shares; its weights do not replace the EEA weights.
No data were downloaded.

## Formulas and scenarios
Following TNO 2021 R11642, Appendix B, the petrol estimate is
NEDC + 15.8 + 0.0064 x mass (kg), and the diesel estimate is
NEDC + 1.20 + 0.0176 x mass (kg). The low scenario reduces the whole
correction by 20 %, the high scenario increases it by 20 %. These are
sensitivity assumptions, not confidence intervals.

HEVs and PHEVs use the proxy of their thermal fuel. LPG, E85 and natural gas
use the petrol proxy. HEV/PHEV groups are then pooled by thermal fuel to
compare years. Battery-electric and hydrogen cars keep their observed direct
NEDC emissions in 2015/2016; in 2024 their observed WLTP values are kept.
Missing values stay missing. Weighted measurement coverage is 100 % in all
nine harmonised categories.

## Weighting and Kitagawa
Means and shares are weighted by EEA registrations r. The nine categories
cover the final EEA denominators of 2,010,922 (2015), 2,167,061 (2016) and
1,820,622 (2024). The symmetric formula is:
mix = sum[(s2024 - sbase)(m2024 + mbase)/2];
within = sum[(m2024 - mbase)(s2024 + sbase)/2].
The sum equals the change in the weighted mean. Percentages express each
effect relative to the total change; they can exceed 100 % when one effect
offsets the other.

## Reclassification of full hybrids (2015/2016)
In the 2015 and 2016 EEA files only plug-in hybrids carry a hybrid fuel label.
Full (non plug-in) hybrids are recorded as petrol and therefore fall into
"Petrol - conventional", whereas in 2024 they are identified by fuel mode "H".
A heuristic flags them: petrol cars that are Toyota with a hybrid engine size
(1497, 1798, 2487, 2493 or 2494 cm3), any Lexus, or a commercial name
containing "HYBRID". Flagged cars are moved to "Petrol - hybrid (HEV/PHEV)".
The flagged registrations (37,652 in 2015, 47,202 in 2016) are close to
Eurostat's counts of petrol full hybrids (35,950 and 46,301); see
tno_hev_flagged_vs_eurostat.csv. The decomposition with this reclassification
is the corrected version used for the paper tables (paper_*_2015_2024.csv,
tno_hev_reclassified_*.csv); the decomposition with the raw EEA labels
(tno_kitagawa_*.csv) is the uncorrected version.

## Limitations
TNO estimates a relation for an average European fleet based on 2020 EEA
data. Transferring it to the 2015/2016 French fleet assumes that fleet and
technology differences do not change the corrections. No coefficient specific
to hybrids, LPG, E85 or natural gas is estimated. Pooling HEV/PHEV hides their
separate trends. The hybrid reclassification is a heuristic based on make,
name and engine size. The Eurostat check shows notable gaps for some
alternative fuels: it does not validate the EEA shares category by category.
2015/2016 results are estimates, not observed WLTP measurements.

Reference: TNO (2021), Trends in energy efficiency of conventional petrol and
diesel passenger cars, report 2021 R11642, Appendix B:
https://publications.tno.nl/publication/34638622/ICZ1Tq/TNO-2021-R11642.pdf
