# Hybrid V2 Edge-AI Sensor Fusion System

## 1. Problem Statement

The system addresses reliable aggregation of environmental sensor measurements
under noisy, missing, faulty, drifting, and communication-degraded conditions.

The objective is to obtain a reliable timestamp-level estimate of the true
environmental value from multiple sensor observations.

---

## 2. Input Data

The system uses five environmental features:

- temperature_c
- dew_point_c
- relative_humidity
- wind_speed_kmh
- sea_level_pressure_hpa

Five sensors provide observations for the same timestamps.

The reference dataset contains 100,714 timestamps.

The sensor dataset contains 503,570 records corresponding to five sensors.

---

## 3. Sensor Reliability

A fixed reliability score is calculated for each sensor/feature combination.

The reliability score represents how trustworthy an observation is relative
to the reference behaviour.

Reliability values are constrained to the range:

0 to 1

Higher reliability means greater confidence in the sensor observation.

---

## 4. Robust Median Aggregation

For every timestamp and environmental feature, the median of the available
sensor observations is calculated.

Median aggregation provides robustness against isolated extreme sensor
values and outliers.

The resulting timestamp-level dataset contains:

100,714 timestamps

and six columns:

- timestamp
- temperature_c
- dew_point_c
- relative_humidity
- wind_speed_kmh
- sea_level_pressure_hpa

---

## 5. Adaptive Resilient Weighting

The system detects observable sensor deviations and adjusts sensor
contributions accordingly.

Sensors showing stronger deviations receive reduced influence, while
more reliable observations retain greater influence.

The adaptive weights are constrained between:

0.2 and 1.0

when adaptive weighting is applied.

This allows the system to remain resilient while preventing a sensor from
being completely trusted or completely discarded based only on a temporary
deviation.

---

## 6. Hybrid V2 Weighting

Hybrid V2 combines multiple sources of information:

1. Fixed sensor reliability
2. Robust deviation information
3. Adaptive sensor confidence
4. Sensor observation availability

The resulting feature-specific weights are normalized before aggregation.

The final Hybrid V2 weights are constrained to:

0 to 1

Zero-weight observations are tracked explicitly.

---

## 7. Timestamp-Level Aggregation

For every timestamp and feature, Hybrid V2 calculates a weighted estimate
using the available sensor observations.

The aggregation produces one final value for each environmental feature
at each timestamp.

This creates a single reliable environmental estimate from the distributed
sensor observations.

---

## 8. Baseline Methods

Hybrid V2 is compared against four baseline aggregation methods:

### Simple Mean

All available sensor observations receive equal contribution.

### Median

The median observation is selected to provide robust aggregation.

### Fixed Reliability

Sensor observations are weighted using fixed reliability values.

### Adaptive Resilient

Sensor observations are weighted using dynamically calculated adaptive
reliability.

---

## 9. Evaluation Metrics

The methods are evaluated using:

### Mean Absolute Error (MAE)

Measures the average absolute difference between the estimated value and
the reference value.

Lower MAE is better.

### Root Mean Squared Error (RMSE)

Measures the square-root of the average squared prediction error.

Lower RMSE is better.

### R²

Measures how closely the estimated values explain the variation in the
reference values.

Higher R² is better.

---

## 10. Fault Conditions

The system is evaluated under the following conditions:

- no_transient_fault
- fault_injected
- communication_gap
- isolated_missing
- cross_sensor_anomaly
- gradual_drift_present

These conditions represent different types of sensor and communication
problems.

---

## 11. Overall Hybrid V2 Results

Hybrid V2 achieved:

- Mean MAE: 0.185325
- Mean RMSE: 0.238880
- Mean R²: 0.999345

Hybrid V2 ranked first among all evaluated methods.

---

## 12. Improvement Over Baselines

Compared with median:

- MAE improvement: 7.30%
- RMSE improvement: 8.57%

Compared with fixed reliability:

- MAE improvement: 19.58%
- RMSE improvement: 15.80%

Compared with adaptive resilient:

- MAE improvement: 51.91%
- RMSE improvement: 48.02%

Compared with simple mean:

- MAE improvement: 52.22%
- RMSE improvement: 49.11%

---

## 13. Fault-Condition Performance

Hybrid V2 achieved its best performance under:

no_transient_fault

with:

- MAE: 0.184916
- RMSE: 0.238317
- R²: 0.999349

Its most challenging condition was:

communication_gap

with:

- MAE: 0.218301
- RMSE: 0.278167
- R²: 0.999100

Despite degradation under communication gaps, Hybrid V2 maintained
very high agreement with the reference values.

---

## 14. Feature-Wise Performance

Hybrid V2 performance was evaluated independently for each environmental
feature.

### temperature_c

- MAE: 0.086810
- RMSE: 0.111767
- R²: 0.999819

### dew_point_c

- MAE: 0.087123
- RMSE: 0.111714
- R²: 0.999702

### relative_humidity

- MAE: 0.425116
- RMSE: 0.548692
- R²: 0.999344

### wind_speed_kmh

- MAE: 0.162773
- RMSE: 0.211170
- R²: 0.998647

### sea_level_pressure_hpa

- MAE: 0.164803
- RMSE: 0.211060
- R²: 0.999215

---

## 15. Overall Ranking

The final ranking is:

1. Hybrid V2
2. Median
3. Fixed Reliability
4. Adaptive Resilient
5. Simple Mean

Hybrid V2 ranks first according to MAE, RMSE, and R².

---

## 16. Final Conclusion

The experimental results demonstrate that Hybrid V2 provides the strongest
overall aggregation performance among the evaluated methods.

The combination of robust aggregation, sensor reliability, adaptive
weighting, and fault-aware behaviour allows Hybrid V2 to maintain low
prediction error across multiple sensor failure conditions.

The results particularly demonstrate its advantage over simple averaging
and purely adaptive weighting approaches.

Hybrid V2 therefore provides a robust approach for reliable multi-sensor
aggregation in an Edge-AI environmental sensing system.