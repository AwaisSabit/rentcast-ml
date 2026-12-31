# Data dictionary

One row is one rental property. The bundled rows are synthetic (seeded
simulation, not real listings); a real dataset must use the same columns.

| Column | Type | Meaning |
| --- | --- | --- |
| `city` | category | Lahore, Karachi, Islamabad, Rawalpindi, Faisalabad, Multan, Peshawar, or Quetta |
| `area_tier` | category | Generic area quality: `premium`, `established`, or `developing` |
| `property_type` | category | `apartment`, `house`, `portion`, or `studio` |
| `furnishing` | category | `unfurnished`, `semi-furnished`, or `furnished` |
| `bedrooms` | integer 0-10 | Bedrooms; studios use 0 |
| `bathrooms` | integer 1-10 | Bathrooms |
| `area_sqft` | number 150-20000 | Covered area in square feet |
| `floor` | integer 0-40 | Floor number; 0 is ground floor |
| `age_years` | number 0-80 | Building age in years |
| `parking_spaces` | integer 0-6 | Dedicated parking spaces |
| `has_lift` | 0/1 | Lift available |
| `has_generator_backup` | 0/1 | Generator or UPS backup available |
| `distance_to_centre_km` | number 0-60 | Distance to the city centre in kilometres |
| `school_score` | number 0-10 | Nearby schools quality score |
| `market_score` | number 0-10 | Nearby markets and transport score |
| `monthly_rent_pkr` | number | Target: monthly rent in PKR (training rows only) |

Derived features added by `rentcast.features.add_features`:
`sqft_per_bedroom`, `bathrooms_per_bedroom`, `total_rooms`,
`is_ground_floor`, `amenity_count`, and `location_score`. They are computed
identically for training and prediction and are never required in input CSVs.
