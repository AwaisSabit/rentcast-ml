# Examples

`single_property.json` shows the exact fields one property needs. The same
values through the command line, after training:

```bash
rentcast predict --city Lahore --area-tier established \
  --property-type apartment --furnishing semi-furnished \
  --bedrooms 3 --bathrooms 2 --area-sqft 1450 --floor 4 --age-years 6 \
  --parking-spaces 1 --has-lift 1 --has-generator-backup 1 \
  --distance-to-centre-km 6.5 --school-score 7.5 --market-score 7.0
```

`batch_properties.csv` holds six generic properties across six cities:

```bash
rentcast batch --input examples/batch_properties.csv \
  --output outputs/batch_predictions.csv
```

Both examples are invented illustrations, not real listings.
