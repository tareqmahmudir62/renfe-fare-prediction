# Data

The dataset is not included in this repository: the file is about 750 MB, above GitHub's
100 MB file limit, and it is published under its own licence.

## Download

1. Open the Zenodo record: https://doi.org/10.5281/zenodo.18466145
2. Download `renfe.csv` (it may come zipped; unzip it).
3. Put it here as `data/renfe.csv`.

## Check that you have the right file

| Property | Expected |
|---|---|
| Rows | 7,671,354 |
| Columns | 9: `insert_date`, `origin`, `destination`, `start_date`, `end_date`, `train_type`, `price`, `train_class`, `fare` |
| Routes | 8, all to or from Madrid (Barcelona, Sevilla, Valencia, Ponferrada) |
| Departures | 12 April – 20 October 2019 |
| Searches (`insert_date`) | 11 April – 22 August 2019 |

The Zenodo description mentions 2.4 million rows, Madrid–Barcelona only and a full year; the
file itself holds the numbers above. The notebook checks this in its first section.

## Licence and credit

- Xing, Z., Xing, C., Pan, M. & Gou, X. (2026). *Spanish High-Speed Rail (Renfe) Pricing Data*.
  Zenodo. doi:10.5281/zenodo.18466145. CC BY 4.0.
- Originally released on Kaggle as *Spanish High Speed Rail System Ticket Pricing*, compiled by
  Pedro Muñoz and David Cañones under GPL-2.
