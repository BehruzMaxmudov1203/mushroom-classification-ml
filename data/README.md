# Data: UCI Mushroom data set

`mushrooms.csv` is a CSV copy of the UCI Machine Learning Repository Mushroom
data set (8,124 rows, the `class` column and 22 nominal attributes). It is the
file `agaricus-lepiota.data` from the UCI archive
(<https://archive.ics.uci.edu/static/public/73/mushroom.zip>) with a header row
added; the 8,124 data rows are unchanged and in the original order (checked
against the archive in December 2026; the copy has no newline after the last
row). If `mushrooms.csv` is missing, `src/train.py` downloads the archive,
checks the SHA-256 of `agaricus-lepiota.data` and rebuilds the file.

The original notebook loads the same data from a third-party GitHub copy
(`alishermutalov/praktikum-datasets`); that copy is byte-identical to
`mushrooms.csv`.

According to the UCI description, the rows are hypothetical samples of 23
species of gilled mushrooms in the Agaricus and Lepiota family, based on The
Audubon Society Field Guide to North American Mushrooms (1981). Species of
unknown edibility were merged into the poisonous class.

- `class`: `e` = edible (4,208 rows), `p` = poisonous (3,916 rows)
- `veil-type` has a single value (`p`) and is dropped by the pipeline.
- `stalk-root` uses `?` for missing values (2,480 rows); the pipeline keeps
  `?` as its own category.

## Source and licence

Mushroom [Dataset]. (1981). UCI Machine Learning Repository.
https://doi.org/10.24432/C5959T

The UCI Machine Learning Repository distributes the data set under the
Creative Commons Attribution 4.0 International licence
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

## Codebook

Meanings of the codes that occur in `mushrooms.csv`, from the UCI attribute
documentation (`agaricus-lepiota.names`).

| Column | Codes |
| --- | --- |
| `cap-shape` | b = bell, c = conical, f = flat, k = knobbed, s = sunken, x = convex |
| `cap-surface` | f = fibrous, g = grooves, s = smooth, y = scaly |
| `cap-color` | b = buff, c = cinnamon, e = red, g = gray, n = brown, p = pink, r = green, u = purple, w = white, y = yellow |
| `bruises` | f = no, t = bruises |
| `odor` | a = almond, c = creosote, f = foul, l = anise, m = musty, n = none, p = pungent, s = spicy, y = fishy |
| `gill-attachment` | a = attached, f = free |
| `gill-spacing` | c = close, w = crowded |
| `gill-size` | b = broad, n = narrow |
| `gill-color` | b = buff, e = red, g = gray, h = chocolate, k = black, n = brown, o = orange, p = pink, r = green, u = purple, w = white, y = yellow |
| `stalk-shape` | e = enlarging, t = tapering |
| `stalk-root` | ? = missing, b = bulbous, c = club, e = equal, r = rooted |
| `stalk-surface-above-ring` | f = fibrous, k = silky, s = smooth, y = scaly |
| `stalk-surface-below-ring` | f = fibrous, k = silky, s = smooth, y = scaly |
| `stalk-color-above-ring` | b = buff, c = cinnamon, e = red, g = gray, n = brown, o = orange, p = pink, w = white, y = yellow |
| `stalk-color-below-ring` | b = buff, c = cinnamon, e = red, g = gray, n = brown, o = orange, p = pink, w = white, y = yellow |
| `veil-type` | p = partial |
| `veil-color` | n = brown, o = orange, w = white, y = yellow |
| `ring-number` | n = none, o = one, t = two |
| `ring-type` | e = evanescent, f = flaring, l = large, n = none, p = pendant |
| `spore-print-color` | b = buff, h = chocolate, k = black, n = brown, o = orange, r = green, u = purple, w = white, y = yellow |
| `population` | a = abundant, c = clustered, n = numerous, s = scattered, v = several, y = solitary |
| `habitat` | d = woods, g = grasses, l = leaves, m = meadows, p = paths, u = urban, w = waste |
