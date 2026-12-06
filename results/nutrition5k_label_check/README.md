# Nutrition5k label check (Dec 4)

Checked all 4,768 dishes in our copy of the labels (`dish_nutrition_values.csv`, `dish_ingredients.csv`
with 27,225 ingredient rows, `ingredients_metadata.csv` with 555 ingredients). Dish totals equal the sum of their
ingredients exactly.

1. **12 dishes have physically impossible labels** (`impossible_labels_12_dishes.csv`): e.g. 9,486 kcal in 159 g,
   2,401 kcal in 133 g, and four "dishes" weighing 7,974-7,975 g (scale glitches). Rule used: mass > 2,000 g, or more than
   9.1 kcal per gram, or fat + carbs + protein heavier than the dish. The angled-photo notebook drops them (and empty
   plates: mass < 5 g or 0 kcal).
   Only one of them (dish_1560974769, 3,943 kcal / 3,051 g) was in the v2 portion notebook's data, in its *train* split.
   Re-checked: the v2 *test* numbers are unchanged.
2. **Dishes were scanned in bursts**: 80% of dishes were scanned less than 2 minutes after the previous
   one (median gap 44 s), and many are near-copies (same plate built up one ingredient at a time). A random
   split would leak near-copies into the test set. Use the official split (v2 does), and hold out whole recording
   sessions for validation (the angled notebook does: new session after a 5-minute gap).
