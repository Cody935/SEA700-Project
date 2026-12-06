# Shared by the calibration notebook and the app: FoodSeg103 class -> food group, and mask -> per-class pixel areas.
import numpy as np

GROUPS = {
    'leafy greens': ['lettuce', 'salad', 'cabbage', 'rape', 'cilantro mint', 'spring onion', 'kelp', 'seaweed',
                     'bean sprouts'],
    'vegetables': ['tomato', 'cucumber', 'carrot', 'broccoli', 'cauliflower', 'pepper', 'onion', 'eggplant',
                   'pumpkin', 'white radish', 'asparagus', 'celery stick', 'okra', 'snow peas', 'green beans',
                   'French beans', 'bamboo shoots', 'garlic', 'ginger', 'corn', 'king oyster mushroom', 'shiitake',
                   'enoki mushroom', 'oyster mushroom', 'white button mushroom', 'olives'],
    'potato': ['potato', 'french fries'],
    'fruit': ['apple', 'date', 'apricot', 'avocado', 'banana', 'strawberry', 'cherry', 'blueberry', 'raspberry',
              'mango', 'peach', 'lemon', 'pear', 'fig', 'pineapple', 'grape', 'kiwi', 'melon', 'orange',
              'watermelon', 'dried cranberries'],
    'rice, noodles, pasta': ['rice', 'noodles', 'pasta'],
    'bread and baked': ['bread', 'hamburg', 'pizza', 'pie', 'hanamaki baozi', 'wonton dumplings', 'biscuit',
                        'egg tart', 'cake'],
    'meat': ['steak', 'pork', 'chicken duck', 'sausage', 'fried meat', 'lamb'],
    'fish and seafood': ['fish', 'crab', 'shellfish', 'shrimp'],
    'egg and tofu': ['egg', 'tofu'],
    'beans and nuts': ['red beans', 'soy', 'almond', 'cashew', 'walnut', 'peanut'],
    'sauce, soup, drinks': ['sauce', 'soup', 'wine', 'milkshake', 'coffee', 'juice', 'milk', 'tea'],
    'sweets and dairy': ['candy', 'chocolate', 'popcorn', 'pudding', 'ice cream', 'cheese butter'],
    'other': ['other ingredients'],
}
CLASS_TO_GROUP = {c: g for g, cs in GROUPS.items() for c in cs}

# Rough starting values (grams per cm2 of top-view coverage, kcal per gram), used only until the
# Nutrition5k calibration replaces them. They are guesses, labelled as such in the app.
PRIOR = {
    'leafy greens': (0.4, 0.2), 'vegetables': (0.9, 0.3), 'potato': (1.2, 1.3), 'fruit': (1.0, 0.6),
    'rice, noodles, pasta': (1.6, 1.4), 'bread and baked': (1.0, 2.8), 'meat': (1.4, 2.2),
    'fish and seafood': (1.2, 1.5), 'egg and tofu': (1.0, 1.3), 'beans and nuts': (1.0, 3.0),
    'sauce, soup, drinks': (0.6, 0.8), 'sweets and dairy': (1.0, 3.5), 'other': (1.0, 1.5),
}


def class_pixel_areas(result, names):
    """Ultralytics segmentation result -> ({class name: pixel count}, owner map HxW of detection index or -1).
    Where masks overlap, the pixel goes to the more confident detection, so no area is counted twice."""
    if result.masks is None or result.boxes is None or len(result.boxes) == 0:
        return {}, None
    masks = result.masks.data.cpu().numpy() > 0.5
    conf = result.boxes.conf.cpu().numpy()
    cls = result.boxes.cls.cpu().numpy().astype(int)
    owner = np.full(masks.shape[1:], -1, dtype=np.int32)
    for i in np.argsort(conf):                    # ascending: the most confident detection is written last
        owner[masks[i]] = i
    areas = {}
    for i, c in enumerate(cls):
        n = int((owner == i).sum())
        if n:
            name = names[c].strip()               # some FoodSeg103 label files carry stray spaces (' cabbage')
            areas[name] = areas.get(name, 0) + n
    return areas, owner
