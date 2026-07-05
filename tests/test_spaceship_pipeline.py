import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from spaceship_pipeline import centroid_predict, prepare


class SpaceshipTests(unittest.TestCase):
    def test_pipeline_with_missing_and_categories(self):
        train = pd.DataFrame({"PassengerId": ["1", "2", "3", "4"], "Name": ["a", "b", "c", "d"], "Age": [10, 12, 60, None], "HomePlanet": ["A", "A", "B", "B"], "Transported": [False, False, True, True]})
        test = pd.DataFrame({"PassengerId": ["5", "6"], "Name": ["e", "f"], "Age": [11, 59], "HomePlanet": ["A", "B"]})
        x_train, x_test, ids = prepare(train, test)
        prediction = centroid_predict(x_train, train["Transported"].to_numpy(), x_test)
        self.assertTrue(np.array_equal(prediction, [False, True]))
        self.assertEqual(ids.tolist(), ["5", "6"])


if __name__ == "__main__":
    unittest.main()
