"""After training, evaluate the saved ANN through the live receiver's loader."""
import unittest

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from gestures import OUTPUT, dataset, holdout
from live import Recognizer


@unittest.skipUnless((OUTPUT / "ann.keras").exists(), "Train the bundled dataset first")
class SavedModelTest(unittest.TestCase):
    def test_saved_model_on_reference_recordings(self):
        reader = Recognizer(False)
        x, y, recordings = dataset()
        test = holdout(y, recordings)
        self.assertEqual(reader.labels, np.unique(y).tolist(),
                         "Run this test with the bundled vocabulary")
        normalized = (x[test] - reader.mean) / reader.scale
        scores = reader.model.predict(normalized, batch_size=256, verbose=0)
        self.assertEqual(scores.shape, (26000, 15))
        self.assertTrue(np.isfinite(scores).all())
        predicted = np.asarray(reader.labels)[scores.argmax(axis=1)]
        print(f"Saved ANN accuracy {accuracy_score(y[test], predicted):.2%}")
        print(f"Macro F1 {f1_score(y[test], predicted, average='macro'):.4f}")
