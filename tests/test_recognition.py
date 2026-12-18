"""Exercise text and speech gating without a trained model or BLE devices."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from live import Recognizer


class RecognitionTest(unittest.TestCase):
    def setUp(self):
        self.reader = Recognizer.__new__(Recognizer)
        self.reader.labels = ["rest", "open_hand"]
        self.reader.mean = np.zeros(27)
        self.reader.scale = np.ones(27)
        self.reader.last = None
        self.reader.streak = 0
        self.reader.voice = Mock()
        self.reader.model = Mock()

    def frames(self, count, probability):
        prediction = np.array([[1 - probability, probability]])
        self.reader.model.return_value.numpy.return_value = prediction
        for _ in range(count):
            self.reader.predict([0] * 16)

    @patch("builtins.print")
    def test_confidence_and_rest_reset_the_streak(self, output):
        self.frames(9, 0.99)
        self.frames(1, 0.65)
        self.frames(9, 0.99)
        output.assert_not_called()
        self.frames(15, 0.99)
        self.reader.voice.say.assert_called_once_with("Hi")
        self.frames(10, 0.01)
        self.assertEqual(self.reader.voice.say.call_count, 1)
        self.frames(10, 0.99)
        self.assertEqual(self.reader.voice.say.call_count, 2)
