import unittest

from scripts.eval_vqa import prediction_record, scoring_protocol


class PredictionReport(unittest.TestCase):
    def test_decoders(self):
        for name in ("cvbench_full", "blink1901"):
            self.assertEqual(scoring_protocol(name, "direct", False)["geometry_weight"], 0)
            cogt = scoring_protocol(name, "cogt", True)
            self.assertEqual((cogt["direct_weight"], cogt["geometry_weight"]), (0.5, 0.5))
            self.assertFalse(cogt["geometric_prompt"])
        for name in ("mmsi_full", "vsi_official"):
            self.assertEqual(scoring_protocol(name, "cogt", False)["decoder"], "generate")
            self.assertFalse(scoring_protocol(name, "direct", True)["geometric_prompt"])
            self.assertTrue(scoring_protocol(name, "cogt", True)["geometric_prompt"])

    def test_answers_without_gold(self):
        item = {"row": {"key": "a", "gold": "(D)"}, "pred": "F", "option_logp": {"F": -0.5}}
        self.assertEqual(prediction_record(item), {"key": "a", "answer": "F", "option_logp": {"F": -0.5}})
