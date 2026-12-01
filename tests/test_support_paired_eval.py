import copy
import unittest

from ssl_levjepa.support_outcomes import OUTCOME_FIELDS
from ssl_levjepa.support_paired_eval import analyze, paired_effect


class PairedSupportEvaluationTests(unittest.TestCase):
    def arms(self):
        rows = [{"layout_id": layout, "eligible": True, "family": "central_press",
                 "input_fingerprints": {"physics": str(layout), "history": str(layout)},
                 "outcomes": dict.fromkeys(OUTCOME_FIELDS, 0.)} for layout in range(4)]
        return {arm: copy.deepcopy(rows) for arm in ("native", "native_repeat", "learned")}

    def test_repeats_are_averaged_within_start_and_clusters_keep_start_weights(self):
        effect = paired_effect([1., 1., 1., 0.], [[0.] * 4, [1.] * 4],
                               ["A", "A", "A", "B"], seed=11, draws=1000)
        self.assertEqual(effect["starts"], 4)
        self.assertEqual(effect["clusters"], 2)
        self.assertEqual(effect["delta_per_start"], .25)
        self.assertEqual(effect["cluster_ci95"], [-.5, .5])
        one = paired_effect([1., 0.], [[0., 0.]], ["same", "same"], seed=11, draws=1000)
        self.assertIsNone(one["cluster_ci95"])

    def test_mismatched_or_ineligible_starts_remain_in_scheduled_effect(self):
        arms = self.arms()
        arms["learned"][0]["input_fingerprints"]["history"] = "different"
        arms["learned"][1]["eligible"] = False
        arms["learned"][0]["outcomes"]["same_pos_shot"] = 1.
        contrasts = [{"name": "learned_vs_mean_native", "left": "learned", "right": ["native", "native_repeat"]}]
        report = analyze(arms, contrasts, draws=1000)
        self.assertFalse(report["pairing_quality_pass"])
        self.assertEqual(report["input_parity"]["history"], .75)
        self.assertEqual(report["matched_layouts"], [1, 2, 3])
        self.assertEqual(report["paired_eligible_layouts"], [2, 3])
        scopes = report["effects"]["learned_vs_mean_native"]["scopes"]
        self.assertEqual(scopes["all_scheduled"]["same_pos_shot"]["delta_per_start"], .25)
        self.assertEqual(scopes["paired_eligible"]["same_pos_shot"]["delta_per_start"], 0.)

    def test_incomplete_schedules_self_contrasts_and_missing_controls_rejected(self):
        arms = self.arms()
        contrast = [{"name": "invalid", "left": "learned", "right": ["learned"]}]
        with self.assertRaises(ValueError):
            analyze(arms, contrast)
        arms["learned"].pop()
        with self.assertRaises(ValueError):
            analyze(arms, [])
        del arms["native_repeat"]
        with self.assertRaises(ValueError):
            analyze(arms, [])

    def test_duplicate_layouts_or_incomplete_cluster_mapping_rejected(self):
        arms = self.arms()
        with self.assertRaises(ValueError):
            analyze(arms, [], cluster_by_layout={0: "session"})
        arms["learned"].append(arms["learned"][0])
        with self.assertRaises(ValueError):
            analyze(arms, [])

    def test_model_seeds_are_averaged_without_pseudoreplicating_layouts(self):
        arms = self.arms()
        arms["other_seed"] = copy.deepcopy(arms["learned"])
        for row in arms["learned"]:
            row["outcomes"]["same_pos_shot"] = 1.
        report = analyze(arms, [{"name": "seed_mean", "left": ["learned", "other_seed"],
                                 "right": ["native", "native_repeat"]}], draws=1000)
        metric = report["effects"]["seed_mean"]["scopes"]["all_scheduled"]["same_pos_shot"]
        self.assertEqual(metric["starts"], 4)
        self.assertEqual(metric["clusters"], 4)
        self.assertEqual(metric["delta_per_start"], .5)
        self.assertEqual(metric["cluster_ci95"], [.5, .5])
        self.assertEqual(metric["per_left_arm_point_effects"], {"learned": 1., "other_seed": 0.})
        self.assertAlmostEqual(metric["left_arm_effect_std_ddof1"], 2 ** -.5)
