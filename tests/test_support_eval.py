import unittest

from ssl_levjepa.support_eval import pass_attempt_counts


class SupportEvaluationTests(unittest.TestCase):
    def test_pass_completion_denominator_excludes_right_censored_attempts(self):
        def kick(stamp):
            return {"timestamp_ns": stamp, "last_kick_timestamp_ns": stamp, "kicking_team": "BLUE", "kicking_bot": 1}

        row = {"decision_context": {"team": "BLUE"},
               "outcome_ticks_100hz": [kick(100_000_000), kick(1_000_000_000), {"timestamp_ns": 2_500_000_000}],
               "offense_observations": [{"timestamp_ns": t, "team": "BLUE", "shooter": 1,
                    "sender_has_action": True, "receiver_has_pass": True, "intended_receiver": 3}
                    for t in (90_000_000, 990_000_000)]}
        native = {"stable_control_bouts": [{"timestamp_ns": t, "actor": ("BLUE", 3)}
                                           for t in (300_000_000, 1_200_000_000)]}
        counts = pass_attempt_counts(row, native)
        self.assertEqual(counts, {"pass_attempts": 2, "pass_completions_observed": 2,
            "fully_followed_pass_attempts": 1, "fully_followed_pass_completions": 1, "right_censored_pass_attempts": 1})
        for action in row["offense_observations"]:
            action["receiver_has_pass"] = False
        self.assertEqual(pass_attempt_counts(row, native)["pass_attempts"], 0)
