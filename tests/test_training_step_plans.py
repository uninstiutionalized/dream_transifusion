import io
import unittest

from enhance_cfm.step_plans import (
    StepPlanRequired,
    apply_cfm_plan,
    apply_transfusion_plan,
    frame_exposure,
    plan_details,
    select_step_plan,
    updates_for_nominal_frames,
)
from enhance_joint_cfm.config import load_config


class TrainingStepPlanTests(unittest.TestCase):
    def test_reference_frame_accounting(self):
        a = plan_details('20k_40k')
        b = plan_details('30k_60k')
        self.assertEqual(a['cumulative_updates'], 60000)
        self.assertEqual(b['cumulative_updates'], 90000)
        self.assertEqual(a['total']['nominal_frames'], 36864000000)
        self.assertEqual(b['total']['nominal_frames'], 55296000000)
        self.assertEqual(
            updates_for_nominal_frames('30k_60k', stage=1, world_size=4,
                                        frames_per_rank=76800),
            60000,
        )

    def test_apply_cfm_and_transfusion_targets(self):
        cfm = {
            'stages': [{'target_updates': 1}, {'target_updates': 2}],
        }
        apply_cfm_plan(cfm, '30k_60k')
        self.assertEqual([s['target_updates'] for s in cfm['stages']], [30000, 90000])
        tf1 = load_config('configs/transfusion/qwen3_06b_prefix_stage1.yaml')
        tf2 = load_config('configs/transfusion/qwen3_06b_prefix_stage2.yaml')
        apply_transfusion_plan(tf1, '20k_40k')
        apply_transfusion_plan(tf2, '20k_40k')
        self.assertEqual(tf1['optim']['max_updates'], 20000)
        self.assertEqual(tf2['optim']['schedule_start_update'], 20000)
        self.assertEqual(tf2['optim']['max_updates'], 60000)

    def test_frame_exposure_reports_noncanonical_budget(self):
        canonical = frame_exposure('20k_40k', world_size=8, frames_per_rank=76800)
        self.assertTrue(canonical['matches_canonical'])
        self.assertEqual(canonical['actual_global_frames_per_update'], 614400)
        reduced = frame_exposure('20k_40k', world_size=8, frames_per_rank=38400)
        self.assertFalse(reduced['matches_canonical'])
        self.assertAlmostEqual(reduced['ratio_to_canonical'], 0.5)
        self.assertEqual(reduced['stage1_updates_for_same_exposure'], 40000)
        self.assertEqual(reduced['stage2_new_updates_for_same_exposure'], 80000)

    def test_noninteractive_selection_is_required_and_interactive_selection_works(self):
        with self.assertRaises(StepPlanRequired):
            select_step_plan(interactive=False)
        selected = select_step_plan(
            interactive=True, input_stream=io.StringIO('30k_60k\n'), output_stream=io.StringIO())
        self.assertEqual(selected, '30k_60k')


if __name__ == '__main__':
    unittest.main()
