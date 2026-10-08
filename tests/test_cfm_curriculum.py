import itertools
import unittest
from collections import Counter
from enhance_cfm.batching import FrameSampler, learning_rate, stage_for_frames, stage_for_progress, training_finished


class CurriculumTests(unittest.TestCase):
    def sampler(self, **kw):
        opts = dict(frame_budget=76800, max_samples=128, max_seconds=30,
                    world_size=4, window_samples=8192, seed=666)
        opts.update(kw)
        return FrameSampler([[.5,3.,10.,30.]]*3,[.7,.2,.1],**opts)

    def test_budget_mixture_and_complete_draws(self):
        sampler=self.sampler()
        counts=Counter()
        for window in range(10):
            batches=sampler.window(window)
            self.assertEqual(sum(map(len,batches)),8192)
            for batch in batches:
                self.assertEqual(len(batch)%4,0)
                self.assertLessEqual(len(batch)//4,128)
                self.assertLessEqual(len(batch)//4*max(r[0] for r in batch),76800)
                counts.update(r[1] for r in batch)
        for s,p in enumerate((.7,.2,.1)):
            self.assertLess(abs(counts[s]/81920-p),.006)

    def test_resume_and_rank_partition(self):
        all_rows=[]
        for rank in range(4):
            sampler=self.sampler(rank=rank)
            batches=list(itertools.islice(iter(sampler),9))
            next_cursor=batches[4][0][3]
            resumed=list(itertools.islice(iter(self.sampler(rank=rank,cursor=next_cursor)),4))
            self.assertEqual(resumed,batches[5:])
            all_rows.append(batches)
        for step in range(9):
            self.assertEqual(len({len(r[step]) for r in all_rows}),1)
            seeds=[row[2] for rank in all_rows for row in rank[step]]
            self.assertEqual(len(seeds),len(set(seeds)))
            self.assertEqual(len({r[step][0][3] for r in all_rows}),1)

    def test_stage_and_exposure_lr(self):
        cfg=dict(world_size=8,batch=dict(frames_per_rank=76800),stages=[
            dict(target_frames=17920000000,warmup_frames=3072000000,learning_rate=7.5e-5),
            dict(target_frames=53760000000,warmup_frames=0,learning_rate=1.5e-5)])
        self.assertEqual(stage_for_frames(cfg,17919999999),1)
        self.assertEqual(stage_for_frames(cfg,17920000000),2)
        self.assertAlmostEqual(learning_rate(cfg,1,0),7.5e-5/5000)
        self.assertAlmostEqual(learning_rate(cfg,1,3072000000),7.5e-5)
        self.assertAlmostEqual(learning_rate(cfg,2,17920000000),1.5e-5)
        self.assertAlmostEqual(learning_rate(cfg,2,53760000000),1.5e-6)

    def test_cross_window_cursor(self):
        sampler=self.sampler()
        count=len(sampler.window(0))
        iterator=iter(sampler)
        prefix=list(itertools.islice(iterator,count))
        self.assertEqual(prefix[-1][0][3],(1,0))
        self.assertEqual(next(iterator),next(iter(self.sampler(cursor=(1,0)))))

    def test_stop_dispatch_preserves_resume_cursor(self):
        sampler = self.sampler()
        iterator = iter(sampler)
        consumed = next(iterator)
        next_cursor = consumed[0][3]
        sampler.close()
        self.assertEqual(list(iterator), [])
        reference = iter(self.sampler())
        next(reference)
        self.assertEqual(next(iter(self.sampler(cursor=next_cursor))), next(reference))

    def test_rounded_update_schedule(self):
        cfg = dict(stages=[dict(target_updates=30000, warmup_updates=5000, learning_rate=7.5e-5),
                           dict(target_updates=90000, warmup_updates=0, learning_rate=1.5e-5)])
        self.assertEqual(stage_for_progress(cfg, 999999999999, 29999), 1)
        self.assertEqual(stage_for_progress(cfg, 1, 30000), 2)
        self.assertFalse(training_finished(cfg, 999999999999, 89999))
        self.assertTrue(training_finished(cfg, 1, 90000))
        self.assertAlmostEqual(learning_rate(cfg, 1, 0, 0), 1.5e-8)
        self.assertAlmostEqual(learning_rate(cfg, 1, 0, 4999), 7.5e-5)
        self.assertAlmostEqual(learning_rate(cfg, 1, 0, 30000), 7.5e-6)
        self.assertAlmostEqual(learning_rate(cfg, 2, 0, 30000), 1.5e-5)
        self.assertAlmostEqual(learning_rate(cfg, 2, 0, 90000), 1.5e-6)


if __name__ == '__main__':
    unittest.main()
