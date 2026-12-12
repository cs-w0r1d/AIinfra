import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'labs'))
import deep03 as lab


class MappingTests(unittest.TestCase):
    def test_all_bijections(self):
        groups = lab.representatives()
        self.assertEqual({k: v[1] for k, v in groups.items()},
                         {(False, True): 8, (True, False): 8, (True, True): 8})

    def test_shared_nic(self):
        self.assertAlmostEqual(lab.allreduce_ms(8, True, 25), .72)
        self.assertAlmostEqual(lab.allreduce_ms(8, False, 25), .05)

    def test_overlap_flips_optimum(self):
        before = lab.representatives(window=0)
        after = lab.representatives(window=6)
        for case, expect in [(before, (43.48, 39.45)), (after, (37.48, 38.64))]:
            for key, value in zip([(False, True), (True, False)], expect):
                self.assertAlmostEqual(case[key][0].step_ms, value)
        tie = lab.representatives(window=4.84)
        self.assertAlmostEqual(tie[True, False][0].step_ms, tie[False, True][0].step_ms)

    def test_queue_cost(self):
        groups = lab.representatives()
        local = groups[False, True][0]
        remote = groups[True, False][0]
        for steps, faster in ((1000, True), (500, False)):
            self.assertEqual(lab.completion_ms(local, steps, 800)
                             < lab.completion_ms(remote, steps), faster)

    def test_latency_and_payload(self):
        def remote(calls):
            return lab.representatives(calls=calls)[True, False][0].tp_ms
        self.assertAlmostEqual(remote(24)-remote(12), .96)
        self.assertAlmostEqual(remote(1), 7.76)

    def test_reject_bad_inputs(self):
        for params in ({'nic': math.inf}, {'window': 31}, {'nic': 0}, {'calls': 0}):
            with self.assertRaises(ValueError):
                lab.evaluate(lab.DEVICES, **params)
        with self.assertRaises(ValueError):
            lab.evaluate(['A0']*4)


if __name__ == '__main__':
    unittest.main()
