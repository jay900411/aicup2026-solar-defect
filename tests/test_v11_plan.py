"""spkit.v11_plan：由 11/10 三份的公開分項決定下一版的組合，並只用集合運算組裝。"""
from pathlib import Path
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

G = 1215
KNOWN = dict(G=G, base_pred=545, base_score=0.42939, v9b_score=0.50301, v9d_score=0.47073)


def _row(hotspot, crack, normal=0.92, text=1.0):
    tiou = (hotspot + normal + crack) / 3
    return {'total': 0.7 * tiou + 0.3 * text, 'f1_tiou': tiou, 'f1_text': text, 'hotspot': hotspot, 'normal': normal, 'crack': crack}


def _obj(label, x=0.0):
    o = {'label': label, 'points': [[x, 0.0], [1.0, 0.0], [1.0, 1.0], [x, 1.0]]}
    if label != 'solar_panel':
        o['reason'] = 'r'
    return o


class V11PlanTests(unittest.TestCase):
    def setUp(self):
        try:
            import spkit.v11_plan as m
        except ImportError:
            self.fail('缺少下一版的決策與組裝功能')
        self.m = m
        self.t0 = 0.42939 * (545 + G) / 2
        self.v9b = 0.50301 * (817 + G) / 2 - self.t0   # 約 133.2
        self.v9d = 0.47073 * (945 + G) / 2 - self.t0   # 約 130.5

    def results(self, h_v9a, h_vlm2, h_dis, cracks=(0.55, 0.56, 0.54)):
        t10 = self.t0 + self.v9b + self.v9d + h_v9a
        hot = (2 * t10 / (1354 + G), 2 * (t10 + h_vlm2) / (1754 + G), 2 * (t10 - h_dis) / (1226 + G))
        return {f: _row(h, c) for f, h, c in zip(self.m.FILES, hot, cracks)}

    def menu(self, *hits):
        s = self.m.solve_bands(self.results(*hits), **KNOWN)
        return s, self.m.hotspot_menu(s, G=G)

    def test_solve_bands_recovers_the_hits_of_each_band(self):
        s = self.m.solve_bands(self.results(60.0, 80.0, 30.0), **KNOWN)
        self.assertEqual(s['P10'], 1354)
        for band, h in (('v9a', 60.0), ('vlm2', 80.0), ('dis', 30.0)):
            self.assertAlmostEqual(s[band], h, places=6)

    def test_solve_bands_rejects_impossible_hits(self):
        with self.assertRaises(ValueError):
            self.m.solve_bands(self.results(60.0, 500.0, 30.0), **KNOWN)  # 400 個不可能命中 500

    def test_menu_scores_match_the_formula(self):
        s, menu = self.menu(60.0, 80.0, 30.0)
        by = {o['name']: o for o in menu}
        self.assertAlmostEqual(by['v10']['score'], 2 * s['T10'] / (1354 + G), places=9)
        self.assertEqual(by['v10+vlm2-dis']['pred'], 1354 + 400 - 128)
        self.assertAlmostEqual(by['v10+vlm2-dis']['score'], 2 * (s['T10'] + 50.0) / (1626 + G), places=9)
        self.assertFalse(by['v10-dis']['approx'])
        self.assertTrue(by['v10-v9a-dis']['approx'])
        self.assertLessEqual(by['v10-v9a-dis']['score_low'], by['v10-v9a-dis']['score_high'])

    def test_choose_drops_the_gated_set_when_vlm_disagreement_is_mostly_wrong(self):
        _, menu = self.menu(80.0, 20.0, 6.0)  # 第二帶約 0.05、被拿掉的 128 個約 0.05 正確
        self.assertEqual(self.m.choose_hotspot(menu)['name'], 'v10-dis')

    def test_choose_adds_the_second_vlm_band_when_it_is_above_break_even(self):
        _, menu = self.menu(80.0, 180.0, 64.0)  # 第二帶 0.45、被拿掉的 0.5 → 都保留
        self.assertEqual(self.m.choose_hotspot(menu)['name'], 'v10+vlm2')

    def test_approximate_option_needs_its_lower_bound_to_win(self):
        for hits in ((5.0, 20.0, 40.0), (5.0, 20.0, 6.0), (80.0, 20.0, 6.0)):
            _, menu = self.menu(*hits)
            best = self.m.choose_hotspot(menu)
            exact_best = max((o for o in menu if not o['approx']), key=lambda o: o['score'])
            if best['approx']:
                self.assertGreater(best['score_low'], exact_best['score'])
            else:
                self.assertIs(best, exact_best)

    def test_check_results_stops_when_text_drops(self):
        r = self.results(60.0, 80.0, 30.0)
        r[self.m.FILES[1]] = _row(r[self.m.FILES[1]]['hotspot'], 0.56, text=0.9)
        with self.assertRaises(self.m.TextDropped):
            self.m.check_results(r)

    def test_check_results_rejects_numbers_that_do_not_add_up(self):
        r = self.results(60.0, 80.0, 30.0)
        self.m.check_results(r)
        bad = dict(r); bad[self.m.FILES[0]] = dict(r[self.m.FILES[0]], total=r[self.m.FILES[0]]['total'] + 0.01)
        with self.assertRaises(ValueError):
            self.m.check_results(bad)
        with self.assertRaises(ValueError):
            self.m.check_results({k: v for k, v in r.items() if k != self.m.FILES[0]})

    def test_choose_crack_takes_the_best_and_prefers_the_smaller_set_on_ties(self):
        for cracks, want in (((0.55, 0.56, 0.54), 'B'), ((0.53, 0.52, 0.51), 'none'), ((0.55, 0.55, 0.54), 'A')):
            self.assertEqual(self.m.choose_crack(self.results(60.0, 80.0, 30.0, cracks), base=0.53727)[0], want)

    def test_compose_only_touches_the_given_positions(self):
        base = {'a': [_obj('solar_panel'), _obj('hotspot')], 'b': [_obj('solar_panel')]}
        new = self.m.compose(base, {('a', 0): _obj('hotspot'), ('b', 0): _obj('crack')})
        self.assertEqual(self.m.diff_positions(base, new), {('a', 0), ('b', 0)})
        self.assertEqual(base['a'][0]['label'], 'solar_panel')  # 不改動輸入

    def test_compose_refuses_to_move_a_box_or_invent_a_module(self):
        base = {'a': [_obj('solar_panel')]}
        with self.assertRaises(ValueError):
            self.m.compose(base, {('a', 0): _obj('hotspot', x=0.5)})
        with self.assertRaises(ValueError):
            self.m.compose(base, {('a', 3): _obj('hotspot')})

    def test_sensitivity_recomputes_every_band_with_the_shifted_G(self):
        rows = self.m.sensitivity(self.results(80.0, 20.0, 6.0), KNOWN)
        self.assertEqual([round(r['G'], 1) for r in rows], [1093.5, 1215.0, 1336.5])
        self.assertEqual({r['choice'] for r in rows}, {'v10-dis'})

    def test_sensitivity_reports_an_unsolvable_factor_instead_of_failing(self):
        rows = self.m.sensitivity(self.results(80.0, 419.0, 6.0), KNOWN)  # G 調高 10% 時第二帶的解會超出 400 個的上限
        self.assertEqual([r['choice'] == 'unsolvable' for r in rows], [False, False, True])

    def test_sizes_are_the_registered_band_sizes(self):
        self.assertEqual(self.m.SIZES, {'v9a': 137, 'v9b': 272, 'v9d': 400, 'vlm2': 400, 'dis': 128, 'dis_v9a': 38, 'dis_v9b': 90})


if __name__ == '__main__':
    unittest.main(verbosity=2)
