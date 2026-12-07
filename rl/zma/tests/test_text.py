import json
import unittest

from zma.cloud_tasks import parse_verdict
from zma.exp02_step_position import judge as position
from zma.text import repair_json_escapes


class TextTests(unittest.TestCase):
    SOL = "Step 1: Let $x=\\frac{a}{b}$, $\\theta \\neq 0$, $\\binom{n}{2}$; note \\right).\nmore\n\nStep 2: $x^2 = \\sqrt{5}\\cdot 2$.\nANSWER: 5"

    def test_latex_escapes_survive_decoding(self):
        raw = r'{"text": "Let $x=\frac{a}{b}$, $\theta \neq 0$, $\binom{n}{2}$; \right) and \sqrt{5}\cdot 2", "n": "a\nb"}'
        v = json.loads(repair_json_escapes(raw, self.SOL))
        self.assertEqual(v["text"], "Let $x=\\frac{a}{b}$, $\\theta \\neq 0$, $\\binom{n}{2}$; \\right) and \\sqrt{5}\\cdot 2")
        self.assertEqual(v["n"], "a\nb")                      # a real newline escape stays a newline

    def test_exp02_coverage_with_unescaped_latex(self):
        raw = r'''draft {"steps": []} final: {"steps": [
 {"step": 1, "text": "Step 1: Let $x=\frac{a}{b}$, $\theta \neq 0$, $\binom{n}{2}$; note \right).\nmore", "status": "correct", "evidence": "", "reason": "ok", "repaired_at": null},
 {"step": 2, "text": "Step 2: $x^2 = \sqrt{5}\cdot 2$.\nANSWER: 5", "status": "error", "evidence": "x^2 = \sqrt{5}", "reason": "wrong", "repaired_at": null}]}'''
        v = parse_verdict(raw, {"steps"}, self.SOL)
        position.validate(v, self.SOL)
        self.assertEqual(len(v["steps"]), 2)

    def test_omitted_text_still_fails(self):
        raw = r'{"steps": [{"step": 1, "text": "Step 2: $x^2 = \sqrt{5}\cdot 2$.\nANSWER: 5", "status": "correct", "evidence": "", "reason": "ok", "repaired_at": null}]}'
        with self.assertRaises(ValueError):
            position.validate(parse_verdict(raw, {"steps"}, self.SOL), self.SOL)


if __name__ == "__main__":
    unittest.main()
