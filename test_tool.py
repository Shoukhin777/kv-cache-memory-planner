# Created and owned by Shoukhin.
import unittest
from tool import estimate

def model(**kw):
    return dict(layers=32,kv_heads=8,head_dim=128,bits_per_element=16,context_tokens=8192,sequences=2,**{}) | kw

class Tests(unittest.TestCase):
    def test_fp16(self):
        x=estimate(model())
        self.assertEqual(x["bytes_per_sequence"],1073741824)
        self.assertEqual(x["total_cache_bytes"],2147483648)
    def test_budget(self):
        x=estimate(model(budget_bytes=2147483648))
        self.assertTrue(x["fits_budget"])
        self.assertEqual(x["max_context_tokens_by_budget"],8192)
    def test_shortfall(self):
        x=estimate(model(budget_bytes=2147483647))
        self.assertFalse(x["fits_budget"])
        self.assertEqual(x["max_context_tokens_by_budget"],8191)
    def test_packed_rounding(self):
        x=estimate(model(layers=1,kv_heads=1,head_dim=1,bits_per_element=3,context_tokens=1,sequences=3,budget_bytes=3))
        self.assertEqual(x["total_cache_bytes"],3)
        self.assertEqual(x["max_context_tokens_by_budget"],1)
    def test_zero(self):
        x=estimate(model(context_tokens=0,budget_bytes=0))
        self.assertTrue(x["fits_budget"])
        self.assertEqual(x["total_cache_bytes"],0)
    def test_unknown_budget(self):
        self.assertIsNone(estimate(model())["fits_budget"])
    def test_invalid(self):
        for bad in (model(layers=0),model(kv_heads=True),model(bits_per_element=65),model(context_tokens=-1),model(budget_bytes=-1),model(sequences=0),None):
            with self.assertRaises(ValueError):estimate(bad)
    def test_inverse(self):
        for b in range(20):
            x=estimate(model(layers=1,kv_heads=1,head_dim=1,bits_per_element=3,sequences=3,budget_bytes=b))
            n=x["max_context_tokens_by_budget"]
            self.assertTrue(estimate(model(layers=1,kv_heads=1,head_dim=1,bits_per_element=3,sequences=3,budget_bytes=b,context_tokens=n))["fits_budget"])
            self.assertFalse(estimate(model(layers=1,kv_heads=1,head_dim=1,bits_per_element=3,sequences=3,budget_bytes=b,context_tokens=n+1))["fits_budget"])
