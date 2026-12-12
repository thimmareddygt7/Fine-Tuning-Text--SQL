import unittest
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "src"))
from sql_eval import extract_sql, schema_only, score_one, score_all, paired_comparison, wilson

CTX = """CREATE TABLE emp (id INT, name TEXT, salary REAL, dept TEXT);
INSERT INTO emp VALUES (1,'a',100.0,'x'),(2,'b',200.0,'x'),(3,'c',300.0,'y');"""

class T(unittest.TestCase):
    def test_extract_handles_fences_think_and_semicolons(self):
        self.assertEqual(extract_sql("```sql\nSELECT 1;\n```"), "SELECT 1;")
        self.assertEqual(extract_sql("<think>hmm</think>SELECT 2 ; extra"), "SELECT 2;")
        self.assertEqual(extract_sql("  SELECT 3  "), "SELECT 3;")
        self.assertEqual(extract_sql(""), "")
    def test_schema_only_drops_inserts(self):
        s = schema_only(CTX); self.assertIn("CREATE TABLE emp", s); self.assertNotIn("INSERT", s)
    def test_correct_wrong_invalid_and_context_error(self):
        gold = "SELECT name FROM emp WHERE salary > 150 ORDER BY name;"
        self.assertTrue(score_one(CTX, gold, "SELECT name FROM emp WHERE salary>150 ORDER BY name;")["correct"])
        self.assertFalse(score_one(CTX, gold, "SELECT name FROM emp;")["correct"])
        r = score_one(CTX, gold, "SELEC nope;"); self.assertFalse(r["valid"]); self.assertFalse(r["correct"])
        self.assertTrue(score_one("CREATE TABLE broken (", gold, gold)["context_error"])
    def test_order_ignored_unless_gold_has_order_by(self):
        self.assertTrue(score_one(CTX, "SELECT id FROM emp;", "SELECT id FROM emp ORDER BY id DESC;")["correct"])
        self.assertFalse(score_one(CTX, "SELECT id FROM emp ORDER BY id;", "SELECT id FROM emp ORDER BY id DESC;")["correct"])
    def test_column_names_ignored_and_floats_rounded(self):
        self.assertTrue(score_one(CTX, "SELECT AVG(salary) FROM emp;", "SELECT AVG(salary) AS average_pay FROM emp;")["correct"])
    def test_summary_and_paired_comparison(self):
        ex = [{"context": CTX, "gold": "SELECT COUNT(*) FROM emp;"}, {"context": CTX, "gold": "SELECT MAX(salary) FROM emp;"},
              {"context": "CREATE TABLE x (", "gold": "SELECT 1;"}]
        a = score_all(ex, ["SELECT COUNT(*) FROM emp;", "SELECT MIN(salary) FROM emp;", "SELECT 1;"])
        b = score_all(ex, ["SELECT COUNT(*) FROM emp;", "```sql\nSELECT MAX(salary) FROM emp;\n```", "SELECT 1;"])
        self.assertEqual((a["n_scored"], a["n_skipped_bad_context"], a["correct"]), (2, 1, 1))
        self.assertEqual(b["exec_accuracy"], 1.0)
        c = paired_comparison(a, b); self.assertEqual((c["b_wins"], c["b_losses"], c["ties"]), (1, 0, 1))
    def test_wilson_interval_is_sane(self):
        lo, hi = wilson(80, 100); self.assertTrue(0.70 < lo < 0.80 < hi < 0.88)
        self.assertEqual(wilson(0, 0), (0.0, 0.0))
if __name__ == "__main__": unittest.main()
