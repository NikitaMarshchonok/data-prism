import json
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.core.audit_log import GENESIS, AuditError, AuditLog, actor_id, head, record_hash

ROOT = Path(__file__).resolve().parents[1]


class AuditLogTest(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.log = AuditLog(Path(self.directory.name) / "audit" / "audit-log.jsonl")

    def tearDown(self):
        self.directory.cleanup()

    def _fill(self, count=5):
        for index in range(count):
            self.log.append("analysis_completed", actor="actor_x", details={"rows": index})

    def _rewrite(self, change):
        lines = self.log.path.read_text().splitlines()
        lines = change(lines)
        self.log.path.write_text("".join(line + "\n" for line in lines))

    def test_records_are_chained(self):
        self._fill()
        records = list(self.log.records())
        self.assertEqual([record["seq"] for record in records], [1, 2, 3, 4, 5])
        self.assertEqual(records[0]["prev"], GENESIS)
        for before, after in zip(records, records[1:]):
            self.assertEqual(after["prev"], before["hash"])
        self.assertEqual(self.log.verify()["status"], "intact")
        self.assertEqual(self.log.verify()["head"], records[-1]["hash"])
        self.assertEqual(head(self.log)["records"], 5)

    def test_an_edited_record_is_found(self):
        self._fill()

        def edit(lines):
            record = json.loads(lines[2])
            record["details"]["rows"] = 999
            lines[2] = json.dumps(record)
            return lines
        self._rewrite(edit)
        result = self.log.verify()
        self.assertEqual((result["status"], result["first_bad_record"]), ("broken", 3))

    def test_a_removed_or_reordered_record_is_found(self):
        self._fill()
        self._rewrite(lambda lines: lines[:1] + lines[2:])
        self.assertEqual(self.log.verify()["first_bad_record"], 2)
        self._rewrite(lambda lines: lines)  # still broken
        self.assertEqual(self.log.verify()["status"], "broken")

    def test_a_rebuilt_record_with_a_fresh_hash_still_breaks_the_next_link(self):
        self._fill()

        def forge(lines):
            record = json.loads(lines[1])
            record["details"]["rows"] = 42
            record["hash"] = record_hash(record)
            lines[1] = json.dumps(record)
            return lines
        self._rewrite(forge)
        result = self.log.verify()
        self.assertEqual((result["status"], result["first_bad_record"]), ("broken", 3))

    def test_cutting_the_end_is_found_against_a_kept_head(self):
        self._fill()
        kept = self.log.verify()["head"]
        self._rewrite(lambda lines: lines[:3])
        self.assertEqual(self.log.verify()["status"], "intact")  # the chain alone cannot see it
        result = subprocess.run([sys.executable, "audit_log.py", "verify", "--log", str(self.log.path),
                                 "--expected-head", kept], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(json.loads(result.stdout)["expected_head_found"])

    def test_writers_in_parallel_keep_one_chain(self):
        threads = [threading.Thread(target=self._fill, args=(20,)) for _ in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        result = self.log.verify()
        self.assertEqual((result["status"], result["records"]), ("intact", 80))

    def test_only_known_events_and_small_facts(self):
        with self.assertRaises(AuditError):
            self.log.append("anything")
        with self.assertRaises(AuditError):
            self.log.append("analysis_completed", details={"rows": "x" * 5000})

    def test_actors_are_pseudonyms(self):
        self.assertEqual(actor_id("scope-1", b"k" * 32), actor_id("scope-1", b"k" * 32))
        self.assertNotIn("scope-1", actor_id("scope-1", b"k" * 32))
        self.assertIsNone(actor_id(None, b"k" * 32))


if __name__ == "__main__":
    unittest.main()
