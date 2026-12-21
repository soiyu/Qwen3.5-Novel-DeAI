import pathlib
import subprocess
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.clean_chunk import count_non_ws, join_chunks, split_clean_chunks


class CleanChunkTests(unittest.TestCase):
    def test_empty_input(self) -> None:
        self.assertEqual(split_clean_chunks("   \n\n  "), [])

    def test_preserves_blank_lines_on_roundtrip(self) -> None:
        text = "第一段内容在这里，用来测试切块后的段落还原效果。\n\n第二段内容在这里，包含对话：“你好。”\n第三段紧挨着第二段。"
        chunks = split_clean_chunks(text, target_chars=320, max_chars=380)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(join_chunks(chunks, [c.text for c in chunks]), text)

    def test_splits_long_chapter_into_multiple_clean_chunks(self) -> None:
        paras = [f"第{i}段测试正文，陈锋盯住计时条，手心的汗沿着鼠标滑落，副坦快靠上右爪准备换嘲。" for i in range(1, 30)]
        chapter = "\n\n".join(paras)
        chunks = split_clean_chunks(chapter, target_chars=320, max_chars=380)
        self.assertGreaterEqual(len(chunks), 3)
        for c in chunks[:-1]:
            self.assertLessEqual(c.char_count, 380)
        rebuilt = join_chunks(chunks, [c.text for c in chunks])
        self.assertEqual(rebuilt, chapter)

    def test_oversized_single_paragraph_splits_cleanly(self) -> None:
        long_para = "他推开防盗门，屋里飘出一股隔夜菜味。" * 35
        chunks = split_clean_chunks(long_para, target_chars=260, max_chars=320)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(sum(count_non_ws(c.text) for c in chunks), count_non_ws(long_para))

    def test_cli_dry_run(self) -> None:
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "deai_novel.py"),
            "--input",
            str(ROOT / "examples" / "sample_ai_draft.txt"),
            "--dry-run",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("Chunk #01", res.stdout)


if __name__ == "__main__":
    unittest.main()
