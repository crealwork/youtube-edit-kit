"""python3 scripts/test_edit_rules.py - caption splitting and retake detection."""
import os, sys, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import caption_split
from caption_split import cues_on_cut, split_cues
from scan_fillers import retakes


def words(text, pauses=(), step=0.3):
    """Word timings from plain text; pauses = word indexes that follow a 1 s pause."""
    out, t = [], 0.0
    for i, w in enumerate(text.split()):
        t += 1.0 if i in pauses else 0.02
        out.append({"text": w, "start": t, "end": t + step})
        t += step
    return out


def cues(text, limit, **k):
    return [" ".join(w["text"] for w in c) for c in split_cues(words(text, **k), limit, 0.7)]


class Captions(unittest.TestCase):
    def test_korean_keeps_phrases_whole(self):
        for tagger in (None, False):                      # with kiwipiepy when installed, and without it
            caption_split._kiwi = tagger
            got = cues("광고비를 쓰는데 예약이 안 늘었다면 광고 문제가 아닐 수도 있어요.", 13)
            self.assertIn("예약이 안 늘었다면", got)
            self.assertFalse([c for c in got if c.endswith((" 안", " 아닐")) or c.startswith("수도")])

    def test_korean_sentence_without_full_stop(self):
        self.assertEqual(cues("사고는 막을 수 있어요 판단은 사람이 하는 거예요", 26), ["사고는 막을 수 있어요", "판단은 사람이 하는 거예요"])

    def test_korean_noun_that_ends_like_a_verb(self):
        for line in ("이건 꼭 필요 합니다", "시간 소요 시간은 줄어요", "먼저 개요 부터 볼게요"):
            self.assertEqual(cues(line, 26), [line])

    def test_english_does_not_end_on_a_small_word(self):
        got = cues("We are a growth agency for small business.", 26)
        self.assertEqual(got, ["We are a growth agency", "for small business."])

    def test_limit_holds_and_nothing_is_lost(self):
        text = "if you book and the booking button is hidden or the phone number does not tap people leave the page"
        for limit in (13, 20, 26, 42):
            got = cues(text, limit)
            self.assertLessEqual(max(map(len, got)), limit)
            self.assertEqual(" ".join(got), text)

    def test_word_limit_for_reels(self):
        text = "People book when the button is easy to find and the page is fast."
        got = [[w["text"] for w in c] for c in split_cues(words(text), 26, 0.7, 4)]
        self.assertLessEqual(max(map(len, got)), 4)
        self.assertEqual(" ".join(sum(got, [])), text)

    def test_pause_ends_a_cue(self):
        self.assertEqual(cues("one two three four", 42, pauses=(2,)), ["one two", "three four"])


class Cut(unittest.TestCase):
    def test_a_piece_that_is_moved_or_used_twice(self):
        w = words("one two three four five six")                      # 0.32 s per word
        got = cues_on_cut(w, [(1.28, 1.95, 0.0), (0.0, 0.65, 0.67), (1.28, 1.95, 1.32), (0.62, 1.29, 1.99)], 42, 0.4)
        self.assertEqual([c[2] for c in got], ["five six", "one two", "five six", "three four"])
        self.assertTrue(all(st < en <= end + 1e-6 for st, en, _, end in got))
        self.assertEqual(got, sorted(got))

    def test_a_removed_filler_does_not_end_a_cue(self):
        w = words("fix the uh button")
        self.assertEqual([c[2] for c in cues_on_cut(w, [(0, 0.64, 0), (0.96, 1.3, 0.64)], 42, 0.7)], ["fix the button"])


class Retakes(unittest.TestCase):
    def test_last_take_stays(self):
        w = words("We make the content for you and the We make the content for you and the ads. Next line here.", pauses=(8,))
        self.assertEqual(retakes(w), [(0, 7)])

    def test_a_word_broken_off_with_a_dash(self):
        for cut in ("con-", "for--"):
            w = words(f"We make the {cut} We make the {'content' if cut == 'con-' else 'for'} you need.", pauses=(4,))
            self.assertEqual(retakes(w), [(0, 3)], cut)

    def test_three_takes_leave_one(self):
        w = words("예약 버튼이 안 보이면 예약 버튼이 안 보이면 다 예약 버튼이 안 보이면 다 나가요.", pauses=(4, 9))
        cut = {i for a, b in retakes(w) for i in range(a, b + 1)}
        self.assertEqual(cut, set(range(9)))

    def test_same_opening_is_not_a_retake(self):
        w = words("If you want more calls fix the button. If you want more reviews ask every happy customer today.", pauses=(8,))
        self.assertEqual(retakes(w), [])

    def test_lines_that_differ_in_one_word_all_stay(self):
        for text, at in (("We help dentists get more calls. We help dentists get more reviews. We help dentists get more bookings.", (6, 12)),
                         ("you need to fix the button you need to fix the form", (6,)),
                         ("If you want more calls fix the button. If you want more reviews fix the button.", (8,)),
                         ("... -- ... one ... -- ... two", (4,))):
            self.assertEqual(retakes(words(text, pauses=at)), [], text)

    def test_the_same_sentence_with_words_added(self):
        w = words("You can fix the button today. You can fix the big button today.", pauses=(6,))
        self.assertEqual(retakes(w), [(0, 5)])

    def test_no_pause_no_retake(self):
        self.assertEqual(retakes(words("day by day by day by day by day by day")), [])


if __name__ == "__main__":
    unittest.main()
