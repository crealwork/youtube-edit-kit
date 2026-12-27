"""python3 scripts/test_edit_rules.py - caption splitting and retake detection."""
import os, sys, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import caption_split
from caption_split import split_cues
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
        self.assertEqual(cues("이건 꼭 필요 합니다", 26), ["이건 꼭 필요 합니다"])

    def test_english_does_not_end_on_a_small_word(self):
        got = cues("We are a growth agency for small business.", 26)
        self.assertEqual(got, ["We are a growth agency", "for small business."])

    def test_limit_holds_and_nothing_is_lost(self):
        text = "if you book and the booking button is hidden or the phone number does not tap people leave the page"
        for limit in (13, 20, 26, 42):
            got = cues(text, limit)
            self.assertLessEqual(max(map(len, got)), limit)
            self.assertEqual(" ".join(got), text)

    def test_pause_ends_a_cue(self):
        self.assertEqual(cues("one two three four", 42, pauses=(2,)), ["one two", "three four"])


class Retakes(unittest.TestCase):
    def test_last_take_stays(self):
        w = words("We make the content for you and the We make the content for you and the ads. Next line here.", pauses=(8,))
        self.assertEqual(retakes(w), [(0, 7)])

    def test_three_takes_leave_one(self):
        w = words("예약 버튼이 안 보이면 예약 버튼이 안 보이면 다 예약 버튼이 안 보이면 다 나가요.", pauses=(4, 9))
        cut = {i for a, b in retakes(w) for i in range(a, b + 1)}
        self.assertEqual(cut, set(range(9)))

    def test_same_opening_is_not_a_retake(self):
        w = words("If you want more calls fix the button. If you want more reviews ask every happy customer today.", pauses=(8,))
        self.assertEqual(retakes(w), [])

    def test_no_pause_no_retake(self):
        self.assertEqual(retakes(words("day by day by day by day by day by day")), [])


if __name__ == "__main__":
    unittest.main()
