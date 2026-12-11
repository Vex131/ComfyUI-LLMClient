"""Constant-space, tokenizer-independent approximation of streamed text.

Weighted character classes avoid storing text or depending on chunk boundaries.
This is not a model tokenizer: languages, emoji and unusual code can differ
substantially, and hidden provider output cannot be estimated from the stream.
Suitability fails permanently for surrogates, dense non-ASCII text, or dense
comma-separated unstructured text; the thresholds are checked incrementally.
"""


class StreamingTokenEstimator:
    def __init__(self):
        self.units = 0
        self.suitable = True
        self.characters = 0
        self.non_ascii = 0
        self.commas = 0
        self.structured = False

    def feed(self, text):
        for char in text:
            code = ord(char)
            self.characters += 1
            if 0xD800 <= code <= 0xDFFF:
                self.suitable = False
            elif code > 127:
                self.non_ascii += 1
                self.units += 4
            elif char.isalnum() or char.isspace() or char == "_":
                self.units += 1
            else:
                self.units += 2
            if char == ",":
                self.commas += 1
            elif char in '{}[]"':
                self.structured = True
            if ((self.non_ascii >= 16 and self.non_ascii * 4 > self.characters)
                    or (self.commas >= 8 and self.commas * 40 > self.characters
                        and not self.structured)):
                self.suitable = False

    @property
    def tokens(self):
        return (self.units + 3) // 4
