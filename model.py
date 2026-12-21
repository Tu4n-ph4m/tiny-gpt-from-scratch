"""
Tiny GPT From Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - build_char_vocab
def build_char_vocab(text):
    # TODO: return a dict mapping each unique character in text to an integer id in sorted order
    chars = sorted(set(text))
    dict_char = dict()
    for i,char in enumerate(chars):
        dict_char[char] = i

    return dict_char

