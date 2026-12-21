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

# Step 2 - build_id_to_char
def build_id_to_char(char_to_id):
    # TODO: invert the char->id dict into an id->char dict for decoding
    id_to_char = dict()
    for char,i in char_to_id.items():
        id_to_char[i] = char
    return id_to_char

# Step 3 - encode_text
import numpy as np

def encode_text(text, char_to_id):
    # TODO: convert the string into a 1D int64 numpy array of token ids using char_to_id
    ids = []
    for char in text:
        ids.append(char_to_id[char])

    return np.array(ids,dtype = np.int64)

# Step 4 - decode_ids
def decode_ids(ids, id_to_char):
    # TODO: convert a sequence of integer token ids back into the original string
    text = ''
    for id in ids:
        text = text+(id_to_char[id])
    
    return text

