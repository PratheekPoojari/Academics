# Reading from a .docx file at loaction "/mnt/DATA/"
from docx import Document

doc = Document(r"/mnt/DATA/Demo_NLP.docx")

text = ""

for paragraph in doc.paragraphs:
    text += paragraph.text + "\n"

print(text)

# Tokenizing the read text into sentences
from nltk.tokenize import sent_tokenize

sentences = sent_tokenize(text)

print("\nSentences Token:\n")
for i, sentence in enumerate(sentences, start = 1):
    print(f"{i}.{sentence}")

print()

# Tokenizing the text into words
from nltk.tokenize import word_tokenize

words = word_tokenize(text)

print("\nWord Tokenize:\n")
for i, word in enumerate(words, start = 1):
    print(f"{i}.{word}")

print()

# Lowercase the entire text
lower_text = text.lower()
print(lower_text)

print()

# Remove punctuation
import string

words = [word for word in words if word not in string.punctuation]

print(words[:50])

print()

# Filtering stopwords
from nltk.corpus import stopwords
import nltk

stop_words = set(stopwords.words('english'))

filtered_words = [word for word in words if word not in stop_words]

print(filtered_words[:50])
